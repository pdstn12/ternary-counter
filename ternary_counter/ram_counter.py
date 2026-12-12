"""Int8-counter training of ternary LLMs with the whole training state in system RAM.

What lives where
  RAM (pinned)   2-bit packed weights (0.25 byte per weight) + int8 counters (1 byte per weight) + embedding table
  GPU            only what is being computed now: one matrix unpacked for its matmul, its gradient while it votes,
                 one slice of the output head, and the activations of the current batch

The rule, per weight t in {-1, 0, +1} with counter c and layer gradient G:
  s = -vote * G / rms(G)
  c = clip(c + floor(s + u), -127, 127)            u ~ U[0, 1), so the integer vote is unbiased
  if |c| >= tau:  t = clip(t + sign(c), -1, 1);  c = 0
  leak: before voting, c moves one unit toward 0 with probability leak * |c|

The update runs inside each layer's backward pass: a gradient exists for one matrix at a time and is then dropped.
There are no float master weights and no optimizer moments.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
SLICE = 8_000_000                 # weights per slice when counters travel RAM -> GPU -> RAM


# ------------------------------------------------------------------------------------------- 2-bit storage
def pack(t):
    """int8 {-1, 0, +1} [rows, cols] -> uint8 [rows, ceil(cols / 4)], four weights per byte."""
    t = F.pad(t, (0, -t.shape[1] % 4))
    v = (t + 1).to(torch.uint8).reshape(t.shape[0], -1, 4)
    return v[..., 0] | (v[..., 1] << 2) | (v[..., 2] << 4) | (v[..., 3] << 6)


def unpack(p, cols):
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=p.device)
    return ((p.unsqueeze(-1) >> shifts) & 3).reshape(p.shape[0], -1)[:, :cols].to(torch.int8) - 1


def in_ram(t):
    """Contiguous CPU tensor, page-locked when a GPU is present (faster copies to the GPU)."""
    t = t.contiguous().cpu()
    return t.pin_memory() if torch.cuda.is_available() else t


def ternary_split(W):
    """W -> (int8 ternary, scale). Exact for checkpoints that are already ternary, with one scale per matrix, row or
    column (TriLM); otherwise the absmean rule of BitNet b1.58, which the released bf16 weights are meant for."""
    def absmean():
        b = W.abs().mean().clamp(min=1e-5)
        return (W / b).round().clamp(-1, 1).to(torch.int8), b
    A = W.abs(); nz = A > 0
    if not nz.any() or torch.unique(A[nz][:200000]).numel() > 16:
        return absmean()
    vals = torch.unique(A[nz])
    if len(vals) > 16:
        return absmean()
    t = torch.sign(W).to(torch.int8)
    if len(vals) == 1:
        return t, vals[0]
    lo_src = torch.where(nz, A, torch.full_like(A, float('inf')))
    for dim in (1, 0):
        hi, lo, has = A.amax(dim), lo_src.amin(dim), nz.any(dim)
        if torch.equal(hi[has], lo[has]):
            b = torch.where(has, hi, hi[has].median())
            return t, (b[:, None] if dim == 1 else b[None, :]).contiguous()
    return absmean()


# ------------------------------------------------------------------------------------------- the update rule
@torch.no_grad()
def counter_step(packed, counter, cols, grad, vote, tau, leak=0.0):
    """One counter update. `packed` and `counter` stay in RAM; slices visit grad's device. Returns the flip count."""
    dev, flips = grad.device, 0
    inv = vote / grad.pow(2).mean().sqrt().clamp(min=1e-30)
    rows = max(1, SLICE // cols)
    for a in range(0, grad.shape[0], rows):
        b = min(grad.shape[0], a + rows)
        c = counter[a:b].to(dev, non_blocking=True).float()
        if leak:
            c = c - torch.sign(c) * (torch.rand_like(c) < (leak * c.abs()).clamp(max=1)).float()
        s = -grad[a:b] * inv
        c = (c + torch.floor(s + torch.rand_like(s))).clamp(-127, 127)
        up, down = c >= tau, c <= -tau
        hit = up | down
        if bool(hit.any()):
            t = unpack(packed[a:b].to(dev), cols)
            new = (t + up.to(torch.int8) - down.to(torch.int8)).clamp(-1, 1)
            k = int((new != t).sum())
            if k:
                packed[a:b].copy_(pack(new).cpu())          # weights go back to RAM only when one moved
                flips += k
            c = c.masked_fill(hit, 0)
        counter[a:b].copy_(c.to(torch.int8).cpu())          # blocking copy: RAM is up to date when we return
    return flips


# ------------------------------------------------------------------------------------------- the layer
def _unit_rows(a):
    """Scale each row to max 1 so that fp16 products neither overflow nor underflow."""
    m = a.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    return (a / m).half(), m


def _mm(a, W):
    """a @ W with a fp32 result; fp16 arithmetic when W is fp16."""
    if W.dtype != torch.float16:
        return a @ W
    h, m = _unit_rows(a)
    return (h @ W).float() * m


class _StreamedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, anchor, layer):
        ctx.layer = layer
        ctx.save_for_backward(x)
        return _mm(x, layer.weight().t())

    @staticmethod
    def backward(ctx, gy):
        (x,), layer = ctx.saved_tensors, ctx.layer
        gx = _mm(gy, layer.weight())                        # the weights as they were in the forward pass
        if layer.voting:
            g, x = gy.reshape(-1, gy.shape[-1]), x.reshape(-1, x.shape[-1])
            if layer.half:
                gs, xs = g.abs().amax(-1, keepdim=True).clamp(min=1e-30), x.abs().amax(-1, keepdim=True).clamp(min=1e-30)
                w = gs * xs                                 # per-token weight; its max factors out of rms(G)
                g, x = (g / gs * (w / w.max())).half(), (x / xs).half()
                G = torch.zeros(layer.rows, layer.cols, device=gy.device)
                for i in range(0, g.shape[0], 256):
                    G += (g[i:i + 256].t() @ x[i:i + 256]).float()
            else:
                G = g.t() @ x
            hp = layer.hp
            layer.flips += counter_step(layer.packed, layer.counter, layer.cols, G, hp['vote'], hp['tau'], hp['leak'])
        return gx, torch.zeros_like(layer.anchor), None


def act_quant(x):
    """Per-token int8 activations (BitNet b1.58), straight-through gradient."""
    s = 127.0 / x.detach().abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return x + ((x.detach() * s).round().clamp(-128, 127) / s - x.detach())


class RamTernaryLinear(nn.Module):
    """Drop-in for nn.Linear. `packed`, `counter` and `packed0` are plain attributes, not buffers, so
    model.to('cuda') leaves them in RAM."""
    def __init__(self, W, hp, quant_act=False, kappa=0.0, bias=None, half=None):
        super().__init__()
        W = W.detach().float()
        self.rows, self.cols = W.shape
        self.hp, self.quant_act, self.voting, self.flips = hp, quant_act, False, 0
        self.half = torch.cuda.is_available() if half is None else half
        t, beta = ternary_split(W)
        self.packed = in_ram(pack(t))
        self.packed0 = self.packed.clone()                  # the released weights, to write the patch (ordinary RAM)
        c = torch.zeros(self.rows, self.cols, dtype=torch.int8)
        if kappa:                                           # optional head start from a checkpoint's float weights
            lim = min(127, max(1, int(hp['tau']) - 1))
            r = (W / beta - t.float()).clamp(-0.5, 0.5)
            c = (kappa * 2 * r * hp['tau']).round().clamp(-lim, lim).to(torch.int8)
        self.counter = in_ram(c)
        self.register_buffer('beta', beta.float().clone())
        self.register_buffer('bias', None if bias is None else bias.detach().float().clone())
        self.anchor = nn.Parameter(torch.zeros(()))         # makes autograd reach this layer; never updated

    def weight(self):
        """Copy this matrix from RAM to the compute device and unpack it. Nothing is cached."""
        dt = torch.float16 if self.half else torch.float32
        t = unpack(self.packed.to(self.beta.device, non_blocking=True), self.cols).to(dt)
        return t * self.beta.to(dt)

    def forward(self, x):
        x = x.float()
        y = _StreamedMatmul.apply(act_quant(x) if self.quant_act else x, self.anchor, self)
        return y if self.bias is None else y + self.bias

    def ternary(self):
        return unpack(self.packed, self.cols)

    def extra_repr(self):
        return f'{self.cols} -> {self.rows}, state in RAM'


# ------------------------------------------------------------------------------------------- embedding and head
class RamEmbedding(nn.Module):
    """Frozen embedding: the table stays in RAM, only the rows of the current tokens go to the GPU."""
    def __init__(self, weight):
        super().__init__()
        self.table = in_ram(weight.detach().half())
        self.register_buffer('device_probe', torch.zeros(()), persistent=False)

    @property
    def weight(self):
        return self.table

    def forward(self, ids):
        return self.table[ids.cpu()].to(self.device_probe.device).float()


class _HeadCE(torch.autograd.Function):
    """Summed cross-entropy over the full vocabulary with the head in RAM, one slice of rows on the GPU at a time."""
    @staticmethod
    def _slices(table, dev, rows):
        for a in range(0, table.shape[0], rows):
            W = table[a:a + rows].to(dev, non_blocking=True)
            yield a, (W if dev.type == 'cuda' else W.float())

    @staticmethod
    def forward(ctx, h, labels, table, rows):
        lse = torch.full((len(h),), -float('inf'), device=h.device)
        hit = torch.zeros(len(h), device=h.device)
        for a, W in _HeadCE._slices(table, h.device, rows):
            z = _mm(h, W.t())
            lse = torch.logaddexp(lse, torch.logsumexp(z, -1))
            i = ((labels >= a) & (labels < a + len(W))).nonzero().squeeze(1)
            hit[i] = z[i, labels[i] - a]
        ctx.save_for_backward(h, labels, lse)
        ctx.table, ctx.rows = table, rows
        return (lse - hit).sum()

    @staticmethod
    def backward(ctx, g):
        h, labels, lse = ctx.saved_tensors
        gh = torch.zeros_like(h)
        for a, W in _HeadCE._slices(ctx.table, h.device, ctx.rows):
            p = torch.exp(_mm(h, W.t()) - lse[:, None])
            i = ((labels >= a) & (labels < a + len(W))).nonzero().squeeze(1)
            p[i, labels[i] - a] -= 1
            gh += _mm(p, W)
        return gh * g, None, None, None


def head_loss(hidden, labels, table, rows=16384):
    """Mean next-token loss at positions where labels != -100 (labels are already shifted)."""
    keep = labels != -100
    return _HeadCE.apply(hidden[keep].float(), labels[keep], table, rows) / keep.sum().clamp(min=1)


# ------------------------------------------------------------------------------------------- whole model
def convert(model, vote=0.1, tau=32, leak=0.003, quant_act=False, kappa=0.0, half=None):
    """Replace every ternary projection of a Hugging Face causal LM, and its embedding/head, in place.
    Returns (layers, head table in RAM). Call this before model.to('cuda')."""
    hp = dict(vote=vote, tau=tau, leak=leak)
    head = in_ram(model.get_output_embeddings().weight.detach().half())
    layers = []
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            w = getattr(child, 'weight', None)
            if name in TARGETS and isinstance(w, torch.Tensor) and w.dim() == 2:
                new = RamTernaryLinear(w, hp, quant_act, kappa, getattr(child, 'bias', None), half)
                setattr(mod, name, new); layers.append(new)
                del child, w
    if not layers:
        raise ValueError(f'no {"/".join(TARGETS)} layers found in this model')
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    emb = RamEmbedding(model.get_input_embeddings().weight)
    if tied:
        emb.table = head
    model.set_input_embeddings(emb)
    model.set_output_embeddings(nn.Identity())              # the loss reads the head from RAM, slice by slice
    nn.Module.float(model)
    model.requires_grad_(False)
    for l in layers:
        l.anchor.requires_grad_(True)
    return layers, head


def set_voting(layers, on):
    for l in layers:
        l.voting = on


def state_report(layers, head=None):
    """Bytes of training state, all of it in RAM."""
    d = dict(weights=sum(l.rows * l.cols for l in layers), counters=sum(l.counter.numel() for l in layers),
             packed=sum(l.packed.numel() for l in layers))
    d['head_table'] = 0 if head is None else head.numel() * 2
    d['bytes_per_weight'] = (d['counters'] + d['packed']) / d['weights']
    return d


def save_patch(layers, path):
    """The fine-tune as a patch: positions and new values of the weights that differ from the released model.
    Same format as the research scripts (pos{i}, val{i} per layer). Returns the number of changed weights."""
    out, n = {}, 0
    for i, l in enumerate(layers):
        pos = []
        for a in (l.packed != l.packed0).any(1).nonzero().squeeze(1).tolist():      # only the rows that changed
            j = (unpack(l.packed[a:a + 1], l.cols) != unpack(l.packed0[a:a + 1], l.cols))[0].nonzero().squeeze(1)
            pos.append(a * l.cols + j)
        if pos:
            pos = torch.cat(pos)
            out[f'pos{i}'] = pos.to(torch.int32).numpy()
            out[f'val{i}'] = l.ternary().flatten()[pos].numpy()
            n += len(pos)
    np.savez_compressed(path, **out)
    return n


def load_patch(layers, path):
    d = np.load(path)
    for i, l in enumerate(layers):
        if f'pos{i}' in d:
            t = l.ternary().reshape(-1)
            t[torch.from_numpy(d[f'pos{i}']).long()] = torch.from_numpy(d[f'val{i}'])
            l.packed.copy_(pack(t.reshape(l.rows, l.cols)))
