"""Fine-tune Ternary Bonsai 2 (9B or 2B) with int8 counters, keeping the whole training state in system RAM.

In pinned RAM: the 2-bit weights, the int8 counters and the embedding table (and, above 1,536 tokens, the activation
checkpoints). On the GPU: one matrix unpacked to fp16 while it runs, its gradient while it votes, one slice of the
output head, and the activations of the current step. The update rule is the one of the paper's A100 run.

    python train_bonsai.py check                        # port check against llama.cpp, then time and peak VRAM of one step
    python train_bonsai.py train                        # ToolACE function calling, 450 steps (resumable)
    python train_bonsai.py train --model 2b --steps 100 # short rehearsal on the 2B model
    python train_bonsai.py train --data my.pkl --steps 0 --max_len 4096     # your data: pickle of (train, eval, stats),
                                                                            # each example = (input ids, shifted labels)
    --vram_cap_gib 4                                    # simulate a smaller card

Needs the GGUF reader with PrismML's PQ2_0 type: git clone --depth 1 --branch prism
https://github.com/PrismML-Eng/llama.cpp next to this file. Output: ./runs/<run>/result.json and a fine-tuned GGUF.
"""
import argparse, json, math, os, pickle, random, re, ast, subprocess, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, 'llama.cpp', 'gguf-py'), HERE]
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from ternary_counter import bonsai as bc

DEV = 'cuda'
QK = bc.QK
MODELS = {   # GGUF repo, tokenizer, llama.cpp WikiText-2 perplexity of the original file (8 chunks x 512, measured before)
    '9b': ('prism-ml/Ternary-Bonsai-2-9B-gguf', 'Qwen/Qwen3.5-9B', 17.257),
    '2b': ('prism-ml/Ternary-Bonsai-2-2B-gguf', 'Qwen/Qwen3.5-2B', 24.829),
}


def gib(x): return x / 2**30


# ----------------------------------------------------------------------------- fp16 matmuls with per-row scaling
def _rows(a):
    m = a.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    return (a / m).half(), m


class TernFn16(torch.autograd.Function):
    """bc.TernFn with fp16 matmuls (no overflow: each token row is scaled to max 1) and fp32 vote accumulation."""
    @staticmethod
    def forward(ctx, x, anchor, mod):
        ctx.mod = mod
        ctx.save_for_backward(x)
        xh, m = _rows(x)
        return ((xh @ mod.weight(torch.float16).t()).float() * m).to(x.dtype)

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        mod = ctx.mod
        W = mod.weight(torch.float16)
        gh, gm = _rows(gy)
        gx = ((gh @ W).float() * gm).to(gy.dtype)
        del W
        if mod.trainable and mod.voting:
            g2, x2 = gy.reshape(-1, gy.shape[-1]).float(), x.reshape(-1, x.shape[-1]).float()
            gs, xs = g2.abs().amax(-1, keepdim=True).clamp(min=1e-30), x2.abs().amax(-1, keepdim=True).clamp(min=1e-30)
            w = gs * xs
            gh2, xh2 = (g2 / gs * (w / w.max())).half(), (x2 / xs).half()
            del g2, x2
            gW = torch.zeros(mod.out_f, mod.in_f, device=x.device, dtype=torch.float32)
            for s in range(0, gh2.shape[0], 256):
                gW += (gh2[s:s + 256].t() @ xh2[s:s + 256]).float()
            del gh2, xh2
            mod.vote(gW)
        return gx, torch.zeros_like(mod.anchor), None


# ----------------------------------------------------------------------------- streamed weights and counters
def s_weight(self, dtype):
    """Copy this layer's packed codes and scales from pinned RAM to the GPU and unpack them."""
    pk = self.packed.to(DEV, non_blocking=True)
    sc = self.scales.to(DEV, non_blocking=True)
    c = bc.unpack(pk).to(dtype).reshape(self.out_f, -1, QK)
    return (c * sc.to(dtype).unsqueeze(-1)).reshape(self.out_f, self.in_f)


@torch.no_grad()
def s_vote(self, gW):
    """The counter rule of bonsai_counter.TLinear.vote, on row slices: the counter slice comes to the GPU, is
    updated, and goes back to RAM; codes go back only where a weight flipped."""
    hp = self.hp
    inv = hp['vote'] / gW.pow(2).mean().sqrt().clamp(min=1e-30)
    rows = max(1, 8_000_000 // self.in_f)
    for r0 in range(0, self.out_f, rows):
        r1 = min(self.out_f, r0 + rows)
        cf = self.counter[r0:r1].to(DEV, non_blocking=True).float()
        if hp['leak']:
            cf = cf - torch.sign(cf) * (torch.rand_like(cf) < (hp['leak'] * cf.abs()).clamp(max=1)).float()
        s = -gW[r0:r1] * inv
        cf = (cf + torch.floor(s + torch.rand_like(s))).clamp(-127, 127)
        del s
        up, dn = cf >= hp['tau'], cf <= -hp['tau']
        if bool((up | dn).any()):
            t = bc.unpack(self.packed[r0:r1].to(DEV))
            nt = torch.where(up, (t + 1).clamp(max=1), torch.where(dn, (t - 1).clamp(min=-1), t))
            k = int((nt != t).sum())
            if k:
                self.packed[r0:r1].copy_(bc.pack(nt).cpu()); self.flips += k
            cf = torch.where(up | dn, torch.zeros_like(cf), cf)
        self.counter[r0:r1].copy_(cf.to(torch.int8).cpu())


def set_gdn():
    """fp32 check of the chunked PyTorch gated-delta kernel against the reference loop."""
    torch.manual_seed(0)
    B, T, H, D = 1, 96, 4, 64
    q = F.normalize(torch.randn(B, T, H, D, device=DEV), dim=-1)
    k = F.normalize(torch.randn(B, T, H, D, device=DEV), dim=-1)
    v = torch.randn(B, T, H, D, device=DEV)
    g = -F.softplus(torch.randn(B, T, H, device=DEV))
    beta = torch.rand(B, T, H, device=DEV)
    ref = bc.gdn_naive(q, k, v, g, beta, D ** -0.5)
    bc.GDN_IMPL = 'hf'
    try:
        o = bc.gdn(q, k, v, g, beta, D ** -0.5).float()
        err = float((o - ref).abs().max() / ref.abs().max())
        if err < 1e-3:
            return f'hf chunked kernel (max rel err {err:.1e})'
    except Exception as e:
        err = f'{type(e).__name__}: {str(e)[:200]}'
    bc.GDN_IMPL = 'naive'
    return f'naive loop, SLOW (hf kernel: {err})'


def load_stream(gguf, hp):
    """Load on the CPU, then keep the big tensors in pinned RAM and move the small ones to the GPU."""
    t0 = time.time()
    m = bc.Bonsai(gguf, 'cpu', hp=hp, dtype=torch.float16)      # built entirely in RAM first
    bc.TernFn = TernFn16                                         # then switch every layer to streaming
    bc.TLinear.weight = s_weight
    bc.TLinear.vote = s_vote
    for mod in m.modules():
        if isinstance(mod, bc.TLinear):
            mod.packed = mod.packed.pin_memory()
            mod.scales = mod.scales.pin_memory()
            if mod.counter is not None:
                c = torch.empty(mod.out_f, mod.in_f, dtype=torch.int8, pin_memory=True); c.zero_()
                mod.counter = c                      # the CPU zeros made by Bonsai() are freed here
            mod.anchor = nn.Parameter(torch.zeros((), device=DEV), requires_grad=mod.trainable)
        elif isinstance(mod, bc.Dense):
            mod.to(DEV)
    m.E = m.E.pin_memory()
    seen = set()
    rots = list(m._rots.values()) + [getattr(m, 'head_rot', None), m.embed_rot]
    for r in rots:
        if r is None or id(r) in seen: continue
        seen.add(id(r))
        r.H = r.H.to(DEV)
        if r.signs is not None: r.signs = r.signs.to(DEV)
    for L in m.layers:
        for k, v in list(L.items()):
            if torch.is_tensor(v): L[k] = v.to(DEV)
    m.out_norm = m.out_norm.to(DEV)
    m.device = DEV
    m._rope = {}
    print(f'loaded in {time.time() - t0:.0f} s | {m.n_layer} blocks | trainable {m.n_train / 1e9:.2f} B weights | '
          f'RAM: codes {gib(sum(t.packed.numel() for t in m.tlayers)):.1f} GiB, counters '
          f'{gib(sum(t.counter.numel() for t in m.tlayers)):.1f} GiB, embedding {gib(m.E.numel() * 2):.1f} GiB', flush=True)
    return m


# ----------------------------------------------------------------------------- forward pass and loss
OFFLOAD_MIN = 1536   # longer sequences keep their per-block checkpoints in pinned RAM, not in VRAM


class OffloadCkpt(torch.autograd.Function):
    """Gradient checkpointing of one block whose saved input lives in pinned RAM (32 blocks x T x 4096 x 4 bytes would
    be 2 GiB of VRAM at T = 4096). The block is recomputed on the GPU during the backward pass, as with checkpoint()."""
    @staticmethod
    def forward(ctx, h, dummy, i, m):
        ctx.i, ctx.m = i, m
        ctx.buf = torch.empty(h.shape, dtype=h.dtype, pin_memory=True)
        ctx.buf.copy_(h, non_blocking=True)
        with torch.no_grad():
            return m.block(i, h)

    @staticmethod
    def backward(ctx, g):
        h = ctx.buf.to(DEV, non_blocking=True).requires_grad_(True)
        ctx.buf = None
        with torch.enable_grad():
            out = ctx.m.block(ctx.i, h)
        torch.autograd.backward(out, g)
        return h.grad, None, None, None


def hidden(m, ids_cpu, ckpt=True):
    h = m.E[ids_cpu].to(DEV).float()
    if m.embed_rot is not None:
        h = m.embed_rot(h)
    if ckpt and len(ids_cpu) > OFFLOAD_MIN and torch.is_grad_enabled():
        dummy = torch.zeros((), device=DEV, requires_grad=True)      # makes autograd call backward for block 0 too
        for i in range(m.n_layer):
            h = OffloadCkpt.apply(h, dummy, i, m)
    else:
        for i in range(m.n_layer):
            h = checkpoint(m.block, i, h, use_reentrant=False) if ckpt else m.block(i, h)
    return bc.rms(h, m.out_norm, m.eps)


class Head:
    """The output head in row slices (the full head unpacked to fp16 would take 2 GB of VRAM)."""
    def __init__(self, m, rows=16384):
        self.m, self.rows = m, rows
        self.rot = m.head.rot if m.head is not None else getattr(m, 'head_rot', None)

    def chunks(self):
        m = self.m
        V = m.vocab
        for r0 in range(0, V, self.rows):
            r1 = min(V, r0 + self.rows)
            if m.head is not None:
                pk = m.head.packed[r0:r1].to(DEV, non_blocking=True)
                sc = m.head.scales[r0:r1].to(DEV, non_blocking=True)
                W = (bc.unpack(pk).half().reshape(r1 - r0, -1, QK) * sc.half().unsqueeze(-1)).reshape(r1 - r0, m.n_embd)
            else:
                W = m.E[r0:r1].to(DEV, non_blocking=True)
            yield r0, W


class HeadCE(torch.autograd.Function):
    """Sum of cross-entropies over the vocabulary, computed slice by slice (online log-sum-exp)."""
    @staticmethod
    def forward(ctx, x, labels, head):
        xh, xm = _rows(x)
        n = x.shape[0]
        lse = torch.full((n,), -float('inf'), device=x.device)
        tgt = torch.zeros(n, device=x.device)
        for r0, W in head.chunks():
            lg = (xh @ W.t()).float() * xm
            lse = torch.logaddexp(lse, torch.logsumexp(lg, -1))
            idx = ((labels >= r0) & (labels < r0 + W.shape[0])).nonzero().squeeze(1)
            if len(idx):
                tgt[idx] = lg[idx, labels[idx] - r0]
        ctx.save_for_backward(x, labels, lse)
        ctx.head = head
        return (lse - tgt).sum()

    @staticmethod
    def backward(ctx, g):
        x, labels, lse = ctx.saved_tensors
        xh, xm = _rows(x)
        gx = torch.zeros_like(x)
        for r0, W in ctx.head.chunks():
            p = torch.exp((xh @ W.t()).float() * xm - lse[:, None])
            idx = ((labels >= r0) & (labels < r0 + W.shape[0])).nonzero().squeeze(1)
            if len(idx):
                p[idx, labels[idx] - r0] -= 1
            ph, pm = _rows(p)
            gx += (ph @ W).float() * pm
        return gx * g, None, None


def loss_sum(m, head, ids, labels, ckpt=True):
    """Sum of next-token cross-entropies at the positions with labels != -100, and their number."""
    lab = torch.as_tensor(labels, device=DEV)
    pos = (lab != -100).nonzero().squeeze(1)
    h = hidden(m, torch.as_tensor(ids), ckpt)[pos]
    x = head.rot(h) if head.rot is not None else h
    return HeadCE.apply(x.float(), lab[pos], head), len(pos)


@torch.no_grad()
def eval_loss(m, head, data):
    tot = n = 0
    for ids, lab in data:
        l, k = loss_sum(m, head, ids, lab, ckpt=False)
        tot += float(l); n += k
    return tot / n if n else float('nan')


@torch.no_grad()
def wiki_ppl(m, head, ids, n_chunks, n_ctx=512):
    """llama-perplexity's protocol: independent chunks of 512 tokens, score the second half of each."""
    nll = cnt = 0
    first = n_ctx // 2
    for c in range(min(n_chunks, len(ids) // n_ctx)):
        t = ids[c * n_ctx:(c + 1) * n_ctx]
        lab = [-100] * first + t[first + 1:n_ctx] + [-100]
        l, k = loss_sum(m, head, t, lab[:n_ctx], ckpt=False)
        nll += float(l); cnt += k
    return math.exp(nll / cnt)


# ----------------------------------------------------------------------------- data: ToolACE, exactly as in the A100 run
def build_toolace(tok, path, n_call=3400, n_irr=600, n_eval=100, max_len=2048):
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    from huggingface_hub import HfApi, hf_hub_download

    def raw_rows(repo):
        files = [f for f in HfApi().list_repo_files(repo, repo_type='dataset') if f.endswith(('.json', '.jsonl', '.parquet'))]
        rows = []
        for f in files:
            p = hf_hub_download(repo, f, repo_type='dataset')
            if f.endswith('.parquet'):
                import pandas as pd; rows += pd.read_parquet(p).to_dict('records')
            else:
                txt = open(p).read().strip()
                rows += json.loads(txt) if txt.startswith('[') else [json.loads(l) for l in txt.splitlines() if l.strip()]
        return rows

    def safe(n): return re.sub(r'[^a-zA-Z0-9_-]', '_', n)[:64]
    REFUSE = "None of the available tools can do this, so I can't complete the request with a function call."

    def make(query, tools, calls, text=None):
        a = ({'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': safe(n), 'arguments': args}} for n, args in calls]}
             if calls else {'role': 'assistant', 'content': text or REFUSE})
        return {'messages': [{'role': 'user', 'content': query}, a], 'tools': tools}

    TMAP = {'dict': 'object', 'float': 'number', 'tuple': 'array', 'any': 'string', 'int': 'integer', 'str': 'string', 'bool': 'boolean'}

    def schema(p):
        if not isinstance(p, dict): return p
        out = {}
        for k, v in p.items():
            if k == 'type' and isinstance(v, str): out[k] = TMAP.get(v, v if v in ('object', 'string', 'number', 'integer', 'boolean', 'array') else 'string')
            elif k == 'properties' and isinstance(v, dict): out[k] = {pk: schema(pv) for pk, pv in v.items()}
            elif k == 'items': out[k] = schema(v)
            else: out[k] = v
        return out

    def tools_in(system):
        dec = json.JSONDecoder()
        for i, ch in enumerate(system):
            if ch != '[': continue
            try:
                v, _ = dec.raw_decode(system[i:])
            except Exception:
                continue
            if isinstance(v, list) and v and all(isinstance(t, dict) and 'name' in t for t in v): return v
        return None

    def split_top(s):
        parts, depth, q, cur = [], 0, None, ''
        for ch in s:
            if q:
                cur += ch
                if ch == q and not cur.endswith('\\' + q): q = None
                continue
            if ch in '"\'': q = ch
            elif ch in '([{': depth += 1
            elif ch in ')]}': depth -= 1
            if ch == ',' and depth == 0: parts.append(cur); cur = ''
            else: cur += ch
        return parts + [cur] if cur.strip() else parts

    def parse_calls(v):
        v = v.strip()
        if not (v.startswith('[') and v.endswith(']')): return None
        calls = []
        for piece in split_top(v[1:-1]):
            piece = piece.strip()
            if '(' not in piece or not piece.endswith(')'): return None
            name = piece[:piece.index('(')].strip()
            node = ast.parse('f(' + piece[piece.index('(') + 1:-1] + ')', mode='eval').body
            if node.args: return None
            calls.append((name, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}))
        return calls

    def from_toolace(r):
        conv = r['conversations']
        if len(conv) < 2 or conv[0]['from'] != 'user' or conv[1]['from'] != 'assistant': return None
        ts = tools_in(r['system'])
        if not ts: return None
        tools = [{'type': 'function', 'function': {'name': safe(t['name']), 'description': t.get('description', ''),
                  'parameters': schema(t.get('parameters') or {'type': 'object', 'properties': {}})}} for t in ts]
        try:
            calls = parse_calls(conv[1]['value'])
        except Exception:
            return None
        return make(conv[0]['value'], tools, calls or [], None if calls else conv[1]['value'])

    EMPTY_THINK = re.compile(r'<think>\s*</think>\s*')

    def encode_fc(ex):
        # the empty thinking block before the answer is not a training target (as in the A100 run)
        try:
            text = tok.apply_chat_template(bc.norm_messages(ex['messages']), tools=ex['tools'], tokenize=False)
        except Exception:
            return None
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc['input_ids'][:max_len + 1], enc['offset_mapping'][:max_len + 1]
        spans = []
        for mm in bc.ASSIST.finditer(text):
            s = mm.start(1)
            e = EMPTY_THINK.match(text, s)
            if e: s = e.end()
            spans.append((s, mm.end(1)))
        tgt = np.array([any(a <= o[0] < b for a, b in spans) for o in offs])
        labels = [ids[i + 1] if tgt[i + 1] else -100 for i in range(len(ids) - 1)]
        if sum(l != -100 for l in labels) < 4: return None
        return ids[:-1], labels

    rng = random.Random(0)
    ex = [e for e in (from_toolace(r) for r in raw_rows('Team-ACE/ToolACE')) if e]
    calls = [e for e in ex if 'tool_calls' in e['messages'][1]]
    irr = [e for e in ex if 'tool_calls' not in e['messages'][1]]
    rng.shuffle(calls); rng.shuffle(irr)

    def take(rows, n):
        out = []
        for r in rows:
            e = encode_fc(r)
            if e: out.append(e)
            if len(out) == n: break
        return out
    ev = take(calls[:300], n_eval)
    train = take(calls[300:], n_call) + take(irr, n_irr)
    rng.shuffle(train)
    stats = dict(source='toolace', train=len(train), eval=len(ev), mean_tokens=float(np.mean([len(x[0]) for x in train])),
                 mean_targets=float(np.mean([sum(l != -100 for l in x[1]) for x in train])))
    tgt0 = tok.decode([t for t in next(x for x in train if '<tool_call>' in tok.decode([t for t in x[1] if t != -100]))[1] if t != -100])
    assert '<think>' not in tgt0 and '</think>' not in tgt0, 'think block is still a training target'
    pickle.dump((train, ev, stats), open(path, 'wb'))
    return train, ev, stats


# ----------------------------------------------------------------------------- commands
def get_model_files(a):
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer
    repo, tok_name, ref = MODELS[a.model]
    gguf = a.gguf
    if not gguf:
        cand = [f for f in HfApi().list_repo_files(repo) if f.endswith('.gguf') and 'PQ2_0' in f and 'MTP' not in f and 'mmproj' not in f]
        gguf = hf_hub_download(repo, cand[0], local_dir=os.path.join(HERE, 'models'))
    return gguf, AutoTokenizer.from_pretrained(tok_name), ref


def wiki_ids(tok):
    from datasets import load_dataset
    wt = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
    open(os.path.join(HERE, 'wiki.txt'), 'w').write(wt[:60000])
    return tok(wt[:60000], add_special_tokens=False)['input_ids']


def gpu_info():
    p = torch.cuda.get_device_properties(0)
    return dict(gpu=p.name, vram_gib=round(gib(p.total_memory), 2), torch=torch.__version__, cuda=torch.version.cuda)


def cmd_check(a):
    info = gpu_info()
    print('GPU:', info, flush=True)
    print('gated delta rule:', set_gdn(), flush=True)
    gguf, tok, ref = get_model_files(a)
    m = load_stream(gguf, dict(tau=1e9, vote=0.1, leak=0.0))
    head = Head(m)
    ids = wiki_ids(tok)
    llama = os.path.join(HERE, 'llama.cpp', 'build', 'bin', 'llama-perplexity')
    if os.path.exists(llama):
        r = subprocess.run([llama, '-m', gguf, '-f', os.path.join(HERE, 'wiki.txt'), '-c', '512', '-b', '512', '--chunks', '8',
                            '-ngl', '0'], capture_output=True, text=True)
        mt = re.search(r'Final estimate: PPL = ([0-9.]+)', r.stdout + r.stderr)
        if mt: ref = float(mt.group(1)); print(f'llama.cpp (CPU) reference perplexity: {ref:.3f}')
    t0 = time.time()
    ppl = wiki_ppl(m, head, ids, 8)
    print(f'WikiText-2 perplexity, 8 x 512 tokens: ours {ppl:.3f} vs llama.cpp {ref:.3f} ({100 * (ppl / ref - 1):+.2f}%), {time.time() - t0:.0f} s', flush=True)
    assert abs(ppl / ref - 1) < 0.03, 'PORT MISMATCH: stop here: the numbers below would not be valid'
    m.set_voting(True)
    res = dict(info, ppl_ours=ppl, ppl_llamacpp=ref)
    for T in sorted({1024, 2048, a.max_len}):
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        t = ids[:T + 1]
        l, k = loss_sum(m, head, t[:-1], t[1:])
        (l / k).backward()
        for mod in m.tlayers: mod.anchor.grad = None
        torch.cuda.synchronize()
        res[f'step_{T}'] = dict(seconds=time.time() - t0, peak_vram_gib=gib(torch.cuda.max_memory_allocated()))
        print(f'one training step on {T} tokens: {res[f"step_{T}"]["seconds"]:.1f} s, peak VRAM '
              f'{res[f"step_{T}"]["peak_vram_gib"]:.2f} GiB', flush=True)
    # the RAM-offloaded checkpointing must give the same votes as the standard one
    global OFFLOAD_MIN
    t = ids[:1601]
    snaps = []
    for off in (10 ** 9, 0):
        for mod in m.tlayers: mod.counter.zero_()
        OFFLOAD_MIN = off
        torch.manual_seed(123)
        l, k = loss_sum(m, head, t[:-1], t[1:])
        (l / k).backward()
        for mod in m.tlayers: mod.anchor.grad = None
        snaps.append([mod.counter.clone() for mod in m.tlayers[:8]])
    OFFLOAD_MIN = 1536
    eq = sum(int(((a == b) & ((a != 0) | (b != 0))).sum()) for a, b in zip(*snaps))
    nzs = sum(int(((a != 0) | (b != 0)).sum()) for a, b in zip(*snaps))
    agree = eq / max(1, nzs)
    print(f'offloaded vs standard checkpointing: {100 * agree:.2f}% of the {nzs:,} non-zero counters identical after one step',
          flush=True)
    res['offload_agreement'] = agree
    assert nzs > 0 and agree > 0.9, 'OFFLOAD MISMATCH: stop here: the numbers below would not be valid'
    for mod in m.tlayers: mod.counter.zero_()
    m.set_voting(False)
    assert m.flips() == 0
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, 'runs', f'check_{a.model}.json'), 'w'), indent=1)
    print('CHECK PASSED', flush=True)


def save_state(m, path, step):
    torch.save(dict(step=step, codes={t.name: t.packed for t in m.tlayers}, counters={t.name: t.counter for t in m.tlayers},
                    flips={t.name: t.flips for t in m.tlayers}), path + '.tmp')
    os.replace(path + '.tmp', path)


def load_state(m, path):
    d = torch.load(path)
    for t in m.tlayers:
        t.packed.copy_(d['codes'][t.name]); t.counter.copy_(d['counters'][t.name]); t.flips = d['flips'][t.name]
    return d['step']


def cmd_train(a):
    info = gpu_info()
    print('GPU:', info, flush=True)
    print('gated delta rule:', set_gdn(), flush=True)
    gguf, tok, ref = get_model_files(a)
    run = a.run or (os.path.splitext(os.path.basename(a.data))[0] if a.data else f'bonsai2_{a.model}_toolace_ram')
    out = os.path.join(HERE, 'runs', run); os.makedirs(out, exist_ok=True)
    res_path, st_path = os.path.join(out, 'result.json'), os.path.join(out, 'state.pt')
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    if a.data:      # (train, eval, stats) pickle of (input ids, labels) pairs, prepared elsewhere
        train, ev, stats = pickle.load(open(a.data, 'rb'))
        too_long = [x for x in train if len(x[0]) > a.max_len]
        assert not too_long, f'{len(too_long)} examples longer than --max_len {a.max_len}'
    else:
        train, ev, stats = build_toolace(tok, os.path.join(HERE, f'data_toolace_{a.model}.pkl'), max_len=a.max_len)
    total = a.steps if a.steps > 0 else a.epochs * len(train)
    print(f'data: {json.dumps(stats)}', flush=True)
    m = load_stream(gguf, dict(tau=a.tau, vote=a.vote, leak=a.leak))
    head = Head(m)
    ids_wiki = wiki_ids(tok)
    res.update(info, model=a.model, gguf=os.path.basename(gguf), data=stats, hp=dict(tau=a.tau, vote=a.vote, leak=a.leak))
    if 'before' not in res:
        t0 = time.time()
        res['before'] = dict(eval_loss=eval_loss(m, head, ev), wiki_ppl=wiki_ppl(m, head, ids_wiki, 16))
        json.dump(res, open(res_path, 'w'), indent=1)
        print(f'before: {res["before"]} ({(time.time() - t0) / 60:.0f} min)', flush=True)
    step = load_state(m, st_path) if os.path.exists(st_path) else 0
    if step: print(f'resumed at step {step} (codes and counters restored)', flush=True)
    torch.manual_seed(a.seed + step)
    m.set_voting(True)
    torch.cuda.reset_peak_memory_stats()
    t0 = last = time.time(); hist, toks = [], 0
    try:
        while step < total and time.time() - t0 < a.hours * 3600:
            ids, lab = train[step % len(train)]
            l, k = loss_sum(m, head, ids, lab)
            (l / k).backward()
            for mod in m.tlayers: mod.anchor.grad = None
            hist.append(float(l) / k); toks += len(ids); step += 1
            if step % 10 == 0:
                el = time.time() - t0
                print(f'[{el / 60:6.1f} min] step {step}/{total} | loss (last 10) {np.mean(hist[-10:]):.4f} | weights changed '
                      f'{100 * m.flips() / m.n_train:.5f}% | {toks / el:,.0f} tok/s | {el / len(hist):.1f} s/step | '
                      f'peak VRAM {gib(torch.cuda.max_memory_allocated()):.2f} GiB', flush=True)
            if time.time() - last > a.save_min * 60:
                save_state(m, st_path, step); last = time.time()
    except KeyboardInterrupt:
        print('interrupted: saving state, run the same command to resume', flush=True)
        save_state(m, st_path, step); raise
    m.set_voting(False)
    save_state(m, st_path, step)
    res['train'] = dict(steps=step, hours=res.get('train', {}).get('hours', 0) + (time.time() - t0) / 3600,
                        tokens=res.get('train', {}).get('tokens', 0) + toks, peak_vram_gib=gib(torch.cuda.max_memory_allocated()),
                        loss_curve=[float(np.mean(hist[i:i + 10])) for i in range(0, len(hist), 10)])
    json.dump(res, open(res_path, 'w'), indent=1)
    if step < total:
        print(f'stopped at step {step} (time budget); run the same command to continue', flush=True); return
    res['after'] = dict(eval_loss=eval_loss(m, head, ev), wiki_ppl=wiki_ppl(m, head, ids_wiki, 16))
    print(f"after: {res['after']}", flush=True)
    g_out = os.path.join(out, f'{run}.gguf')
    changed, total = m.export_gguf(g_out)
    res['weights_changed'], res['weights_changed_pct'] = changed, 100 * changed / total
    json.dump(res, open(res_path, 'w'), indent=1)
    b, f = res['before'], res['after']
    print(f"\n== {info['gpu']} ({info['vram_gib']} GiB), peak VRAM {res['train']['peak_vram_gib']:.2f} GiB, "
          f"{res['train']['hours']:.1f} h, {step} steps, {res['train']['tokens'] / 1e6:.2f} M tokens")
    print(f"held-out loss {b['eval_loss']:.4f} -> {f['eval_loss']:.4f} | WikiText-2 {b['wiki_ppl']:.2f} -> {f['wiki_ppl']:.2f}")
    print(f"weights changed {changed:,} of {total:,} ({res['weights_changed_pct']:.4f}%)")
    print(f'fine-tuned model: {g_out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['check', 'train'])
    p.add_argument('--model', default='9b', choices=list(MODELS))
    p.add_argument('--gguf', default='', help='use this GGUF instead of downloading')
    p.add_argument('--run', default='')
    p.add_argument('--steps', type=int, default=450, help='450 = the A100 ToolACE run; 0 = epochs x training examples')
    p.add_argument('--epochs', type=int, default=1, help='with --steps 0')
    p.add_argument('--data', default='', help='training pickle: (train, eval, stats)')
    p.add_argument('--hours', type=float, default=24.0, help='stop (resumably) after this long')
    p.add_argument('--save_min', type=float, default=30.0)
    p.add_argument('--max_len', type=int, default=2048)
    p.add_argument('--tau', type=float, default=32.0)
    p.add_argument('--vote', type=float, default=0.1)
    p.add_argument('--leak', type=float, default=0.003)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--vram_cap_gib', type=float, default=0, help='make PyTorch fail above this much VRAM')
    a = p.parse_args()
    assert torch.cuda.is_available(), 'no CUDA GPU visible to PyTorch'
    if a.vram_cap_gib:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    {'check': cmd_check, 'train': cmd_train}[a.cmd](a)
