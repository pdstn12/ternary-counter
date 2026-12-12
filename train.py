#!/usr/bin/env python
"""Fine-tune a ternary LLM with int8 counters, keeping the whole training state in system RAM.

Your own data (one JSON object per line, {"prompt": ..., "completion": ...}):
  python train.py --model microsoft/bitnet-b1.58-2B-4T-bf16 --data train.jsonl --out runs/mine

The paper's RTE setting on TriLM 560M (loss and accuracy on the label words, as in the paper):
  python train.py --model SpectraSuite/TriLM_560M_Unpacked --task rte --out runs/rte_s0

Simulate a smaller card on a bigger one: --vram_cap_gib 4 (PyTorch raises out-of-memory above the cap).

Writes to --out: patch.npz (the changed weights), result.json (loss, accuracy, peak VRAM, RAM state, time).
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from ternary_counter import convert, head_loss, load_patch, save_patch, state_report
from ternary_counter.ram_counter import set_voting

GIB = 2 ** 30


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--data', help='training file, jsonl with "prompt" and "completion"')
    p.add_argument('--eval_data', help='held-out jsonl; its loss is reported before and after')
    p.add_argument('--task', choices=['rte'], help='built-in example instead of --data')
    p.add_argument('--epochs', type=float, default=2)
    p.add_argument('--steps', type=int, default=-1, help='overrides --epochs; 0 = only evaluate')
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--max_len', type=int, default=192)
    p.add_argument('--tau', type=float, default=32, help='flip threshold')
    p.add_argument('--vote', type=float, default=0.1, help='vote scale: the learning rate of the counter')
    p.add_argument('--leak', type=float, default=0.003)
    p.add_argument('--kappa', type=float, default=0.0, help='0 = counters start at zero. Above 0 they start from the rounding '
                   'residual of the float weights in the checkpoint; the BitNet runs in research/ used 0.5')
    p.add_argument('--act_quant', default='auto', choices=['auto', '0', '1'], help='int8 activations; auto = only for BitNet models')
    p.add_argument('--patch', help='start from a patch.npz written by an earlier run')
    p.add_argument('--vram_cap_gib', type=float, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if bool(a.data) == bool(a.task):
        p.error('give either --data or --task')
    return a


# --------------------------------------------------------------------------------------------------- data
def read_jsonl(path, tok, max_len):
    out = []
    for line in open(path, encoding='utf-8'):
        if not line.strip():
            continue
        r = json.loads(line)
        p = tok(r['prompt'])['input_ids']
        c = tok(r['completion'], add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
        p = p[-max(1, max_len - len(c)):]                     # a long prompt loses its beginning, never the answer
        ids = (p + c)[:max_len]
        out.append((ids, ([-100] * (len(p) - 1) + c + [-100])[:len(ids)]))      # labels are shifted by one
    return out


def rte(tok, a):
    """GLUE RTE as in the paper: 1,000 training examples, 300 others held out for tuning, 277 for the test."""
    from datasets import load_dataset
    ds = load_dataset('nyu-mll/glue', 'rte')
    fmt = lambda r: (f"{r['sentence1'].strip()}\nQuestion: Does this imply that \"{r['sentence2'].strip()}\"? Yes or No?\nAnswer:", r['label'])
    pool = ds['train'].shuffle(seed=1234)
    tr = pool.select(range(300, len(pool))).shuffle(seed=a.seed).select(range(1000))
    words = []
    for w in (' Yes', ' No'):
        words.append(next(i for i in tok(w, add_special_tokens=False)['input_ids'] if tok.decode([i]).strip()))
    return [fmt(r) for r in tr], [fmt(r) for r in ds['validation']], words


def batches(data, bs, rng):
    """Shuffled batches of examples with similar length."""
    order = list(range(len(data))); rng.shuffle(order)
    out = []
    for i in range(0, len(order), bs * 16):
        c = sorted(order[i:i + bs * 16], key=lambda j: len(data[j][0]))
        out += [c[k:k + bs] for k in range(0, len(c), bs)]
    rng.shuffle(out)
    return [[data[j] for j in b] for b in out]


# --------------------------------------------------------------------------------------------------- losses
class Objective:
    def __init__(self, model, tok, head, a, words=None):
        self.model, self.tok, self.a = model, tok, a
        self.head = head
        self.words = None if words is None else head[words].to(a.device).float()

    def hidden(self, ids, mask):
        return self.model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def label_logits(self, batch):
        e = self.tok([p for p, _ in batch], return_tensors='pt', padding=True, truncation=True, max_length=self.a.max_len)
        ids, m = e['input_ids'].to(self.a.device), e['attention_mask'].to(self.a.device)
        h = self.hidden(ids, m)
        return h[torch.arange(len(h), device=h.device), m.sum(1) - 1].float() @ self.words.t()

    def __call__(self, batch):
        if self.words is not None:
            return F.cross_entropy(self.label_logits(batch), torch.tensor([y for _, y in batch], device=self.a.device))
        T = max(len(i) for i, _ in batch)
        ids = torch.tensor([i + [self.tok.pad_token_id] * (T - len(i)) for i, _ in batch], device=self.a.device)
        lab = torch.tensor([l + [-100] * (T - len(l)) for _, l in batch], device=self.a.device)
        m = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i, _ in batch], device=self.a.device)
        return head_loss(self.hidden(ids, m), lab, self.head)

    @torch.no_grad()
    def evaluate(self, data):
        self.model.eval()
        tot = n = right = 0
        for i in range(0, len(data), self.a.bs):
            b = data[i:i + self.a.bs]
            if self.words is not None:
                right += int((self.label_logits(b).argmax(1).cpu() == torch.tensor([y for _, y in b])).sum()); n += len(b)
            else:
                k = sum(l != -100 for _, lab in b for l in lab)
                tot += float(self(b)) * k; n += k
        self.model.train()
        return dict(accuracy=right / n) if self.words is not None else dict(loss=tot / n)


def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)
    cuda = a.device.startswith('cuda')
    if cuda:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        if a.vram_cap_gib:
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gib * GIB / torch.cuda.get_device_properties(0).total_memory))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side, tok.truncation_side = 'right', 'left'
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype='auto', low_cpu_mem_usage=True)
    quant_act = 'bitnet' in model.config.model_type if a.act_quant == 'auto' else a.act_quant == '1'
    layers, head = convert(model, a.vote, a.tau, a.leak, quant_act, a.kappa, half=cuda)      # state is built in RAM
    if a.patch:
        load_patch(layers, a.patch)
    torch.nn.Module.to(model, a.device)                       # moves norms, scales and rotary tables only
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    st = state_report(layers, head)
    print(f'{st["weights"] / 1e6:,.1f} M ternary weights in {len(layers)} layers | RAM: counters {st["counters"] / GIB:.2f} GiB, '
          f'2-bit weights {st["packed"] / GIB:.2f} GiB, head and embedding {st["head_table"] / GIB:.2f} GiB', flush=True)
    if cuda:
        print(f'GPU memory held between steps: {torch.cuda.memory_allocated() / GIB:.3f} GiB', flush=True)

    if a.task:
        train, test, words = rte(tok, a)
    else:
        train, words = read_jsonl(a.data, tok, a.max_len), None
        test = read_jsonl(a.eval_data, tok, a.max_len) if a.eval_data else []
    obj = Objective(model, tok, head, a, words)
    res = dict(args=vars(a), state=st)
    if test:
        res['before'] = obj.evaluate(test); print('before:', res['before'], flush=True)

    steps = a.steps if a.steps >= 0 else math.ceil(len(train) / a.bs) * a.epochs
    steps = int(steps)
    rng, todo, t0, log = random.Random(a.seed), [], time.time(), []
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    set_voting(layers, True)
    for step in range(1, steps + 1):
        todo = todo or batches(train, a.bs, rng)
        loss = obj(todo.pop())
        loss.backward()                                       # every layer updates itself in here
        for l in layers:
            l.anchor.grad = None
        log.append(loss.item())
        if step <= 3 or step % 10 == 0 or step == steps:
            vram = f' | peak VRAM {torch.cuda.max_memory_allocated() / GIB:.2f} GiB' if cuda else ''
            print(f'step {step}/{steps} loss {sum(log[-10:]) / len(log[-10:]):.4f} | {(time.time() - t0) / step:.2f} s/step | '
                  f'flips {sum(l.flips for l in layers):,}{vram}', flush=True)
    set_voting(layers, False)

    if steps:
        n = save_patch(layers, os.path.join(a.out, 'patch.npz'))
        res.update(steps=steps, s_per_step=(time.time() - t0) / steps, loss=log, weights_changed=n, changed_pct=100 * n / st['weights'])
        print(f'{n:,} weights changed ({res["changed_pct"]:.4f}%) -> {a.out}/patch.npz', flush=True)
    if cuda:
        res.update(gpu=torch.cuda.get_device_name(0), peak_vram_gib=torch.cuda.max_memory_allocated() / GIB)
    if test:
        res['after'] = obj.evaluate(test); print('after: ', res['after'], flush=True)
    json.dump(res, open(os.path.join(a.out, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
