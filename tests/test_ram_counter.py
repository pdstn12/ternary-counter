"""CPU checks of the RAM-resident trainer. No downloads, no GPU: python tests/test_ram_counter.py"""
import json, os, subprocess, sys, tempfile
from types import SimpleNamespace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'research', 'src')]
import torch
import torch.nn as nn
import torch.nn.functional as F
import bitnet_cpu_finetune as ref                              # the script behind the paper's runs
from ternary_counter import RamTernaryLinear, head_loss, load_patch, save_patch
from ternary_counter.ram_counter import _HeadCE, counter_step, pack, unpack

HP = dict(vote=0.6, tau=4, leak=0.05)                          # aggressive, so that weights do flip in a few steps


def ternary_weight(rows, cols, per_row=False):
    t = torch.randint(-1, 2, (rows, cols)).float()
    return t * (torch.rand(rows, 1) + 0.5 if per_row else 0.37)


def test_pack_roundtrip():
    for cols in (1, 3, 4, 130):
        t = torch.randint(-1, 2, (7, cols), dtype=torch.int8)
        assert torch.equal(unpack(pack(t), cols), t)


def test_same_updates_as_the_paper_code():
    """Same seed, same inputs: outputs, input gradients, counters and weights match the research script exactly."""
    for per_row in (False, True):
        for quant in (False, True):
            torch.manual_seed(1)
            W = ternary_weight(24, 32, per_row)
            args = SimpleNamespace(tau=HP['tau'], vote_scale=HP['vote'], leak=HP['leak'], kappa=0.0, reset='zero', act_quant=int(quant),
                                   fp16_matmul=0, grad_ternary=0)
            lin = nn.Linear(32, 24, bias=False); lin.weight.data = W.clone()
            a = ref.TernaryLinear(lin, 'counter', args)
            b = RamTernaryLinear(W, HP, quant_act=quant, half=False); b.voting = True
            for step in range(30):
                x = torch.randn(2, 5, 32); tgt = torch.randn(2, 5, 24); grads = []
                for layer in (a, b):
                    xi = x.clone().requires_grad_(True)
                    torch.manual_seed(100 + step)
                    y = layer(xi); ((y - tgt) ** 2).mean().backward()
                    grads.append((y.detach(), xi.grad))
                assert torch.allclose(grads[0][0], grads[1][0]) and torch.allclose(grads[0][1], grads[1][1])
                assert torch.equal(a.c, b.counter), step
                assert torch.equal(a.t, b.ternary()), step
            assert a.flips == b.flips > 0


def test_slices_cover_every_row():
    import ternary_counter.ram_counter as rc
    old, rc.SLICE = rc.SLICE, 64                               # two rows per slice
    try:
        t = torch.zeros(9, 32, dtype=torch.int8); p, c = pack(t), torch.zeros(9, 32, dtype=torch.int8)
        G = torch.ones(9, 32)
        for _ in range(8):
            counter_step(p, c, 32, G, vote=1.0, tau=4)
        assert torch.equal(unpack(p, 32), torch.full((9, 32), -1, dtype=torch.int8))      # moves against the gradient
    finally:
        rc.SLICE = old


def test_fp16_path():
    torch.manual_seed(0)
    W = ternary_weight(48, 64); x = torch.randn(10, 64) * 1e-4; gy = torch.randn(10, 48) * 1e-6      # would underflow in fp16
    out = []
    for half in (False, True):
        l = RamTernaryLinear(W, HP, half=half)
        xi = x.clone().requires_grad_(True); y = l(xi); y.backward(gy); out.append((y.detach(), xi.grad))
    for u, v in zip(*out):
        assert (u - v).abs().max() < 5e-3 * u.abs().max()


def test_head_loss():
    torch.manual_seed(0)
    table = torch.randn(101, 16).half(); lab = torch.randint(0, 101, (2, 9)); lab[0, :4] = -100
    h1 = torch.randn(2, 9, 16, requires_grad=True); h2 = h1.detach().clone().requires_grad_(True)
    l1 = head_loss(h1, lab, table, rows=10); l1.backward()
    l2 = F.cross_entropy((h2 @ table.float().t()).reshape(-1, 101), lab.reshape(-1), ignore_index=-100); l2.backward()
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(h1.grad, h2.grad, atol=1e-6)


def test_state_stays_in_ram():
    """model.to(device) must not move the state: 'meta' stands in for a GPU."""
    l = RamTernaryLinear(ternary_weight(8, 16), HP, half=False).to('meta')
    assert l.beta.device.type == 'meta'
    assert {l.packed.device.type, l.counter.device.type, l.packed0.device.type} == {'cpu'}
    assert not any(k for k in l.state_dict() if 'counter' in k or 'packed' in k)


def test_patch_roundtrip():
    torch.manual_seed(0)
    W = ternary_weight(24, 30)
    l = RamTernaryLinear(W, HP, half=False); l.voting = True
    for _ in range(20):
        l(torch.randn(4, 30, requires_grad=True)).sum().backward()
    with tempfile.TemporaryDirectory() as d:
        n = save_patch([l], f'{d}/p.npz')
        m = RamTernaryLinear(W, HP, half=False); load_patch([m], f'{d}/p.npz')
        assert 0 < n == int((m.ternary() != RamTernaryLinear(W, HP, half=False).ternary()).sum())
        assert torch.equal(m.ternary(), l.ternary())


def test_train_script_end_to_end():
    """train.py on a tiny random BitNet and a tiny Llama: the loss falls, the patch reproduces the final loss."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BitNetConfig, BitNetForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    words = ['<eos>', '<unk>'] + [f'w{i}' for i in range(60)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token='<unk>')); t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token='<eos>', unk_token='<unk>')
    for Cfg, LM, tied in ((BitNetConfig, BitNetForCausalLM, True), (LlamaConfig, LlamaForCausalLM, False)):
        torch.manual_seed(0)
        model = LM(Cfg(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=tied, bos_token_id=0, eos_token_id=0,
                       pad_token_id=0))
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(f'{d}/m'); tok.save_pretrained(f'{d}/m')
            with open(f'{d}/x.jsonl', 'w') as f:
                for i in range(40):
                    f.write(json.dumps(dict(prompt=f'w{i % 8} w{(i * 3) % 8 + 10}', completion=f'w{i % 8 + 20} w{i % 8 + 30}')) + '\n')
            base = [sys.executable, f'{ROOT}/train.py', '--model', f'{d}/m', '--data', f'{d}/x.jsonl', '--eval_data', f'{d}/x.jsonl', '--device', 'cpu']
            def run(*extra):
                r = subprocess.run(base + list(extra), capture_output=True, text=True, cwd=ROOT)
                assert r.returncode == 0, r.stdout + r.stderr[-3000:]
            run('--out', f'{d}/a', '--steps', '150', '--vote', '0.5', '--tau', '8')
            a = json.load(open(f'{d}/a/result.json'))
            run('--out', f'{d}/b', '--steps', '0', '--patch', f'{d}/a/patch.npz')
            b = json.load(open(f'{d}/b/result.json'))
        print(f'   {LM.__name__}: loss {a["before"]["loss"]:.3f} -> {a["after"]["loss"]:.3f}, {a["changed_pct"]:.1f}% changed')
        # the random output head is frozen, so this toy loss cannot go below ~2.86 (the research script stops there too)
        assert a['after']['loss'] < 0.85 * a['before']['loss'] and a['weights_changed'] > 0
        assert abs(b['after']['loss'] - a['after']['loss']) < 1e-4
        assert a['state']['bytes_per_weight'] == 1.25


def test_bonsai_streaming():
    """train_bonsai.py: the streamed vote equals the in-memory vote, and the sliced head equals cross_entropy."""
    import train_bonsai as tb
    from ternary_counter import bonsai as bc
    tb.DEV, hp, layers = 'cpu', dict(vote=0.6, tau=4, leak=0.05), []
    torch.manual_seed(0)
    codes = torch.randint(-1, 2, (12, 256), dtype=torch.int8)
    for _ in range(2):
        layers.append(bc.TLinear('x', bc.pack(codes), torch.full((12, 2), 0.5).half(), None, True, hp))
    for step in range(20):
        G = torch.randn(12, 256)
        torch.manual_seed(step); layers[0].vote(G)
        torch.manual_seed(step); tb.s_vote(layers[1], G)
        assert torch.equal(layers[0].counter, layers[1].counter) and torch.equal(layers[0].packed, layers[1].packed)
    assert layers[0].flips == layers[1].flips > 0
    E = torch.randn(70, 16).half(); lab = torch.randint(0, 70, (9,))
    head = tb.Head(SimpleNamespace(head=None, head_rot=None, vocab=70, E=E, n_embd=16), rows=16)
    x1 = torch.randn(9, 16, requires_grad=True); x2 = x1.detach().clone().requires_grad_(True)
    tb.HeadCE.apply(x1, lab, head).backward(); F.cross_entropy(x2 @ E.float().t(), lab, reduction='sum').backward()
    assert (x1.grad - x2.grad).abs().max() < 0.02 * x2.grad.abs().max()


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok ', k)
