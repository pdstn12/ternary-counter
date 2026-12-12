# Ternary Counter: fine-tune ternary LLMs with the training state in RAM

Fine-tuning a ternary LLM (weights in {−1, 0, +1}) normally needs a full-precision copy of every weight plus optimizer moments: about 16 bytes per weight, on the GPU. Here each weight keeps **one int8 counter** instead, and both the counters and the 2-bit weights **stay in system RAM**. The model is ternary before, during and after training.

📄 **Paper (PDF):** [Fine-Tuning Ternary LLMs Without Master Weights: Sparse Threshold Updates with 1-Byte State](paper/ternary_counter_paper.pdf) (Bacem Ben Hamed, 2026)

## How it works

Each weight `t` has a counter `c`. `G` is the gradient of its layer:

```
s = -vote * G / rms(G)                        # normalized vote
c = clip(c + floor(s + u), -127, 127)         # u ~ U[0, 1): unbiased integer vote
if |c| >= tau:  t = clip(t + sign(c), -1, 1);  c = 0
```

Votes that agree add up until the weight moves one step. Votes that disagree cancel. A small leak fades old evidence. The paper's setting is `tau 32`, `vote 0.1`, `leak 0.003`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/memory-flow-dark.svg">
  <img alt="Counters, 2-bit weights and the embedding stay in system RAM. The GPU holds one matrix, its gradient, the batch activations and one slice of the output head." src="assets/memory-flow-light.svg" width="880">
</picture>

**One training step, seen from memory:**

| | RAM | GPU |
|---|---|---|
| forward | 2-bit weights, counters, embedding table | one matrix at a time, unpacked to fp16 for its matmul |
| backward | | the same matrix again, and its gradient |
| update, inside that layer's backward | counters and changed weights written back | counters visit in slices; the gradient is dropped |
| between steps | **everything above** | norms, scales and rotary tables |

So a gradient never exists for the whole model, and VRAM depends on the largest matrix and on the activations (batch size × length), not on the number of weights.

| model | trained weights | training state in RAM (1.25 B/weight) | QAT + AdamW state (16 B/weight) |
|---|---|---|---|
| TriLM 560M | 0.45 B | 0.5 GiB | 6.7 GiB |
| BitNet b1.58 2B | 2.1 B | 2.4 GiB | 31 GiB |
| Ternary Bonsai 2 9B | 6.91 B | 8.0 GiB | 103 GiB |

These sizes are computed from the weight counts. The embedding table (fp16) and a copy of the original 2-bit weights, used to write the patch, come on top. The price is speed: matrices cross the PCIe bus on every step.

> **Status.** On CPU, the RAM trainer reproduces the paper's update code exactly: same counters, same weights ([tests](tests/test_ram_counter.py)). Its VRAM and speed on a GPU **have not been measured yet**; [`examples/kaggle_ram_training.ipynb`](examples/kaggle_ram_training.ipynb) measures both on a free T4 with PyTorch capped at 4 GiB. The memory figures in the paper come from the earlier version, which kept the state on the GPU (6.5 GB peak for BitNet 2B, 23.8 GB for the 9B).

## Quick start

```bash
pip install -r requirements.txt
python tests/test_ram_counter.py        # CPU, no downloads

# your data: one {"prompt": ..., "completion": ...} per line
python train.py --model microsoft/bitnet-b1.58-2B-4T-bf16 --data train.jsonl --eval_data dev.jsonl --out runs/mine

# the paper's RTE setting on TriLM 560M
python train.py --model SpectraSuite/TriLM_560M_Unpacked --task rte --out runs/rte_s0

# start from a saved fine-tune and only evaluate
python train.py --model ... --data train.jsonl --eval_data dev.jsonl --patch runs/mine/patch.npz --steps 0 --out runs/eval
```

The result is a **patch** (`patch.npz`): the positions and new values of the weights that changed. In the paper's runs it was under 0.5 MB.

For the 9B model, `train_bonsai.py` trains the released 2-bit GGUF and writes a GGUF that runs in llama.cpp. Its header lists the commands.

## Results

All numbers are from the paper. Settings were chosen on held-out data; bars show the mean and standard deviation over 3 seeds.

### It learns as well as other methods that keep the model ternary

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy-dark.svg">
  <img alt="Task scores. RTE: 51.3 before, counter 63.4, stochastic rounding 64.7, Low-Rank Ternary Adaptation 61.1, QAT 50.8, merged LoRA 51.3. AG News: 28.0, 87.7, 86.5, not run, 84.3, 28.0. Tunisian sentiment: 26.8, 72.2, 72.8, 72.9, 61.3, 26.8." src="assets/accuracy-light.svg" width="880">
</picture>

The counter, stochastic rounding and Low-Rank Ternary Adaptation are within seed noise of each other. LoRA learns as an adapter, but its gain disappears when it is merged back into ternary weights. QAT uses fp32 on TriLM, and bf16 with 8-bit AdamW on BitNet.

The counter used normal gradients on RTE and Tunisian. On AG News it used **ternary gradients**: the output gradient is randomly rounded to {−1, 0, +1} times one scale per token before the vote. That option is in `research/` (`--grad_ternary 1`), not in `train.py`. It cost about 5 points on RTE in a two-seed ablation, so the final setting leaves it off.

### It changes far fewer weights

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/weights-changed-dark.svg">
  <img alt="Share of weights changed, log scale. RTE: counter 0.0037%, stochastic rounding 3.09%, Low-Rank Ternary Adaptation 6.9%. Tunisian: 0.0079%, 0.70%, 10.2%." src="assets/weights-changed-light.svg" width="880">
</picture>

A fine-tune ships as a patch of 0.10 MB for TriLM and 0.48 MB for BitNet.

### Accumulating votes is what makes sparse updates learn

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/same-sparsity-dark.svg">
  <img alt="RTE accuracy at about the same number of changed weights: before 51.3, counter 62.6, Bop 63.1, matched stochastic rounding 50.9, one-shot top-k 47.3." src="assets/same-sparsity-light.svg" width="880">
</picture>

With about as many changed weights, stochastic rounding and one-shot top-k learn nothing. Bop, which also accumulates evidence and flips at a threshold, matches the counter.

### It needs less GPU memory than QAT, even with the state on the GPU

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-memory-dark.svg">
  <img alt="Peak GPU memory. TriLM 560M: counter 2.2 GB, QAT 9.1 GB. BitNet 2B: counter 6.5 GB, QAT with bf16 and 8-bit AdamW 15.7 GB, fp32 QAT runs out of memory on 40 GB." src="assets/gpu-memory-light.svg" width="880">
</picture>

These peaks were measured with the earlier trainer, which keeps the counters and weights **on the GPU**. The RAM trainer is not in this chart because it has not been measured yet.

### 9B on one GPU

Ternary Bonsai 2 9B, 450 steps (19 minutes) on ToolACE, 0.006% of the weights changed. BFCL accuracy:

| | before | after | |
|---|---|---|---|
| thinking off (1,798 examples) | 83.3% | **85.5%** | p = 0.006 |
| thinking on (700 examples) | **87.7%** | 71.3% | the model largely lost its thinking mode |

**Why 23.8 GB for a model that is 2.4 GB on disk?** The peak was measured on an earlier run of the same model, on agent data with sequences of up to 4,096 tokens, with everything on an A100:

| on the GPU | size | in the RAM trainer |
|---|---|---|
| int8 counters, 6.91 B × 1 byte | 6.4 GB | in RAM |
| 2-bit weights, 6.91 B × 0.25 byte | 1.6 GB | in RAM |
| embedding and output head, unpacked to bf16 | about 1.9 GB | in RAM, sent in slices |
| saved input of each of the 32 blocks | about 1 GB | in RAM above 1,536 tokens |
| temporary: activations of the block being recomputed, logits, gradient and vote buffers | about 13 GB (the remainder) | on the GPU, with the logits and the vote done in slices |

Only the total was measured. The first four rows are computed from tensor sizes, and the last is what is left.

### Would ternary gradients save memory?

Very little, because the large saving is already there: the gradient of the whole model never exists. Each matrix's gradient votes and is dropped before the next one is computed.

| gradient storage (computed from tensor sizes) | BitNet 2B, 8 × 192 tokens | Bonsai 9B, 4,096 tokens |
|---|---|---|
| whole-model gradient, fp32, as QAT keeps it | 7.8 GB | 25.7 GB |
| **what the counter keeps: one matrix's gradient, fp32 (largest matrix)** | **0.07 GB** | **0.19 GB** |
| its output gradient, fp32 | 0.04 GB | 0.19 GB |
| its output gradient, ternary in 2 bits | 0.002 GB | 0.01 GB |
| extra saving from ternary gradients | 0.04 GB | 0.18 GB, under 1% of the 23.8 GB peak |

Only the output gradient becomes ternary. The weight gradient is a sum over tokens, so it is not. The option in `research/` also stores the rounded values as floats, so today it saves nothing. Its purpose is arithmetic: it turns the weight gradient into additions, which would suit integer hardware.

| RTE, TriLM 560M (two-seed ablation, two runs) | accuracy |
|---|---|
| ternary gradients | 59.9–60.3 |
| normal gradients | 64.8–66.1 |

**What it does not show:**

- The rule is not a new optimizer. It is close to Bop with an integer state and a reset, and Bop matched it in the controls.
- The 9B result is a single run with no competing method at that size.
- No method improved GSM8K.
- Less forgetting than stochastic rounding is clear on TriLM only (WikiText-2 perplexity +12% vs +59%). On BitNet it did not hold up in a second run.

**Counter start on BitNet.** The BitNet runs in `research/` started the counters from the rounding residual of the released bf16 weights (`--kappa 0.5`, that script's default). `train.py` starts at zero. Pass `--kappa 0.5` to match those runs. TriLM and Bonsai checkpoints hold no such residual, so their counters always start at zero.

## Layout

```
train.py                    fine-tune a Hugging Face ternary model, state in RAM
train_bonsai.py             fine-tune Ternary Bonsai 2 (2B, 9B) from its 2-bit GGUF, state in RAM
ternary_counter/
  ram_counter.py            the method: 2-bit storage, the counter rule, streamed layers, sliced output head
  bonsai.py                 PyTorch port of Ternary Bonsai 2 and exact GGUF export
tests/                      checks against the paper's code
examples/                   Kaggle notebook: tests, RTE run, VRAM and speed under a 4 GiB cap
assets/                     the figures above (drawn by research/figures/readme_figures.py)
research/                   everything behind the paper: notebooks, baselines, ablations, figures
```

## Licences and data

Code: MIT. `ternary_counter/bonsai.py` re-implements the Bonsai 2 graph from PrismML's llama.cpp fork (MIT). No weights or datasets are included, so check each one's licence. ToolACE is Apache-2.0; UltraData-SFT-Agent is research only; the provenance of the Tunisian dialect corpus is unclear.

## Citation

```bibtex
@misc{benhamed2026ternarycounter,
  title  = {Fine-Tuning Ternary LLMs Without Master Weights: Sparse Threshold Updates with 1-Byte State},
  author = {Ben Hamed, Bacem},
  year   = {2026},
  url    = {https://github.com/pdstn12/ternary-counter}
}
```
