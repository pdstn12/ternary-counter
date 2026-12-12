# Research code

The experiments behind the paper, kept as they were run. To train a model, use [`train.py`](../train.py) instead. These scripts keep the training state on the GPU and contain every baseline.

```
src/bitnet_cpu_finetune.py    counter, Bop, stochastic rounding, top-k, QAT, LoRA, Low-Rank Ternary Adaptation
src/ternary_pretrain.py       small ternary models from scratch (Appendix D)
src/make_tiny_bonsai.py       tiny random model to check the Bonsai port against llama.cpp
src/bfcl_lite.py              BFCL evaluation against llama-server
src/BONSAI_PQ2_NOTES.md       notes on the PQ2_0 format
notebooks/main/               tuning, 3-seed runs, matched controls, mechanism checks
notebooks/ablations_and_baselines/   QAT, Low-Rank Ternary Adaptation, code, AG News, GSM8K
notebooks/from_scratch/       51M and 124M runs
notebooks/bonsai_9b/          9B fine-tuning and BFCL
notebooks/history/            early exploratory phases
figures/                      scripts that draw the paper's figures
```

Each notebook installs its dependencies, embeds the script it runs, and states its runtime and decision rules at the top.

Note: `bitnet_cpu_finetune.py` defaults to `--kappa 0.5`, which starts BitNet's counters from the rounding residual of the bf16 checkpoint. The BitNet counter runs used this default.
