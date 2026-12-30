# relic-engram

> *"Wake up, samurai. We have a PCIe bus to saturate."*

A stacked frontier mini-LLM (~125M total / ~35M active non-embedding params) trained with clock-guarded **2× Tesla T4 `torchrun` DDP**, followed by **Mikoshi PCIe offload** and **test-time loop depth** hardware benchmarks.

## Architecture

1. **Prelude (Layers 0–1):** Grouped Query Attention (`8` query heads, `2` KV heads, FP32 QK-Norm, RoPE, SDPA) + DeepSeek-style MoE (`1` shared SwiGLU + `top-2` of `6` routed SwiGLU experts with aux-loss-free bias load balancing). Also serves as the compute window to overlap async PCIe H2D Engram prefetching.
2. **The Relic (Engram Module at Layer 2):** Deterministic NFKC/accent/case/whitespace canonicalization (`TokenizerCompressor`), left-padded 2-gram & 3-gram multiplicative-XOR hashing across prime-sized multi-head tables, FP32 context-aware gating $\alpha_t$, and causal depthwise `Conv1d(k=4)` + `SiLU` residual injection.
3. **Looped Recurrent Core (2 shared layers, $R=2$ default):** Hybrid Sliding-Window Attention (`window_size=256`) + MoE layers looped during training and sweepable at inference (`R = 1, 2, 4`).
4. **Coda (Layers 6–7):** Global GQA + MoE + RMSNorm + weight-tied LM head.

## Quickstart (Local CPU)

```bash
/home/chitta/.conda/envs/edge-bench/bin/pytest -q

# 10-step synthetic smoke run
/home/chitta/.conda/envs/edge-bench/bin/python scripts/train_ddp.py \
  --synthetic --vocab_size 2048 --d_model 128 --n_heads 4 --n_kv_heads 2 \
  --d_ff 256 --seq_len 64 --batch_size 2 --grad_accum 1 \
  --max_steps 10 --eval_every 5 --eval_batches 2 --val_tokens 4096 \
  --output_dir /tmp/relic_smoke --resume_from ""
```

## Kaggle 2× T4

Open `notebooks/kaggle_2xt4.ipynb`:
- `TRAIN_BUDGET_HOURS = 0.25` for the 15-minute smoke commit.
- Flip to `11.25` for the full overnight run (45-minute safety buffer before Kaggle's 12h cutoff).
- Cell 3 launches `torchrun --nproc_per_node=2 scripts/train_ddp.py`, frees GPU memory, runs `scripts/bench_hardware.py` (Mikoshi `100M → 2B` FP16 + loop sweep `R = 1, 2, 4`), and plots `outputs/loss_curve.png`.
