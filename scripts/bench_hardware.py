#!/usr/bin/env python3
"""Hardware benchmarks for relic-engram:
  1. Mikoshi PCIe Offload Benchmark (100M -> 500M -> 1B -> 2B FP16 Engram params).
  2. Test-Time Compute Loop Sweep (R = 1, 2, 4 core loops on trained checkpoint).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import get_val_batch, load_or_build_val_cache
from src.model import RelicConfig, RelicLM
from src.tokenizer_compress import TokenizerCompressor


def _cleanup() -> None:
    sys.last_traceback = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _base_table_size_for_target_params(
    target_params: int,
    n_gram_orders: tuple[int, ...] = (2, 3),
    num_heads: int = 4,
    d_head: int = 32,
) -> int:
    total_heads = len(n_gram_orders) * num_heads
    per_head_rows = max(16, int(target_params // (total_heads * d_head)))
    return per_head_rows


def _bench_single_config(
    target_params: int,
    offload_mode: str,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    warmup_iters: int,
    bench_iters: int,
    d_model: int,
    d_ff: int,
    vocab_size: int,
    num_heads: int,
    d_head: int,
    gpu_baseline_tok_s: Optional[float] = None,
) -> Dict[str, Any]:
    base_rows = _base_table_size_for_target_params(
        target_params=target_params,
        num_heads=num_heads,
        d_head=d_head,
    )
    cfg = RelicConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        d_ff=d_ff,
        engram_num_heads=num_heads,
        engram_d_head=d_head,
        engram_base_table_size=base_rows,
        offload_mode=offload_mode,
        max_seq_len=max(seq_len, 1024),
    )
    result: Dict[str, Any] = {
        "target_engram_params": target_params,
        "offload_mode": offload_mode,
        "base_table_size": base_rows,
    }
    _cleanup()
    model = None
    try:
        comp = TokenizerCompressor.from_synthetic(vocab_size=vocab_size)
        model = RelicLM(cfg, compressor=comp).to(device)
        if offload_mode == "gpu":
            # Cast Engram tables to FP16 for apples-to-apples comparison with Mikoshi FP16 tables.
            assert model.engram.tables is not None
            for emb in model.engram.tables:
                emb.to(dtype=torch.float16)
        model.eval()
        actual_engram_params = model.engram.table_num_params()
        result["actual_engram_params"] = actual_engram_params

        x_cpu = torch.randint(0, vocab_size, (batch_size, seq_len), device="cpu")
        cpu_compressed_ids = comp.compress_tensor(x_cpu) if offload_mode != "gpu" else None
        x = x_cpu.to(device)
        use_amp = device.type == "cuda"

        with torch.no_grad():
            for _ in range(warmup_iters):
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    model(x, cpu_compressed_ids=cpu_compressed_ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            for _ in range(bench_iters):
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    model(x, cpu_compressed_ids=cpu_compressed_ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

        total_tokens = batch_size * seq_len * bench_iters
        tok_s = total_tokens / max(elapsed, 1e-9)
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        overhead_pct: Optional[float] = None
        if gpu_baseline_tok_s is not None and gpu_baseline_tok_s > 0:
            overhead_pct = ((gpu_baseline_tok_s - tok_s) / gpu_baseline_tok_s) * 100.0

        result.update(
            {
                "status": "ok",
                "tok_s": tok_s,
                "ms_per_iter": (elapsed / max(1, bench_iters)) * 1000.0,
                "peak_vram_MB": peak_vram_mb,
                "overhead_vs_gpu_pct": overhead_pct,
            }
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" in msg.lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
            result.update({"status": "OOM", "error": msg[:200]})
        else:
            result.update({"status": "error", "error": msg[:200]})
    finally:
        if model is not None:
            model.engram.close()
        del model
        _cleanup()
    return result


def run_mikoshi_benchmark(args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    sizes = [int(float(s)) for s in args.sizes.split(",") if s.strip()]
    results: List[Dict[str, Any]] = []

    print("\n=== Mikoshi PCIe Offload Benchmark ===", flush=True)
    print(
        f"{'Engram Params':>14} | {'Mode':>10} | {'tok/s':>10} | {'Overhead':>10} | {'Peak VRAM':>11} | Status",
        flush=True,
    )
    print("-" * 78, flush=True)

    for target_params in sizes:
        gpu_tok_s: Optional[float] = None
        for mode in ("gpu", "cpu_sync", "cpu_async"):
            res = _bench_single_config(
                target_params=target_params,
                offload_mode=mode,
                device=device,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                warmup_iters=args.warmup_iters,
                bench_iters=args.bench_iters,
                d_model=args.d_model,
                d_ff=args.d_ff,
                vocab_size=args.vocab_size,
                num_heads=args.engram_num_heads,
                d_head=args.engram_d_head,
                gpu_baseline_tok_s=gpu_tok_s if mode != "gpu" else None,
            )
            if mode == "gpu" and res.get("status") == "ok":
                gpu_tok_s = float(res["tok_s"])
            results.append(res)

            label = f"{target_params/1e6:.0f}M" if target_params < 1e9 else f"{target_params/1e9:.1f}B"
            if res["status"] == "ok":
                ov = (
                    f"{res['overhead_vs_gpu_pct']:+.1f}%"
                    if res["overhead_vs_gpu_pct"] is not None
                    else "baseline"
                )
                print(
                    f"{label:>14} | {mode:>10} | {res['tok_s']:>10,.0f} | {ov:>10} | "
                    f"{res['peak_vram_MB']:>9.1f}MB | ok",
                    flush=True,
                )
            else:
                print(
                    f"{label:>14} | {mode:>10} | {'-':>10} | {'-':>10} | {'-':>11} | {res['status']}",
                    flush=True,
                )
    return results


def _resolve_checkpoint(ckpt_arg: Optional[str], output_dir: Path) -> Optional[Path]:
    if ckpt_arg:
        p = Path(ckpt_arg)
        return p if p.exists() else None
    for name in ("best.pt", "latest.pt"):
        p = output_dir / name
        if p.exists():
            return p
    return None


@torch.no_grad()
def run_loop_sweep(args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    output_dir = Path(args.output_dir)
    ckpt_path = _resolve_checkpoint(args.checkpoint, output_dir)
    if ckpt_path is None:
        print("\n[loop-sweep] No checkpoint found; skipping sweep.", flush=True)
        return []

    print(f"\n=== Test-Time Compute Loop Sweep ({ckpt_path}) ===", flush=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = RelicConfig.from_dict(ckpt["config"])
    comp = TokenizerCompressor.auto(
        encoding_name="cl100k_base",
        synthetic=args.synthetic,
        vocab_size=cfg.vocab_size,
    )
    model = RelicLM(cfg, compressor=comp).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    val_cache_path = output_dir / "val_tokens.npy"
    val_tokens = load_or_build_val_cache(
        cache_path=val_cache_path,
        val_tokens=max(args.batch_size * args.seq_len * args.eval_batches + 1, 16384),
        synthetic=args.synthetic,
        vocab_size=cfg.vocab_size,
    )

    use_amp = device.type == "cuda"
    loops_list = [int(r) for r in args.loops.split(",") if r.strip()]
    results: List[Dict[str, Any]] = []

    print(f"{'R (loops)':>10} | {'val_loss':>10} | {'val_ppl':>10} | {'ms/batch':>10} | {'alpha':>8}", flush=True)
    print("-" * 60, flush=True)

    stride = args.batch_size * args.seq_len
    for r in loops_list:
        losses: List[float] = []
        alphas: List[float] = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(args.eval_batches):
            x, y = get_val_batch(val_tokens, args.batch_size, args.seq_len, i * stride, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits, mean_alpha = model(x, num_loops=r)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            losses.append(float(loss.item()))
            alphas.append(float(mean_alpha.item()))
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        val_loss = sum(losses) / max(1, len(losses))
        val_ppl = math.exp(min(val_loss, 20.0))
        val_alpha = sum(alphas) / max(1, len(alphas))
        ms_per_batch = (elapsed / max(1, args.eval_batches)) * 1000.0
        row = {
            "num_loops": r,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "ms_per_batch": ms_per_batch,
            "alpha": val_alpha,
        }
        results.append(row)
        print(
            f"{r:>10d} | {val_loss:>10.4f} | {val_ppl:>10.2f} | {ms_per_batch:>10.2f} | {val_alpha:>8.3f}",
            flush=True,
        )

    del model
    _cleanup()
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mikoshi PCIe benchmark & test-time loop sweep")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--sizes", type=str, default="100e6,500e6,1e9,2e9")
    parser.add_argument("--loops", type=str, default="1,2,4")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--warmup_iters", type=int, default=2)
    parser.add_argument("--bench_iters", type=int, default=5)
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--vocab_size", type=int, default=100277)
    parser.add_argument("--engram_num_heads", type=int, default=4)
    parser.add_argument("--engram_d_head", type=int, default=32)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--skip_mikoshi", action="store_true")
    parser.add_argument("--skip_sweep", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "device": str(device),
        "mikoshi": [],
        "loop_sweep": [],
    }
    if not args.skip_mikoshi:
        report["mikoshi"] = run_mikoshi_benchmark(args, device)
    if not args.skip_sweep:
        report["loop_sweep"] = run_loop_sweep(args, device)

    out_path = output_dir / "bench_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
