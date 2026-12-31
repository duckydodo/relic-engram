#!/usr/bin/env python3
"""Clock-guarded 2x T4 DDP trainer for relic-engram (with single-process CPU/GPU fallback)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

# Allow running directly as `python scripts/train_ddp.py` or via `torchrun`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import TokenStreamIterator, get_val_batch, load_or_build_val_cache
from src.model import RelicConfig, RelicLM
from src.tokenizer_compress import TokenizerCompressor


def _silence_library_logs() -> None:
    try:
        import transformers

        transformers.logging.set_verbosity_error()
    except Exception:
        pass
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _cleanup_memory() -> None:
    sys.last_traceback = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def setup_distributed() -> Tuple[int, int, int, torch.device, bool]:
    """Initialize NCCL DDP if launched under torchrun; otherwise single-process."""
    env_rank = os.environ.get("RANK")
    env_world = os.environ.get("WORLD_SIZE")
    env_local = os.environ.get("LOCAL_RANK")

    if env_rank is not None and env_world is not None and int(env_world) > 1:
        rank = int(env_rank)
        world_size = int(env_world)
        local_rank = int(env_local) if env_local is not None else rank
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group(backend=backend, device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device, True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device, False


def broadcast_deadline(deadline_epoch: Optional[float], device: torch.device, is_ddp: bool) -> float:
    """Broadcast rank 0's deadline_epoch so all ranks share an identical clock."""
    val = float(deadline_epoch) if deadline_epoch is not None else float("inf")
    if is_ddp:
        t = torch.tensor([val], dtype=torch.float64, device=device)
        dist.broadcast(t, src=0)
        return float(t.item())
    return val


def should_stop_for_deadline(deadline_epoch: float, device: torch.device, is_ddp: bool) -> bool:
    """Synchronized deadline check across all ranks so they exit cleanly together."""
    if not math.isfinite(deadline_epoch):
        return False
    stop_local = 1 if time.time() >= deadline_epoch else 0
    if is_ddp:
        t = torch.tensor([stop_local], dtype=torch.int32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item() > 0)
    return bool(stop_local > 0)


def compute_lr(
    step: int,
    peak_lr: float,
    warmup_steps: int,
    schedule: str = "wsd",
    min_lr_ratio: float = 0.1,
    total_steps: Optional[int] = None,
    decay_steps: int = 0,
) -> float:
    """Compute learning rate for WSD (warmup-stable-decay) or cosine schedule."""
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)

    if schedule == "wsd":
        if decay_steps > 0 and total_steps is not None and total_steps > warmup_steps:
            decay_start = max(warmup_steps, total_steps - decay_steps)
            if step >= decay_start:
                progress = min(1.0, float(step - decay_start) / float(max(1, decay_steps)))
                return peak_lr * (1.0 - progress * (1.0 - min_lr_ratio))
        return peak_lr

    # Cosine fallback if requested explicitly.
    if total_steps is not None and total_steps > warmup_steps:
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    return peak_lr


def save_checkpoint_atomic(
    path: Path,
    model: RelicLM,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    global_step: int,
    tokens_seen: int,
    samples_seen: int,
    best_val_loss: float,
    history: List[Dict[str, Any]],
) -> None:
    """Write checkpoint to a temporary file, fsync, and atomically rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "samples_seen": int(samples_seen),
        "best_val_loss": float(best_val_loss),
        "history": history,
        "config": model.config.to_dict(),
    }
    torch.save(payload, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def find_resume_checkpoint(resume_from: Optional[str], output_dir: Path) -> Optional[Path]:
    """Resolve ``--resume_from``; ``auto`` scans output_dir and /kaggle/input."""
    if not resume_from:
        return None
    if resume_from != "auto":
        candidate = Path(resume_from)
        return candidate if candidate.exists() else None

    search_roots = [output_dir, Path("/kaggle/input")]
    candidates: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / "latest.pt"
        if direct.exists():
            candidates.append(direct)
        for p in root.rglob("latest.pt"):
            candidates.append(p)
    if not candidates:
        return None
    # Prefer the most recently modified latest.pt
    candidates = list(dict.fromkeys(candidates))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_checkpoint(
    path: Path,
    model: RelicLM,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
) -> Dict[str, Any]:
    """Restore model, optimizer, scaler, and training counters from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return {
        "global_step": int(ckpt.get("global_step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "samples_seen": int(ckpt.get("samples_seen", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
        "history": list(ckpt.get("history", [])),
    }


@torch.no_grad()
def evaluate(
    model: RelicLM,
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
    num_loops: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Evaluate validation loss, perplexity, and mean Engram gate alpha."""
    was_training = model.training
    model.eval()
    losses: List[float] = []
    alphas: List[float] = []
    stride = batch_size * seq_len

    for i in range(eval_batches):
        x, y = get_val_batch(
            val_tokens=val_tokens,
            batch_size=batch_size,
            seq_len=seq_len,
            offset=i * stride,
            device=device,
        )
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits, mean_alpha = model(x, num_loops=num_loops)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
        alphas.append(float(mean_alpha.item()))

    if was_training:
        model.train()
    val_loss = sum(losses) / max(1, len(losses))
    val_ppl = math.exp(min(val_loss, 20.0))
    val_alpha = sum(alphas) / max(1, len(alphas))
    return val_loss, val_ppl, val_alpha


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clock-guarded 2x T4 DDP trainer for relic-engram")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--val_cache", type=str, default=None)
    parser.add_argument("--val_tokens", type=int, default=1_000_000)
    parser.add_argument("--skip_val_docs", type=int, default=2000)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--resume_from", type=str, default="auto")
    parser.add_argument("--deadline_epoch", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=100_000)
    parser.add_argument("--save_every_min", type=float, default=30.0)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--eval_batches", type=int, default=8)
    parser.add_argument("--log_every", type=int, default=25)

    # Optimization / WSD schedule
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--decay_steps", type=int, default=0)
    parser.add_argument("--lr_schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--moe_bias_lr", type=float, default=5e-3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--grad_accum", type=int, default=4)

    # Model architecture
    parser.add_argument("--vocab_size", type=int, default=100277)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_kv_heads", type=int, default=2)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--num_experts", type=int, default=6)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--num_loops", type=int, default=2)
    parser.add_argument("--swa_window_size", type=int, default=256)
    parser.add_argument("--engram_table_size", type=int, default=16381)
    parser.add_argument("--engram_num_heads", type=int, default=4)
    parser.add_argument("--engram_d_head", type=int, default=32)
    parser.add_argument(
        "--offload_mode", type=str, default="gpu", choices=("gpu", "cpu_sync", "cpu_async")
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _format_remaining(deadline_epoch: float) -> str:
    if not math.isfinite(deadline_epoch):
        return "inf"
    rem = max(0.0, deadline_epoch - time.time())
    h = int(rem // 3600)
    m = int((rem % 3600) // 60)
    s = int(rem % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def train(args: argparse.Namespace) -> Dict[str, Any]:
    _silence_library_logs()
    rank, local_rank, world_size, device, is_ddp = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    deadline_epoch = broadcast_deadline(args.deadline_epoch, device, is_ddp)
    use_amp = device.type == "cuda"

    # Build tokenizer compressor.
    compressor = TokenizerCompressor.auto(
        encoding_name="cl100k_base",
        synthetic=args.synthetic,
        vocab_size=args.vocab_size,
    )
    if is_main:
        print(f"[init] {compressor}", flush=True)

    # Build or load fixed validation cache.
    val_cache_path = (
        Path(args.val_cache)
        if args.val_cache is not None
        else output_dir / "val_tokens.npy"
    )
    val_tokens = load_or_build_val_cache(
        cache_path=val_cache_path,
        val_tokens=args.val_tokens,
        synthetic=args.synthetic,
        vocab_size=compressor.raw_vocab_size,
        rank=rank,
        seed=args.seed + 1337,
    )
    if is_ddp:
        dist.barrier()

    # Build model.
    config = RelicConfig(
        vocab_size=compressor.raw_vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_loops=args.num_loops,
        swa_window_size=args.swa_window_size,
        engram_num_heads=args.engram_num_heads,
        engram_d_head=args.engram_d_head,
        engram_base_table_size=args.engram_table_size,
        offload_mode=args.offload_mode,
        max_seq_len=max(args.seq_len, 1024),
        seed=args.seed,
    )
    raw_model = RelicLM(config, compressor=compressor).to(device)
    param_stats = raw_model.count_params()
    if is_main:
        print(
            f"[model] total={param_stats['total']/1e6:.2f}M "
            f"gpu={param_stats['module_gpu']/1e6:.2f}M "
            f"active_non_embed={param_stats['active_non_embed']/1e6:.2f}M "
            f"engram_tables={param_stats['engram_tables']/1e6:.2f}M "
            f"offload={args.offload_mode} world_size={world_size} device={device}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda", enabled=True) if use_amp else None
    )

    # Resume if checkpoint found.
    global_step = 0
    tokens_seen = 0
    samples_seen = 0
    best_val_loss = float("inf")
    prev_val_loss: Optional[float] = None
    history: List[Dict[str, Any]] = []

    resume_path = find_resume_checkpoint(args.resume_from, output_dir)
    if resume_path is not None:
        state = load_checkpoint(resume_path, raw_model, optimizer, scaler, device)
        global_step = state["global_step"]
        tokens_seen = state["tokens_seen"]
        samples_seen = state["samples_seen"]
        best_val_loss = state["best_val_loss"]
        history = state["history"]
        if history:
            prev_val_loss = float(history[-1].get("val_loss", best_val_loss))
        if is_main:
            print(
                f"[resume] Loaded {resume_path} at step={global_step} "
                f"tokens={tokens_seen} samples={samples_seen} best_val={best_val_loss:.4f}",
                flush=True,
            )

    model: torch.nn.Module = (
        DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        if is_ddp
        else raw_model
    )

    # Check deadline immediately before entering the training loop.
    exited_on_deadline = False
    if should_stop_for_deadline(deadline_epoch, device, is_ddp):
        exited_on_deadline = True
        if is_main:
            print("[deadline] Deadline already reached before step 0; saving latest.pt.", flush=True)
            save_checkpoint_atomic(
                output_dir / "latest.pt",
                raw_model,
                optimizer,
                scaler,
                global_step,
                tokens_seen,
                samples_seen,
                best_val_loss,
                history,
            )
        if is_ddp:
            dist.destroy_process_group()
        return {
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "exited_on_deadline": True,
        }

    # Build deterministic streaming iterator.
    stream = TokenStreamIterator(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        rank=rank,
        world_size=world_size,
        synthetic=args.synthetic,
        vocab_size=compressor.raw_vocab_size,
        skip_val_docs=0 if args.synthetic else args.skip_val_docs,
        start_samples_seen=samples_seen,
        start_tokens_seen=tokens_seen,
        seed=args.seed,
    )
    batch_iter = stream.batches()

    save_interval_sec = max(1.0, args.save_every_min * 60.0)
    last_save_time = time.time()
    t_window_start = time.time()
    window_tokens = 0
    last_loss = 0.0
    last_alpha = 0.0

    model.train()
    while global_step < args.max_steps:
        if should_stop_for_deadline(deadline_epoch, device, is_ddp):
            exited_on_deadline = True
            if is_main:
                print(
                    f"[deadline] Reached deadline at step={global_step} "
                    f"(remaining={_format_remaining(deadline_epoch)}). Saving latest.pt...",
                    flush=True,
                )
            break

        lr = compute_lr(
            step=global_step,
            peak_lr=args.lr,
            warmup_steps=args.warmup_steps,
            schedule=args.lr_schedule,
            total_steps=args.max_steps,
            decay_steps=args.decay_steps,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_alpha = 0.0

        for accum_idx in range(args.grad_accum):
            x, y = next(batch_iter)
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))

            is_last_accum = accum_idx == args.grad_accum - 1
            sync_ctx = (
                model.no_sync()
                if (is_ddp and not is_last_accum)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits, mean_alpha = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                    scaled_loss = loss / float(args.grad_accum)

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            step_loss += float(loss.item()) / float(args.grad_accum)
            step_alpha += float(mean_alpha.item()) / float(args.grad_accum)
            window_tokens += args.batch_size * args.seq_len * world_size

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()

        # Aux-loss-free MoE load-balancing bias update.
        raw_model.update_moe_biases(lr=args.moe_bias_lr)

        global_step += 1
        tokens_seen = stream.tokens_seen
        samples_seen = stream.samples_seen
        last_loss = step_loss
        last_alpha = step_alpha

        if is_main and (global_step == 1 or global_step % args.log_every == 0):
            elapsed = max(1e-6, time.time() - t_window_start)
            tok_s = window_tokens / elapsed
            min_sh, max_sh = raw_model.get_moe_load_stats()
            print(
                f"[step {global_step:6d}] loss={step_loss:.4f} lr={lr:.2e} "
                f"alpha={step_alpha:.3f} moe=[{min_sh:.2f},{max_sh:.2f}] "
                f"tok/s={tok_s:,.0f} rem={_format_remaining(deadline_epoch)}",
                flush=True,
            )
            t_window_start = time.time()
            window_tokens = 0

        # Periodic validation & metrics.jsonl logging.
        if global_step % args.eval_every == 0 or global_step == args.max_steps:
            if is_main:
                val_loss, val_ppl, val_alpha = evaluate(
                    model=raw_model,
                    val_tokens=val_tokens,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    eval_batches=args.eval_batches,
                    device=device,
                    use_amp=use_amp,
                )
                delta = 0.0 if prev_val_loss is None else (val_loss - prev_val_loss)
                status = "INIT" if prev_val_loss is None else ("IMPROVED" if delta < 0 else "WORSE")
                prev_val_loss = val_loss
                min_sh, max_sh = raw_model.get_moe_load_stats()
                elapsed = max(1e-6, time.time() - t_window_start)
                tok_s = window_tokens / elapsed if window_tokens > 0 else 0.0

                record = {
                    "step": global_step,
                    "tokens_seen": tokens_seen,
                    "samples_seen": samples_seen,
                    "train_loss": step_loss,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "delta_val": delta,
                    "status": status,
                    "alpha": val_alpha,
                    "moe_min_share": min_sh,
                    "moe_max_share": max_sh,
                    "lr": lr,
                    "tok_s": tok_s,
                    "remaining_sec": (
                        max(0.0, deadline_epoch - time.time())
                        if math.isfinite(deadline_epoch)
                        else None
                    ),
                }
                history.append(record)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")

                print(
                    f"[EVAL step {global_step:6d}] val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} "
                    f"Δval={delta:+.4f} ({status}) alpha={val_alpha:.3f} "
                    f"moe=[{min_sh:.2f},{max_sh:.2f}] tok/s={tok_s:,.0f} "
                    f"rem={_format_remaining(deadline_epoch)}",
                    flush=True,
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint_atomic(
                        output_dir / "best.pt",
                        raw_model,
                        optimizer,
                        scaler,
                        global_step,
                        tokens_seen,
                        samples_seen,
                        best_val_loss,
                        history,
                    )
                t_window_start = time.time()
                window_tokens = 0
            if is_ddp:
                dist.barrier()

        # Periodic wall-clock checkpointing.
        if is_main and (time.time() - last_save_time) >= save_interval_sec:
            save_checkpoint_atomic(
                output_dir / "latest.pt",
                raw_model,
                optimizer,
                scaler,
                global_step,
                tokens_seen,
                samples_seen,
                best_val_loss,
                history,
            )
            last_save_time = time.time()
            print(f"[ckpt] Saved atomic latest.pt at step={global_step}", flush=True)

    # Final atomic save on clean completion or deadline exit.
    if is_main:
        save_checkpoint_atomic(
            output_dir / "latest.pt",
            raw_model,
            optimizer,
            scaler,
            global_step,
            tokens_seen,
            samples_seen,
            best_val_loss,
            history,
        )
        print(
            f"[done] step={global_step} tokens={tokens_seen} "
            f"best_val={best_val_loss:.4f} exited_on_deadline={exited_on_deadline}",
            flush=True,
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    del model, raw_model, optimizer, scaler
    _cleanup_memory()

    return {
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "samples_seen": samples_seen,
        "last_loss": last_loss,
        "last_alpha": last_alpha,
        "best_val_loss": best_val_loss,
        "exited_on_deadline": exited_on_deadline,
    }


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    train(args)
    if "WORLD_SIZE" in os.environ:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
