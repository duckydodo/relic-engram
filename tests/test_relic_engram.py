"""Unit tests for relic-engram on CPU."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_ddp import (
    compute_lr,
    load_checkpoint,
    save_checkpoint_atomic,
    train,
)
from src.engram import EngramModule, is_prime
from src.layers import GQA, DeepSeekMoE
from src.model import RelicConfig, RelicLM
from src.tokenizer_compress import TokenizerCompressor, canonicalize_text


def test_tokenizer_compressor_canonicalization_and_surjectivity() -> None:
    assert canonicalize_text("  Café  ") == "cafe"
    assert canonicalize_text("HELLO\t\nworld") == "hello world"

    comp = TokenizerCompressor.from_tokens(
        ["Hello", "hello", "  HELLO ", "café", "Cafe", "world"]
    )
    assert comp.raw_to_canonical.dtype == np.int32
    assert comp.raw_vocab_size == 6
    assert comp.canonical_vocab_size == 3
    assert comp.compress_id(0) == comp.compress_id(1) == comp.compress_id(2)
    assert comp.compress_id(3) == comp.compress_id(4)
    assert comp.compression_ratio == pytest.approx(0.5)

    # Synthetic mode works offline and preserves determinism.
    syn = TokenizerCompressor.from_synthetic(vocab_size=256, duplicate_fraction=0.25)
    assert syn.raw_to_canonical.dtype == np.int32
    assert syn.canonical_vocab_size < syn.raw_vocab_size
    ids = torch.tensor([[0, 1, 2, 200, 255]])
    c_ids = syn.compress_tensor(ids)
    assert c_ids.shape == ids.shape
    assert c_ids.min().item() >= 0
    assert c_ids.max().item() < syn.canonical_vocab_size


def test_engram_hashing_prime_tables_alpha_and_causality() -> None:
    torch.manual_seed(0)
    engram = EngramModule(
        d_model=64,
        n_gram_orders=(2, 3),
        num_heads=4,
        d_head=8,
        base_table_size=100,
        kernel_size=4,
        offload_mode="gpu",
        seed=7,
    )
    assert engram.total_heads == 8
    assert engram.d_mem == 64
    assert all(is_prime(s) for s in engram.table_sizes)
    assert len(set(engram.table_sizes)) == engram.total_heads

    c_ids = torch.randint(0, 50, (2, 12))
    h_ids_a = engram.compute_hash_ids(c_ids)
    h_ids_b = engram.compute_hash_ids(c_ids)
    for ha, hb, size in zip(h_ids_a, h_ids_b, engram.table_sizes):
        assert torch.equal(ha, hb)
        assert ha.min().item() >= 0
        assert ha.max().item() < size

    h = torch.randn(2, 12, 64)
    out, mean_alpha = engram(h, compressed_ids=c_ids)
    assert out.shape == h.shape
    assert 0.0 < mean_alpha.item() < 1.0

    # Strict causality: mutating future tokens must not change earlier outputs.
    c_ids_mod = c_ids.clone()
    c_ids_mod[:, 6:] = (c_ids_mod[:, 6:] + 13) % 50
    h_mod = h.clone()
    h_mod[:, 6:, :] += 5.0
    out_mod, _ = engram(h_mod, compressed_ids=c_ids_mod)
    assert torch.allclose(out[:, :6, :], out_mod[:, :6, :], atol=1e-5)


def test_engram_cpu_sync_and_async_parity_with_gpu_mode() -> None:
    kwargs = dict(
        d_model=32,
        n_gram_orders=(2, 3),
        num_heads=2,
        d_head=8,
        base_table_size=61,
        kernel_size=4,
        seed=123,
    )
    engram_gpu = EngramModule(offload_mode="gpu", **kwargs)
    engram_sync = EngramModule(offload_mode="cpu_sync", table_dtype=torch.float32, **kwargs)
    engram_async = EngramModule(offload_mode="cpu_async", table_dtype=torch.float32, **kwargs)

    # Copy identical weights across all three modes.
    assert engram_gpu.tables is not None
    gpu_tables = [emb.weight.data for emb in engram_gpu.tables]
    engram_sync.load_tables_from_gpu_state(gpu_tables)
    engram_async.load_tables_from_gpu_state(gpu_tables)
    for target in (engram_sync, engram_async):
        target.w_k.load_state_dict(engram_gpu.w_k.state_dict())
        target.w_v.load_state_dict(engram_gpu.w_v.state_dict())
        target.norm_h.load_state_dict(engram_gpu.norm_h.state_dict())
        target.norm_k.load_state_dict(engram_gpu.norm_k.state_dict())
        target.conv.load_state_dict(engram_gpu.conv.state_dict())

    h = torch.randn(2, 10, 32)
    c_ids = torch.randint(0, 40, (2, 10))
    out_gpu, alpha_gpu = engram_gpu(h, compressed_ids=c_ids)
    out_sync, alpha_sync = engram_sync(h, compressed_ids=c_ids)
    handle = engram_async.prefetch(c_ids, device=h.device)
    assert handle is not None
    assert handle.future is not None
    out_async, alpha_async = engram_async(h, prefetched=handle)
    staging_first = engram_async._pinned_staging
    assert staging_first is not None

    # Repeat with same (B, T) and verify reusable staging buffer (no reallocation).
    handle2 = engram_async.prefetch(c_ids, device=h.device)
    assert handle2 is not None
    out_async2, _ = engram_async(h, prefetched=handle2)
    assert engram_async._pinned_staging is staging_first
    assert torch.allclose(out_async, out_async2, atol=1e-5)
    engram_async.close()

    assert torch.allclose(out_gpu, out_sync, atol=1e-5)
    assert torch.allclose(out_gpu, out_async, atol=1e-5)
    assert torch.allclose(alpha_gpu, alpha_sync, atol=1e-5)
    assert torch.allclose(alpha_gpu, alpha_async, atol=1e-5)


def test_gqa_sliding_window_causality() -> None:
    torch.manual_seed(0)
    attn = GQA(d_model=64, n_heads=8, n_kv_heads=2, window_size=4)
    attn.eval()
    x = torch.randn(1, 10, 64)
    out1 = attn(x)

    # Perturb token 0: position 8 is outside window_size=4 so output[8] must match.
    x_mod = x.clone()
    x_mod[:, 0, :] += 10.0
    out2 = attn(x_mod)
    assert torch.allclose(out1[:, 8:, :], out2[:, 8:, :], atol=1e-5)


def test_deepseek_moe_aux_loss_free_bias_updates() -> None:
    torch.manual_seed(0)
    moe = DeepSeekMoE(d_model=32, d_ff=64, num_experts=6, top_k=2)
    x = torch.randn(2, 16, 32)

    # Force imbalanced load counts to verify bias pushes underused experts up.
    moe.last_expert_counts.copy_(torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    bias_before = moe.routing_bias.clone()
    moe.update_routing_bias(lr=0.1)
    assert moe.routing_bias[0].item() < bias_before[0].item()
    assert moe.routing_bias[1].item() > bias_before[1].item()

    # Forward works cleanly and tracks load stats without any aux loss.
    out = moe(x)
    assert out.shape == x.shape
    lo, hi = moe.get_load_shares()
    assert 0.0 <= lo <= hi <= 1.0
    assert moe.last_expert_counts.sum().item() == 2 * 16 * moe.top_k


def test_zero_token_moe_experts_still_receive_grad() -> None:
    torch.manual_seed(0)
    comp = TokenizerCompressor.from_synthetic(vocab_size=64)
    cfg = RelicConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        num_experts=6,
        top_k=2,
        num_loops=2,
        swa_window_size=8,
        engram_num_heads=2,
        engram_d_head=8,
        engram_base_table_size=31,
        offload_mode="gpu",
        max_seq_len=32,
    )
    model = RelicLM(cfg, compressor=comp)
    model.train()

    # Force expert 0 to receive 0 tokens in every MoE block via extreme negative bias.
    for moe in model._iter_moe_layers():
        with torch.no_grad():
            moe.routing_bias.zero_()
            moe.routing_bias[0] = -1e4

    x = torch.randint(0, 64, (2, 8))
    logits, _ = model(x)
    for moe in model._iter_moe_layers():
        assert moe.last_expert_counts[0].item() == 0.0

    loss = logits.pow(2).mean()
    loss.backward()

    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, f"Parameters missing gradients: {missing}"
    for moe in model._iter_moe_layers():
        for p in moe.experts[0].parameters():
            assert p.grad is not None
            assert torch.all(p.grad == 0.0)


def test_relic_lm_variable_loops_and_backward() -> None:
    torch.manual_seed(0)
    comp = TokenizerCompressor.from_synthetic(vocab_size=128)
    cfg = RelicConfig(
        vocab_size=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        num_experts=6,
        top_k=2,
        num_loops=2,
        swa_window_size=8,
        engram_num_heads=2,
        engram_d_head=8,
        engram_base_table_size=61,
        offload_mode="gpu",
        max_seq_len=64,
    )
    model = RelicLM(cfg, compressor=comp)
    x = torch.randint(0, 128, (2, 16))

    outs = {}
    for r in (1, 2, 4):
        logits, alpha = model(x, num_loops=r)
        assert logits.shape == (2, 16, 128)
        assert 0.0 < alpha.item() < 1.0
        outs[r] = logits

    # Different loop depths should produce distinct representations.
    assert not torch.allclose(outs[1], outs[2])
    assert not torch.allclose(outs[2], outs[4])

    # Backward pass flows cleanly.
    loss = outs[2].pow(2).mean()
    loss.backward()
    assert model.tok_emb.weight.grad is not None
    assert model.engram.w_k.weight.grad is not None


def test_checkpoint_save_and_resume_continuity(tmp_path: Path) -> None:
    comp = TokenizerCompressor.from_synthetic(vocab_size=64)
    cfg = RelicConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        num_experts=4,
        top_k=2,
        num_loops=2,
        engram_num_heads=2,
        engram_d_head=8,
        engram_base_table_size=31,
        max_seq_len=32,
    )
    model1 = RelicLM(cfg, compressor=comp)
    opt1 = torch.optim.AdamW(model1.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 8))
    logits, _ = model1(x)
    logits.pow(2).mean().backward()
    opt1.step()

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint_atomic(
        path=ckpt_path,
        model=model1,
        optimizer=opt1,
        scaler=None,
        global_step=12,
        tokens_seen=1234,
        samples_seen=7,
        best_val_loss=3.21,
        history=[{"step": 12, "val_loss": 3.21}],
    )
    assert ckpt_path.exists()

    model2 = RelicLM(cfg, compressor=comp)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    state = load_checkpoint(ckpt_path, model2, opt2, None, torch.device("cpu"))
    assert state["global_step"] == 12
    assert state["tokens_seen"] == 1234
    assert state["samples_seen"] == 7
    assert state["best_val_loss"] == pytest.approx(3.21)
    assert len(state["history"]) == 1

    for (k1, v1), (k2, v2) in zip(model1.state_dict().items(), model2.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_deadline_epoch_clean_exit(tmp_path: Path) -> None:
    # Already-expired deadline should exit cleanly at step 0 and save latest.pt.
    args = argparse.Namespace(
        output_dir=str(tmp_path),
        val_cache=None,
        val_tokens=1024,
        skip_val_docs=0,
        synthetic=True,
        resume_from="",
        deadline_epoch=time.time() - 5.0,
        max_steps=50,
        save_every_min=30.0,
        eval_every=10,
        eval_batches=2,
        log_every=5,
        lr=1e-3,
        weight_decay=0.0,
        warmup_steps=5,
        decay_steps=0,
        lr_schedule="wsd",
        grad_clip=1.0,
        moe_bias_lr=1e-3,
        batch_size=2,
        seq_len=16,
        grad_accum=1,
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        num_experts=4,
        top_k=2,
        num_loops=2,
        swa_window_size=8,
        engram_table_size=31,
        engram_num_heads=2,
        engram_d_head=8,
        offload_mode="gpu",
        seed=42,
    )
    summary = train(args)
    assert summary["exited_on_deadline"] is True
    assert summary["global_step"] == 0
    assert (tmp_path / "latest.pt").exists()

    # Verify WSD schedule warmup + steady plateau behavior.
    assert compute_lr(0, peak_lr=1e-3, warmup_steps=10, schedule="wsd") == pytest.approx(1e-4)
    assert compute_lr(9, peak_lr=1e-3, warmup_steps=10, schedule="wsd") == pytest.approx(1e-3)
    assert compute_lr(500, peak_lr=1e-3, warmup_steps=10, schedule="wsd") == pytest.approx(1e-3)
