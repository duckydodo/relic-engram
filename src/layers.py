"""Core Transformer layers for relic-engram: RMSNorm, RoPE, GQA+QK-Norm+SWA, and DeepSeekMoE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm evaluated in FP32 for numerical stability under T4 FP16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with dynamic sequence-length cache."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_len = 0
        self._cos_cache: Optional[torch.Tensor] = None
        self._sin_cache: Optional[torch.Tensor] = None
        self._build_cache(max_seq_len, device=torch.device("cpu"))

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cache = emb.cos()[None, None, :, :]  # [1, 1, T, head_dim]
        self._sin_cache = emb.sin()[None, None, :, :]
        self._max_seq_len = seq_len

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        if (
            self._cos_cache is None
            or seq_len > self._max_seq_len
            or self._cos_cache.device != q.device
        ):
            self._build_cache(max(seq_len, self._max_seq_len), device=q.device)
        assert self._cos_cache is not None and self._sin_cache is not None
        cos = self._cos_cache[:, :, :seq_len, :]
        sin = self._sin_cache[:, :, :seq_len, :]
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x_fp32 = x.float()
    out = (x_fp32 * cos) + (_rotate_half(x_fp32) * sin)
    return out.to(orig_dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network used for shared and routed MoE experts."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GQA(nn.Module):
    """Grouped Query Attention with FP32 QK-Norm, RoPE, SDPA, and optional Sliding-Window."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        window_size: Optional[int] = None,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # QK-Norm in FP32 prevents FP16 attention logit spikes.
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

        self._swa_mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def _get_swa_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        assert self.window_size is not None
        key = (seq_len, device)
        mask = self._swa_mask_cache.get(key)
        if mask is None:
            idx = torch.arange(seq_len, device=device)
            # True = attend, False = masked out.
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.window_size)
            self._swa_mask_cache[key] = mask
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rope(q, k)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        drop_p = self.dropout if self.training else 0.0
        if self.window_size is not None and seq_len > self.window_size:
            mask = self._get_swa_mask(seq_len, x.device)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class DeepSeekMoE(nn.Module):
    """DeepSeek-style MoE: 1 shared SwiGLU expert + top-k routed SwiGLU experts
    with FP32 router and aux-loss-free routing-bias load balancing.
    """

    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 1024,
        num_experts: int = 6,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, num_experts={num_experts}]")

        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k

        self.shared_expert = SwiGLU(d_model, d_ff)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(num_experts)])
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # Aux-loss-free load-balancing bias (updated out-of-graph, no grad distortion).
        self.register_buffer("routing_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer(
            "last_expert_counts",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)  # [N, D]
        n_tokens = x_flat.shape[0]

        # Shared expert processes every token.
        shared_out = self.shared_expert(x_flat)

        # FP32 router scores; routing choice uses biased scores, weights use unbiased scores.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.router.weight.float())
            scores = torch.softmax(logits, dim=-1)  # [N, E]
            biased_scores = scores + self.routing_bias.float()
            _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # [N, K]
            topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Record expert selection counts for aux-loss-free bias update & logging.
        with torch.no_grad():
            counts = torch.bincount(
                topk_idx.reshape(-1), minlength=self.num_experts
            ).float()
            self.last_expert_counts.copy_(counts)

        # Dispatch tokens to each routed expert.
        routed_out = torch.zeros_like(x_flat, dtype=shared_out.dtype)
        for expert_idx, expert in enumerate(self.experts):
            token_pos, k_pos = torch.where(topk_idx == expert_idx)
            if token_pos.numel() == 0:
                if self.training:
                    # Guarantee every SwiGLU parameter receives a 0.0 grad for DDP sync.
                    touch = sum(p.sum() for p in expert.parameters())
                    routed_out = routed_out + (0.0 * touch).to(routed_out.dtype)
                continue
            exp_in = x_flat[token_pos]
            exp_out = expert(exp_in)
            w = topk_weights[token_pos, k_pos].to(exp_out.dtype).unsqueeze(-1)
            routed_out.index_add_(0, token_pos, exp_out * w)

        out = shared_out + routed_out
        return out.view(bsz, seq_len, dim).to(orig_dtype)

    @torch.no_grad()
    def update_routing_bias(self, lr: float = 1e-3, max_abs: float = 4.0) -> None:
        """Adjust per-expert routing bias without adding any auxiliary loss."""
        total = self.last_expert_counts.sum().item()
        if total <= 0:
            return
        load = self.last_expert_counts / total
        target = 1.0 / float(self.num_experts)
        error = target - load
        self.routing_bias.add_(lr * torch.sign(error))
        self.routing_bias.clamp_(-max_abs, max_abs)

    def get_load_shares(self) -> Tuple[float, float]:
        """Return (min_share, max_share) across routed experts from the last forward."""
        total = self.last_expert_counts.sum().item()
        if total <= 0:
            return (0.0, 0.0)
        shares = self.last_expert_counts / total
        return (float(shares.min().item()), float(shares.max().item()))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block combining GQA (+ optional SWA) and DeepSeekMoE."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        d_ff: int = 1024,
        num_experts: int = 6,
        top_k: int = 2,
        window_size: Optional[int] = None,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GQA(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            window_size=window_size,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        self.moe_norm = RMSNorm(d_model)
        self.moe = DeepSeekMoE(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            top_k=top_k,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.moe(self.moe_norm(x))
        return x
