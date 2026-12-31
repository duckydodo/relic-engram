"""RelicLM: stacked frontier mini-LLM (Prelude -> Engram -> Looped Core -> Coda)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .engram import EngramModule
from .layers import DeepSeekMoE, RMSNorm, TransformerBlock
from .tokenizer_compress import TokenizerCompressor


@dataclass
class RelicConfig:
    vocab_size: int = 100277
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1024
    num_experts: int = 6
    top_k: int = 2
    n_prelude_layers: int = 2
    n_core_layers: int = 2
    n_coda_layers: int = 2
    num_loops: int = 2
    swa_window_size: int = 256
    engram_n_gram_orders: Tuple[int, ...] = (2, 3)
    engram_num_heads: int = 4
    engram_d_head: int = 32
    engram_base_table_size: int = 16381
    engram_kernel_size: int = 4
    engram_table_dtype: Optional[str] = None
    offload_mode: str = "gpu"
    max_seq_len: int = 1024
    dropout: float = 0.0
    tie_embeddings: bool = True
    seed: int = 42

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["engram_n_gram_orders"] = list(self.engram_n_gram_orders)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "RelicConfig":
        copied = dict(data)
        if "engram_n_gram_orders" in copied:
            copied["engram_n_gram_orders"] = tuple(int(x) for x in copied["engram_n_gram_orders"])  # type: ignore[arg-type]
        return cls(**copied)  # type: ignore[arg-type]


_DTYPE_MAP: Dict[str, torch.dtype] = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _resolve_table_dtype(name: Optional[str]) -> Optional[torch.dtype]:
    if name is None:
        return None
    key = name.lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported engram_table_dtype={name!r}; expected one of {tuple(_DTYPE_MAP)}")
    return _DTYPE_MAP[key]


class RelicLM(nn.Module):
    """Frontier mini-LLM with GQA+QK-Norm, DeepSeekMoE, Engram memory, and Looped Core.

    Topology:
      1. Prelude (2 global GQA + MoE layers)
      2. Engram conditional memory injection (Layer 2)
      3. Looped Core (2 shared SWA + MoE layers, looped R times; default R=2)
      4. Coda (2 global GQA + MoE layers)
      5. RMSNorm + LM Head
    """

    def __init__(
        self,
        config: RelicConfig,
        compressor: Optional[TokenizerCompressor] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.compressor = compressor

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.prelude = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    num_experts=config.num_experts,
                    top_k=config.top_k,
                    window_size=None,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                )
                for _ in range(config.n_prelude_layers)
            ]
        )

        self.engram = EngramModule(
            d_model=config.d_model,
            n_gram_orders=config.engram_n_gram_orders,
            num_heads=config.engram_num_heads,
            d_head=config.engram_d_head,
            base_table_size=config.engram_base_table_size,
            kernel_size=config.engram_kernel_size,
            offload_mode=config.offload_mode,
            table_dtype=_resolve_table_dtype(config.engram_table_dtype),
            seed=config.seed,
        )

        self.core = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    num_experts=config.num_experts,
                    top_k=config.top_k,
                    window_size=config.swa_window_size,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                )
                for _ in range(config.n_core_layers)
            ]
        )

        self.coda = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                    num_experts=config.num_experts,
                    top_k=config.top_k,
                    window_size=None,
                    dropout=config.dropout,
                    max_seq_len=config.max_seq_len,
                )
                for _ in range(config.n_coda_layers)
            ]
        )

        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _iter_moe_layers(self) -> List[DeepSeekMoE]:
        blocks = list(self.prelude) + list(self.core) + list(self.coda)
        return [b.moe for b in blocks]

    @torch.no_grad()
    def update_moe_biases(self, lr: float = 1e-3, max_abs: float = 4.0) -> None:
        """Apply aux-loss-free load-balancing bias update across all MoE blocks."""
        for moe in self._iter_moe_layers():
            moe.update_routing_bias(lr=lr, max_abs=max_abs)

    def get_moe_load_stats(self) -> Tuple[float, float]:
        """Return (min_share, max_share) aggregated across all MoE layers."""
        mins: List[float] = []
        maxs: List[float] = []
        for moe in self._iter_moe_layers():
            lo, hi = moe.get_load_shares()
            if hi > 0:
                mins.append(lo)
                maxs.append(hi)
        if not maxs:
            return (0.0, 0.0)
        return (min(mins), max(maxs))

    def count_params(self) -> Dict[str, int]:
        """Return total, trainable, engram-table, and approximate active non-embed params."""
        module_params = sum(p.numel() for p in self.parameters())
        cpu_table_params = (
            self.engram.table_num_params() if self.engram.offload_mode != "gpu" else 0
        )
        total_params = module_params + cpu_table_params
        embed_params = self.tok_emb.weight.numel()
        if not self.config.tie_embeddings:
            embed_params += self.lm_head.weight.numel()

        # Active non-embedding params per token (1 shared + top_k routed experts per block)
        def block_active(block: TransformerBlock) -> int:
            attn_p = sum(p.numel() for p in block.attn.parameters()) + sum(
                p.numel() for p in block.attn_norm.parameters()
            )
            moe = block.moe
            shared_p = sum(p.numel() for p in moe.shared_expert.parameters())
            one_routed_p = sum(p.numel() for p in moe.experts[0].parameters())
            router_p = sum(p.numel() for p in moe.router.parameters())
            norm_p = sum(p.numel() for p in block.moe_norm.parameters())
            return attn_p + norm_p + router_p + shared_p + moe.top_k * one_routed_p

        prelude_act = sum(block_active(b) for b in self.prelude)
        core_act = sum(block_active(b) for b in self.core) * self.config.num_loops
        coda_act = sum(block_active(b) for b in self.coda)
        engram_gate_p = (
            sum(p.numel() for p in self.engram.w_k.parameters())
            + sum(p.numel() for p in self.engram.w_v.parameters())
            + sum(p.numel() for p in self.engram.conv.parameters())
            + sum(p.numel() for p in self.engram.norm_h.parameters())
            + sum(p.numel() for p in self.engram.norm_k.parameters())
        )
        active_non_embed = prelude_act + engram_gate_p + core_act + coda_act

        return {
            "total": total_params,
            "module_gpu": module_params,
            "engram_tables": self.engram.table_num_params(),
            "embedding": embed_params,
            "active_non_embed": active_non_embed,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: Optional[int] = None,
        compressed_ids: Optional[torch.Tensor] = None,
        cpu_compressed_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run RelicLM forward pass.

        Args:
            input_ids: Raw token IDs ``[B, T]``.
            num_loops: Optional override for Looped Core depth ``R`` (e.g., 1, 2, 4).
            compressed_ids: Optional precomputed canonical token IDs ``[B, T]``.
            cpu_compressed_ids: Optional precomputed canonical token IDs already on CPU
                (avoids a GPU->CPU sync stall in ``cpu_sync`` / ``cpu_async`` modes).

        Returns:
            Tuple ``(logits, mean_alpha)`` where ``logits`` has shape
            ``[B, T, vocab_size]`` and ``mean_alpha`` is a detached scalar FP32 tensor.
        """
        if self.engram.offload_mode in ("cpu_sync", "cpu_async") and cpu_compressed_ids is not None:
            engram_ids = cpu_compressed_ids
        elif compressed_ids is not None:
            engram_ids = compressed_ids
        elif self.compressor is not None:
            engram_ids = self.compressor.compress_tensor(input_ids)
        else:
            engram_ids = input_ids

        # In cpu_async ("Mikoshi") mode, kick off threaded H2D prefetch BEFORE Layer 0.
        prefetch_handle = None
        if self.engram.offload_mode == "cpu_async":
            prefetch_handle = self.engram.prefetch(engram_ids, device=input_ids.device)

        h = self.tok_emb(input_ids)

        # 1. Prelude (Layers 0-1) — overlaps PCIe H2D transfer in cpu_async mode.
        for block in self.prelude:
            h = block(h)

        # 2. The Relic (Engram injection at Layer 2).
        h, mean_alpha = self.engram(
            h,
            compressed_ids=engram_ids if prefetch_handle is None else None,
            prefetched=prefetch_handle,
        )

        # 3. Looped Recurrent Core (R iterations over shared SWA + MoE layers).
        loops = self.config.num_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")
        for _ in range(loops):
            for block in self.core:
                h = block(h)

        # 4. Coda (final global GQA + MoE layers).
        for block in self.coda:
            h = block(h)

        h = self.final_norm(h)
        logits = self.lm_head(h)
        return logits, mean_alpha
