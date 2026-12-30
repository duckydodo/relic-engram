"""Engram conditional memory module with prime-sized multi-head n-gram hashing
and Mikoshi pinned-host-RAM async PCIe offload.
"""

from __future__ import annotations

import math
import random
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm

_HASH_MASK = 0x7FFF_FFFF_FFFF_FFFF  # keep int64 non-negative before prime modulo


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    limit = int(math.isqrt(n))
    for i in range(5, limit + 1, 6):
        if n % i == 0 or n % (i + 2) == 0:
            return False
    return True


def next_prime(n: int) -> int:
    candidate = max(2, int(n))
    if candidate % 2 == 0 and candidate > 2:
        candidate += 1
    while not is_prime(candidate):
        candidate += 2
    return candidate


@dataclass
class PrefetchHandle:
    """In-flight H2D Engram lookup buffer synchronized before Layer 2 consumes it.

    Holds ``host_buffer`` alive until ``event`` completes to prevent DMA use-after-free,
    and optionally holds a ``Future`` when running gather + H2D copy on the worker thread.
    """

    embeddings: Optional[torch.Tensor] = None
    event: Optional[torch.cuda.Event] = None
    host_buffer: Optional[torch.Tensor] = None
    future: Optional[Future[Tuple[torch.Tensor, Optional[torch.cuda.Event], torch.Tensor]]] = None


class EngramModule(nn.Module):
    """Multi-head n-gram Engram conditional memory with FP32 context-aware gating.

    Supports three table residency modes ("Mikoshi"):
      - ``"gpu"``: trainable nn.Embedding tables resident on the model device.
      - ``"cpu_sync"``: pinned host-RAM tables gathered and copied synchronously.
      - ``"cpu_async"``: pinned host-RAM tables prefetched on a dedicated CUDA stream
        and synchronized via a CUDA event right before consumption.
    """

    def __init__(
        self,
        d_model: int = 512,
        n_gram_orders: Sequence[int] = (2, 3),
        num_heads: int = 4,
        d_head: int = 32,
        base_table_size: int = 16381,
        kernel_size: int = 4,
        offload_mode: str = "gpu",
        table_dtype: Optional[torch.dtype] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if offload_mode not in ("gpu", "cpu_sync", "cpu_async"):
            raise ValueError(
                f"offload_mode must be one of ('gpu', 'cpu_sync', 'cpu_async'), got {offload_mode!r}"
            )
        if not n_gram_orders or any(n < 2 for n in n_gram_orders):
            raise ValueError(f"n_gram_orders must contain integers >= 2, got {n_gram_orders}")

        self.d_model = d_model
        self.n_gram_orders = tuple(int(n) for n in n_gram_orders)
        self.num_heads = int(num_heads)
        self.d_head = int(d_head)
        self.total_heads = len(self.n_gram_orders) * self.num_heads
        self.d_mem = self.total_heads * self.d_head
        self.kernel_size = int(kernel_size)
        self.offload_mode = offload_mode
        self.seed = int(seed)

        if table_dtype is None:
            table_dtype = torch.float16 if offload_mode != "gpu" else torch.float32
        self.table_dtype = table_dtype

        # Distinct prime table sizes per (order, head) to avoid harmonic collisions.
        self.table_sizes: List[int] = []
        cursor = int(base_table_size)
        for _ in range(self.total_heads):
            p = next_prime(cursor)
            self.table_sizes.append(p)
            cursor = p + 2

        # Deterministic large odd multipliers for multiplicative-XOR hashing.
        rng = random.Random(seed)
        multipliers_per_head: List[List[int]] = []
        head_orders: List[int] = []
        for order in self.n_gram_orders:
            for _ in range(self.num_heads):
                mults = [rng.randrange(1, 1 << 62) | 1 for _ in range(order)]
                multipliers_per_head.append(mults)
                head_orders.append(order)
        self._multipliers: List[List[int]] = multipliers_per_head
        self._head_orders: List[int] = head_orders

        # Store embedding tables according to offload_mode.
        self.tables: Optional[nn.ModuleList] = None
        self._cpu_tables: Optional[List[torch.Tensor]] = None
        self._prefetch_stream: Optional[torch.cuda.Stream] = None
        self._pinned_staging: Optional[torch.Tensor] = None
        self._last_prefetch_event: Optional[torch.cuda.Event] = None
        self._prefetch_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram_prefetch")
            if offload_mode == "cpu_async"
            else None
        )

        if offload_mode == "gpu":
            self.tables = nn.ModuleList(
                [nn.Embedding(size, d_head) for size in self.table_sizes]
            )
            for emb in self.tables:
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
                if table_dtype != emb.weight.dtype:
                    emb.weight.data = emb.weight.data.to(table_dtype)
        else:
            pin = torch.cuda.is_available()
            gen = torch.Generator(device="cpu").manual_seed(seed)
            cpu_tables: List[torch.Tensor] = []
            chunk_rows = 262_144  # ~32 MB temporary FP32 buffer for 2B-param safe init
            for size in self.table_sizes:
                t = torch.empty(
                    (size, d_head), dtype=table_dtype, device="cpu", pin_memory=pin
                )
                for start in range(0, size, chunk_rows):
                    end = min(start + chunk_rows, size)
                    t[start:end].copy_(
                        torch.randn(
                            (end - start, d_head), generator=gen, dtype=torch.float32
                        )
                        * 0.02
                    )
                cpu_tables.append(t)
            # Plain Python list so model.to("cuda") keeps Mikoshi tables in host RAM.
            self._cpu_tables = cpu_tables

        # FP32 context-aware gating projections & norms.
        self.w_k = nn.Linear(self.d_mem, d_model, bias=False)
        self.w_v = nn.Linear(self.d_mem, d_model, bias=False)
        self.norm_h = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)

        # Causal depthwise Conv1d (applied with explicit left padding of kernel_size - 1).
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=self.kernel_size,
            groups=d_model,
            bias=True,
        )
        nn.init.normal_(self.w_k.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv.bias)

    def _get_prefetch_stream(self, device: torch.device) -> Optional[torch.cuda.Stream]:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        if self._prefetch_stream is None or self._prefetch_stream.device != device:
            self._prefetch_stream = torch.cuda.Stream(device=device)
        return self._prefetch_stream

    def table_num_params(self) -> int:
        """Total parameters held in Engram hash tables (GPU or Mikoshi CPU RAM)."""
        return sum(size * self.d_head for size in self.table_sizes)

    def compute_hash_ids(self, compressed_ids: torch.Tensor) -> List[torch.Tensor]:
        """Compute deterministic multiplicative-XOR hash IDs for each (order, head).

        Args:
            compressed_ids: Long/int tensor of shape ``[B, T]``.

        Returns:
            List of ``total_heads`` int64 tensors, each of shape ``[B, T]``.
        """
        ids = compressed_ids.to(dtype=torch.int64)
        bsz, seq_len = ids.shape
        device = ids.device

        # Cache left-padded suffix tensors per n-gram order.
        order_windows = {}
        for order in self.n_gram_orders:
            padded = F.pad(ids, (order - 1, 0), mode="constant", value=0)
            # Each slice is [B, T], ordered from oldest token to current token.
            order_windows[order] = [
                padded[:, offset : offset + seq_len] for offset in range(order)
            ]

        hash_ids: List[torch.Tensor] = []
        for head_idx in range(self.total_heads):
            order = self._head_orders[head_idx]
            mults = self._multipliers[head_idx]
            table_size = self.table_sizes[head_idx]
            windows = order_windows[order]

            acc = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)
            for tok, mult in zip(windows, mults):
                mixed = (tok * mult) & _HASH_MASK
                acc = torch.bitwise_xor(acc, mixed)
            hash_ids.append(torch.remainder(acc, table_size))
        return hash_ids

    def close(self) -> None:
        """Shut down persistent prefetch executor and wait for in-flight DMA."""
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=True)
            self._prefetch_executor = None
        if self._last_prefetch_event is not None:
            self._last_prefetch_event.synchronize()
            self._last_prefetch_event = None
        self._pinned_staging = None

    def __del__(self) -> None:
        executor = getattr(self, "_prefetch_executor", None)
        if executor is not None:
            try:
                executor.shutdown(wait=False)
            except Exception:
                pass

    def _get_pinned_staging(self, bsz: int, seq_len: int) -> torch.Tensor:
        """Return reusable contiguous pinned host buffer of shape [total_heads, B, T, d_head]."""
        needed_shape = (self.total_heads, bsz, seq_len, self.d_head)
        buf = self._pinned_staging
        if buf is None or buf.shape != needed_shape or buf.dtype != self.table_dtype:
            buf = torch.empty(
                needed_shape,
                dtype=self.table_dtype,
                device="cpu",
                pin_memory=torch.cuda.is_available(),
            )
            self._pinned_staging = buf
        return buf

    def _unpack_gathered(self, gathered: torch.Tensor) -> torch.Tensor:
        """Convert [total_heads, B, T, d_head] staging layout to [B, T, d_mem]."""
        _, bsz, seq_len, _ = gathered.shape
        return gathered.permute(1, 2, 0, 3).contiguous().view(bsz, seq_len, self.d_mem)

    def _gather_cpu_tables(self, compressed_ids: torch.Tensor) -> torch.Tensor:
        """Gather rows from pinned host-RAM tables into the reusable pinned staging buffer."""
        assert self._cpu_tables is not None
        if compressed_ids.device.type == "cpu":
            ids_cpu = compressed_ids.detach().to(dtype=torch.int64)
        else:
            ids_cpu = compressed_ids.detach().to(device="cpu", dtype=torch.int64)
        bsz, seq_len = ids_cpu.shape
        hash_ids = self.compute_hash_ids(ids_cpu)
        staging = self._get_pinned_staging(bsz, seq_len)
        for head_idx, (h_ids, table) in enumerate(zip(hash_ids, self._cpu_tables)):
            out_slice = staging[head_idx].view(-1, self.d_head)
            torch.index_select(table, 0, h_ids.reshape(-1), out=out_slice)
        return staging

    def _gather_gpu_tables(self, compressed_ids: torch.Tensor) -> torch.Tensor:
        assert self.tables is not None
        hash_ids = self.compute_hash_ids(compressed_ids)
        chunks = [emb(h_ids) for emb, h_ids in zip(self.tables, hash_ids)]
        return torch.cat(chunks, dim=-1)

    def _prefetch_worker(
        self,
        ids_cpu: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.cuda.Event], torch.Tensor]:
        """Worker-thread task: wait for prior DMA, gather into pinned staging, launch H2D."""
        # Prevent overwriting _pinned_staging while a previous H2D DMA is still reading it.
        if self._last_prefetch_event is not None:
            self._last_prefetch_event.synchronize()

        gathered_cpu = self._gather_cpu_tables(ids_cpu)
        stream = self._get_prefetch_stream(device)
        if stream is not None:
            event = torch.cuda.Event()
            with torch.cuda.stream(stream):
                emb_dev = gathered_cpu.to(device=device, non_blocking=True)
                event.record(stream)
            self._last_prefetch_event = event
            return emb_dev, event, gathered_cpu

        # CPU fallback for unit testing the async interface without CUDA.
        return gathered_cpu.to(device=device), None, gathered_cpu

    def prefetch(
        self,
        compressed_ids: torch.Tensor,
        device: torch.device,
    ) -> Optional[PrefetchHandle]:
        """Kick off threaded async H2D prefetch for ``cpu_async`` mode.

        Returns a ``PrefetchHandle`` holding the ``Future`` immediately so the main thread
        can queue Prelude Layers 0-1 on the GPU default stream concurrently.
        Returns ``None`` in non-async modes.
        """
        if self.offload_mode != "cpu_async":
            return None

        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="engram_prefetch"
            )

        if compressed_ids.device.type == "cpu":
            ids_cpu = compressed_ids.detach().to(dtype=torch.int64)
        else:
            ids_cpu = compressed_ids.detach().to(device="cpu", dtype=torch.int64)

        fut = self._prefetch_executor.submit(self._prefetch_worker, ids_cpu, device)
        return PrefetchHandle(future=fut)

    def load_tables_from_gpu_state(self, state_tables: Sequence[torch.Tensor]) -> None:
        """Helper to copy trained weights into CPU Mikoshi tables."""
        if self._cpu_tables is None:
            raise RuntimeError("load_tables_from_gpu_state only applies to CPU offload modes")
        for dst, src in zip(self._cpu_tables, state_tables):
            dst.copy_(src.detach().to(device="cpu", dtype=dst.dtype))

    def forward(
        self,
        h: torch.Tensor,
        compressed_ids: Optional[torch.Tensor] = None,
        prefetched: Optional[PrefetchHandle] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply Engram conditional memory injection.

        Args:
            h: Hidden states ``[B, T, d_model]``.
            compressed_ids: Canonical token IDs ``[B, T]``. Required unless
                ``prefetched`` is supplied.
            prefetched: Optional ``PrefetchHandle`` created by ``prefetch()``
                before Prelude Layer 0 in ``cpu_async`` mode.

        Returns:
            Tuple ``(out, mean_alpha)`` where ``out`` has shape ``[B, T, d_model]``
            and ``mean_alpha`` is a detached scalar FP32 tensor in ``(0, 1)``.
        """
        if prefetched is not None:
            if prefetched.future is not None:
                emb_dev, event, host_buf = prefetched.future.result()
                prefetched.embeddings = emb_dev
                prefetched.event = event
                prefetched.host_buffer = host_buf
            if prefetched.event is not None and h.is_cuda:
                torch.cuda.current_stream(h.device).wait_event(prefetched.event)
            assert prefetched.embeddings is not None
            e_t = self._unpack_gathered(prefetched.embeddings)
        else:
            if compressed_ids is None:
                raise ValueError("compressed_ids is required when prefetched is None")
            if self.offload_mode == "gpu":
                e_t = self._gather_gpu_tables(compressed_ids)
            elif self.offload_mode == "cpu_sync":
                gathered_cpu = self._gather_cpu_tables(compressed_ids)
                e_t = self._unpack_gathered(
                    gathered_cpu.to(device=h.device, non_blocking=False)
                )
            else:
                handle = self.prefetch(compressed_ids, device=h.device)
                assert handle is not None
                assert handle.future is not None
                emb_dev, event, host_buf = handle.future.result()
                handle.embeddings = emb_dev
                handle.event = event
                handle.host_buffer = host_buf
                if event is not None and h.is_cuda:
                    torch.cuda.current_stream(h.device).wait_event(event)
                e_t = self._unpack_gathered(emb_dev)

        # FP32 context-aware gating to avoid FP16 overflow/underflow on T4.
        orig_dtype = h.dtype
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_fp32 = h.float()
            e_fp32 = e_t.float()

            k = F.linear(e_fp32, self.w_k.weight.float())
            v = F.linear(e_fp32, self.w_v.weight.float())

            h_norm = self.norm_h(h_fp32)
            k_norm = self.norm_k(k)

            scale = 1.0 / math.sqrt(self.d_model)
            gate_logits = (h_norm * k_norm).sum(dim=-1, keepdim=True) * scale
            alpha = torch.sigmoid(gate_logits)  # [B, T, 1], strictly in (0, 1)

            v_gated = alpha * v  # [B, T, d_model]

            # Causal depthwise Conv1d(kernel_size=4) + SiLU.
            x = v_gated.transpose(1, 2)  # [B, d_model, T]
            x = F.pad(x, (self.kernel_size - 1, 0))
            conv_out = F.conv1d(
                x,
                self.conv.weight.float(),
                self.conv.bias.float() if self.conv.bias is not None else None,
                groups=self.d_model,
            )
            conv_out = F.silu(conv_out).transpose(1, 2)  # [B, T, d_model]
            out_fp32 = h_fp32 + conv_out

        mean_alpha = alpha.mean().detach()
        return out_fp32.to(orig_dtype), mean_alpha
