"""Deterministic FineWeb-Edu streaming loader, fixed val cache, and synthetic offline mode."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def load_or_build_val_cache(
    cache_path: str | Path,
    val_tokens: int = 1_000_000,
    synthetic: bool = False,
    vocab_size: int = 100277,
    encoding_name: str = "cl100k_base",
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    rank: int = 0,
    seed: int = 1337,
) -> np.ndarray:
    """Load fixed held-out validation token cache or build it atomically on rank 0."""
    path = Path(cache_path)
    if path.exists():
        return np.load(path)

    if rank == 0:
        if synthetic:
            rng = np.random.default_rng(seed)
            arr = rng.integers(0, vocab_size, size=(val_tokens,), dtype=np.int32)
            _atomic_save_npy(path, arr)
            return arr

        import tiktoken
        from datasets import load_dataset

        enc = tiktoken.get_encoding(encoding_name)
        eot = enc.eot_token
        ds = load_dataset(
            dataset_name,
            name=dataset_config,
            split="train",
            streaming=True,
        )
        buf: List[int] = []
        for sample in ds:
            text = sample.get("text", "")
            if not text:
                continue
            buf.extend(enc.encode_ordinary(text))
            buf.append(eot)
            if len(buf) >= val_tokens:
                break
        arr = np.asarray(buf[:val_tokens], dtype=np.int32)
        _atomic_save_npy(path, arr)
        return arr

    # Non-zero ranks wait for rank 0's atomic file write.
    deadline = time.time() + 1800.0
    while not path.exists():
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for validation cache at {path}")
        time.sleep(1.0)
    return np.load(path)


class TokenStreamIterator:
    """Deterministic DDP-sharded streaming batch generator with exact resume counters.

    Yields ``(x, y)`` LongTensor pairs of shape ``[batch_size, seq_len]`` and keeps
    ``self.samples_seen`` and ``self.tokens_seen`` updated for seamless checkpoint resume.
    """

    def __init__(
        self,
        batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        synthetic: bool = False,
        vocab_size: int = 100277,
        encoding_name: str = "cl100k_base",
        dataset_name: str = "HuggingFaceFW/fineweb-edu",
        dataset_config: str = "sample-10BT",
        skip_val_docs: int = 0,
        start_samples_seen: int = 0,
        start_tokens_seen: int = 0,
        seed: int = 42,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.synthetic = bool(synthetic)
        self.vocab_size = int(vocab_size)
        self.encoding_name = encoding_name
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.skip_val_docs = int(skip_val_docs)
        self.samples_seen = int(start_samples_seen)
        self.tokens_seen = int(start_tokens_seen)
        self.seed = int(seed)

    def _token_stream(self) -> Iterator[int]:
        if self.synthetic:
            rng = np.random.default_rng(self.seed + 1009 * self.rank)
            # Fast-forward deterministically if resuming.
            if self.samples_seen > 0:
                _ = rng.integers(0, self.vocab_size, size=(self.samples_seen * 16,), dtype=np.int32)
            chunk_len = max(self.batch_size * (self.seq_len + 1) * 4, 4096)
            while True:
                chunk = rng.integers(0, self.vocab_size, size=(chunk_len,), dtype=np.int32)
                self.samples_seen += 1
                yield from chunk.tolist()

        import tiktoken
        from datasets import load_dataset

        enc = tiktoken.get_encoding(self.encoding_name)
        eot = enc.eot_token

        ds = load_dataset(
            self.dataset_name,
            name=self.dataset_config,
            split="train",
            streaming=True,
        )
        # Skip initial validation region plus any already-consumed samples on this rank.
        skip_count = self.samples_seen
        for doc_idx, sample in enumerate(ds):
            if doc_idx < self.skip_val_docs:
                continue
            if (doc_idx % self.world_size) != self.rank:
                continue
            if skip_count > 0:
                # Deterministic fast-forward of already processed per-rank documents.
                local_idx = (doc_idx - self.skip_val_docs) // self.world_size
                if local_idx < skip_count:
                    continue
            text = sample.get("text", "")
            self.samples_seen += 1
            if not text:
                continue
            ids = enc.encode_ordinary(text)
            ids.append(eot)
            yield from ids

    def batches(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Infinite iterator yielding ``(x, y)`` of shape ``[batch_size, seq_len]``."""
        needed = self.batch_size * self.seq_len + 1
        stream = self._token_stream()
        buf: List[int] = []
        while True:
            while len(buf) < needed:
                try:
                    buf.append(next(stream))
                except StopIteration:
                    # Restart stream cleanly if dataset epoch ends.
                    stream = self._token_stream()
            chunk = np.asarray(buf[:needed], dtype=np.int64)
            # Keep last token as the start of next sequence for clean continuity.
            buf = buf[needed - 1 :]

            x = torch.from_numpy(chunk[:-1].reshape(self.batch_size, self.seq_len).copy())
            y = torch.from_numpy(chunk[1:].reshape(self.batch_size, self.seq_len).copy())
            self.tokens_seen += self.batch_size * self.seq_len * self.world_size
            yield x, y


def get_val_batch(
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    offset: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice a deterministic ``(x, y)`` batch from the held-out validation cache."""
    needed = batch_size * seq_len + 1
    total = int(val_tokens.shape[0])
    if total < needed:
        raise ValueError(
            f"val_tokens length ({total}) is smaller than needed batch ({needed})"
        )
    start = offset % (total - needed + 1)
    chunk = val_tokens[start : start + needed].astype(np.int64, copy=False)
    x = torch.from_numpy(chunk[:-1].reshape(batch_size, seq_len)).to(device=device)
    y = torch.from_numpy(chunk[1:].reshape(batch_size, seq_len)).to(device=device)
    return x, y
