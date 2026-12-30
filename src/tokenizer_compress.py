"""Deterministic surjective tokenizer canonicalizer for Engram conditional memory."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_text(text: str) -> str:
    """NFKC normalize, strip combining accents, lowercase, and collapse whitespace."""
    norm = unicodedata.normalize("NFKC", text)
    decomposed = unicodedata.normalize("NFKD", norm)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowered = stripped.lower()
    return _WHITESPACE_RE.sub(" ", lowered).strip()


class TokenizerCompressor:
    """Maps raw tokenizer IDs to canonical IDs via an int32 lookup table.

    Collapses casing, accent, NFKC compatibility, and whitespace duplicates so
    Engram n-gram tables generalize across surface variations.
    """

    def __init__(
        self,
        raw_to_canonical: np.ndarray,
        canonical_vocab_size: int,
        name: str = "custom",
    ) -> None:
        if raw_to_canonical.dtype != np.int32:
            raw_to_canonical = raw_to_canonical.astype(np.int32, copy=False)
        if raw_to_canonical.ndim != 1:
            raise ValueError(f"raw_to_canonical must be 1D, got shape {raw_to_canonical.shape}")
        self.raw_to_canonical: np.ndarray = raw_to_canonical
        self.raw_vocab_size: int = int(raw_to_canonical.shape[0])
        self.canonical_vocab_size: int = int(canonical_vocab_size)
        self.name: str = name
        self._device_luts: Dict[torch.device, torch.Tensor] = {}

    @property
    def compression_ratio(self) -> float:
        """Fraction of vocabulary collapsed (e.g., 0.23 means 23% reduction)."""
        if self.raw_vocab_size == 0:
            return 0.0
        return 1.0 - (self.canonical_vocab_size / float(self.raw_vocab_size))

    @classmethod
    def from_tiktoken(cls, encoding_name: str = "cl100k_base") -> "TokenizerCompressor":
        """Build compressor from a tiktoken encoding (e.g., cl100k_base)."""
        import tiktoken  # imported lazily so offline CPU tests never require tiktoken

        enc = tiktoken.get_encoding(encoding_name)
        n_vocab = enc.n_vocab
        lut = np.empty(n_vocab, dtype=np.int32)
        canon_map: Dict[Tuple[int, object], int] = {}
        next_id = 0

        for raw_id in range(n_vocab):
            try:
                raw_bytes = enc.decode_single_token_bytes(raw_id)
            except KeyError:
                key: Tuple[int, object] = (2, raw_id)
            else:
                try:
                    decoded = raw_bytes.decode("utf-8", errors="strict")
                    key = (0, canonicalize_text(decoded))
                except UnicodeDecodeError:
                    # Keep partial UTF-8 byte fragments distinct so they don't collapse.
                    key = (1, raw_bytes)

            cid = canon_map.get(key)
            if cid is None:
                cid = next_id
                canon_map[key] = cid
                next_id += 1
            lut[raw_id] = cid

        return cls(lut, canonical_vocab_size=next_id, name=encoding_name)

    @classmethod
    def from_tokens(cls, tokens: List[str], name: str = "tokens") -> "TokenizerCompressor":
        """Build compressor directly from an ordered list of token strings."""
        lut = np.empty(len(tokens), dtype=np.int32)
        canon_map: Dict[str, int] = {}
        next_id = 0
        for raw_id, tok in enumerate(tokens):
            key = canonicalize_text(tok)
            cid = canon_map.get(key)
            if cid is None:
                cid = next_id
                canon_map[key] = cid
                next_id += 1
            lut[raw_id] = cid
        return cls(lut, canonical_vocab_size=next_id, name=name)

    @classmethod
    def from_synthetic(
        cls,
        vocab_size: int = 2048,
        duplicate_fraction: float = 0.25,
    ) -> "TokenizerCompressor":
        """Build a deterministic synthetic vocab with casing/whitespace/accent duplicates."""
        n_base = max(1, int(round(vocab_size * (1.0 - duplicate_fraction))))
        tokens: List[str] = [f"tok{i}" for i in range(n_base)]
        variants = [
            lambda s: s.upper(),
            lambda s: f"  {s} ",
            lambda s: s.title(),
            lambda s: f"\t{s.upper()}\n",
        ]
        idx = 0
        while len(tokens) < vocab_size:
            base = tokens[idx % n_base]
            fn = variants[(idx // n_base) % len(variants)]
            tokens.append(fn(base))
            idx += 1
        return cls.from_tokens(tokens[:vocab_size], name=f"synthetic-{vocab_size}")

    @classmethod
    def auto(
        cls,
        encoding_name: str = "cl100k_base",
        synthetic: bool = False,
        vocab_size: int = 2048,
    ) -> "TokenizerCompressor":
        """Convenience factory used by training scripts and tests."""
        if synthetic:
            return cls.from_synthetic(vocab_size=vocab_size)
        return cls.from_tiktoken(encoding_name)

    def compress_id(self, raw_id: int) -> int:
        """Map a single raw token ID to its canonical ID."""
        return int(self.raw_to_canonical[raw_id])

    def compress_array(self, token_ids: np.ndarray) -> np.ndarray:
        """Map a numpy array of raw token IDs to canonical int32 IDs."""
        return self.raw_to_canonical[np.asarray(token_ids, dtype=np.int64)]

    def compress_tensor(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map a PyTorch tensor of raw token IDs to canonical long IDs on the same device."""
        device = token_ids.device
        lut = self._device_luts.get(device)
        if lut is None:
            lut = torch.from_numpy(self.raw_to_canonical).to(device=device, dtype=torch.long)
            self._device_luts[device] = lut
        return lut[token_ids.long()]

    def state_dict(self) -> Dict[str, object]:
        return {
            "raw_to_canonical": self.raw_to_canonical,
            "canonical_vocab_size": self.canonical_vocab_size,
            "name": self.name,
        }

    def __repr__(self) -> str:
        return (
            f"TokenizerCompressor(name={self.name!r}, raw={self.raw_vocab_size}, "
            f"canonical={self.canonical_vocab_size}, compression={self.compression_ratio:.1%})"
        )
