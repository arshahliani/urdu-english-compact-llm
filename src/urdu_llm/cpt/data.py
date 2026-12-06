"""Packed causal-LM datasets for continual pre-training.

Documents are tokenised with the base tokenizer, each followed by the EOS
token (``<|endoftext|>`` for Qwen2.5 base), concatenated and cut into blocks of
exactly ``seq_len`` tokens (the remainder is dropped). Packing wastes no
compute on padding, which matters on a free T4.

Tokenised blocks are cached as ``.npy`` files under ``<data_dir>/cache/`` so
every run that uses the same mix (and every DDP rank) reuses one tokenisation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np

from ..utils import get_logger, read_jsonl

log = get_logger("urdu_llm.cpt.data")


def pack_token_stream(docs: Iterable[list[int]], eos_id: int, seq_len: int) -> np.ndarray:
    """Concatenate token lists (each + EOS) and cut into ``[n_blocks, seq_len]``."""
    flat: list[int] = []
    for ids in docs:
        flat.extend(ids)
        flat.append(eos_id)
    n_blocks = len(flat) // seq_len
    return np.asarray(flat[: n_blocks * seq_len], dtype=np.uint32).reshape(n_blocks, seq_len)


def _cache_key(path: Path, seq_len: int, max_tokens: int | None, seed: int, tok_name: str) -> str:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{seq_len}|{max_tokens}|{seed}|{tok_name}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def load_blocks(path: str | Path, tokenizer, seq_len: int, cache_dir: str | Path, *,
                max_tokens: int | None = None, seed: int = 42, shuffle_docs: bool = True,
                batch_size: int = 512) -> np.ndarray:
    """Return packed blocks for a JSONL file with a ``text`` field (cached).

    ``max_tokens`` keeps only the first documents (after the seeded shuffle) whose
    tokens add up to that number - used to subsample validation sets.
    """
    path = Path(path)
    cache_dir = Path(cache_dir)
    key = _cache_key(path, seq_len, max_tokens, seed, getattr(tokenizer, "name_or_path", "tok"))
    cache = cache_dir / f"{path.parent.name}_{path.stem}_{seq_len}_{key}.npy"
    if cache.exists():
        blocks = np.load(cache, mmap_mode="r")
        log.info("loaded %s blocks x %d from cache %s", f"{len(blocks):,}", seq_len, cache.name)
        return blocks

    texts = [r["text"] for r in read_jsonl(path) if r.get("text")]
    if shuffle_docs:
        random.Random(f"{seed}-{path.name}").shuffle(texts)
    eos_id = tokenizer.eos_token_id
    token_docs: list[list[int]] = []
    total = 0
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], add_special_tokens=False)["input_ids"]
        for ids in enc:
            token_docs.append(ids)
            total += len(ids) + 1
            if max_tokens and total >= max_tokens:
                break
        if max_tokens and total >= max_tokens:
            break
    blocks = pack_token_stream(token_docs, eos_id, seq_len)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, blocks)
    tmp.replace(cache)
    meta = {"source": str(path), "docs": len(token_docs), "tokens_packed": int(blocks.size),
            "blocks": int(len(blocks)), "seq_len": seq_len}
    cache.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.info("tokenised %s docs from %s -> %s blocks x %d", f"{len(token_docs):,}", path.name,
             f"{len(blocks):,}", seq_len)
    return blocks


class BlockDataset:
    """Map-style dataset over packed blocks; labels = inputs (shift happens in the model)."""

    def __init__(self, blocks: np.ndarray, limit: int | None = None):
        self.blocks = blocks if limit is None else blocks[:limit]

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int) -> dict:
        import torch

        ids = torch.from_numpy(np.asarray(self.blocks[i], dtype=np.int64))
        return {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}
