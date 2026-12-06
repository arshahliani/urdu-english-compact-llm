"""Near-duplicate detection with MinHash + locality-sensitive hashing (LSH).

Exact hashing only removes byte-identical documents. Web and news corpora
also contain *near* duplicates: the same article syndicated with a different
headline, footer or date. These inflate the corpus and make the model memorise.

Method (Broder 1997; as used for The Pile, RefinedWeb, FineWeb):
  1. shingles   = set of word 5-grams of the document, hashed with CRC32;
  2. signature  = for k random hash functions h_i(x) = (a_i * x + b_i) mod p,
                  keep min over shingles  ->  P[sig_i(A) == sig_i(B)] = Jaccard(A, B);
  3. LSH        = split the signature into b bands of r rows; documents that
                  agree on all rows of ANY band become candidates
                  (detection probability 1 - (1 - J^r)^b);
  4. verify     = estimated Jaccard of the candidate pair >= threshold.

Signatures are computed with numpy (vectorised over shingles x permutations),
which is fast enough for a few hundred thousand documents on a laptop.
The first occurrence of a near-duplicate cluster is kept (streaming).
"""
from __future__ import annotations

import zlib

import numpy as np

_MERSENNE_PRIME = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


class MinHashDeduplicator:
    def __init__(self, num_perm: int = 128, bands: int = 16, ngram: int = 5,
                 threshold: float = 0.8, seed: int = 42):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm, self.bands, self.rows = num_perm, bands, num_perm // bands
        self.ngram, self.threshold = ngram, threshold
        rng = np.random.default_rng(seed)
        # a in [1, p), b in [0, p) ; kept < 2^32 so a*x (x < 2^32) fits in uint64
        self.a = rng.integers(1, 1 << 32, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 1 << 32, size=num_perm, dtype=np.uint64)
        self.buckets: list[dict[bytes, int]] = [dict() for _ in range(bands)]
        self.signatures: list[np.ndarray] = []

    # -- signatures -----------------------------------------------------------
    def shingles(self, text: str) -> np.ndarray:
        words = text.split()
        n = self.ngram
        if len(words) < n:
            grams = {" ".join(words)}
        else:
            grams = {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
        return np.fromiter((zlib.crc32(g.encode("utf-8")) for g in grams), dtype=np.uint64, count=len(grams))

    def signature(self, text: str) -> np.ndarray:
        hv = self.shingles(text)
        # (k, n_shingles) -> min over shingles
        phv = (np.outer(self.a, hv) + self.b[:, None]) % _MERSENNE_PRIME & _MAX_HASH
        return phv.min(axis=1)

    @staticmethod
    def jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))

    # -- streaming dedup --------------------------------------------------------
    def is_duplicate(self, text: str) -> bool:
        """Return True if ``text`` near-duplicates an earlier document; else index it."""
        sig = self.signature(text)
        keys = [sig[i * self.rows:(i + 1) * self.rows].tobytes() for i in range(self.bands)]
        for band, key in enumerate(keys):
            other = self.buckets[band].get(key)
            if other is not None and self.jaccard(sig, self.signatures[other]) >= self.threshold:
                return True
        doc_id = len(self.signatures)
        self.signatures.append(sig.astype(np.uint32))
        for band, key in enumerate(keys):
            self.buckets[band].setdefault(key, doc_id)
        return False

    def __len__(self) -> int:
        return len(self.signatures)
