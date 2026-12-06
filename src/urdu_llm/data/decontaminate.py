"""N-gram decontamination against the evaluation prompts.

What is indexed is the evaluation CONTENT, not the instruction wrapper: the
sentence to translate (text inside « »), the passage to summarise (text after
the first blank line), QA questions, and every reference answer. Indexing the
wrappers would flag thousands of training examples that merely share a common
template such as "اس اردو جملے کا انگریزی میں ترجمہ کریں" - that is not leakage.

A training text is contaminated if
  * it shares any word n-gram (default n = 8) with an evaluation content item, or
  * it contains, as a contiguous word sequence, a whole evaluation item shorter
    than n words (short sentences such as "Honesty is the best policy").
Words are lower-cased and punctuation is removed before matching.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

_PUNCT_RE = re.compile(r"[^\w\s]", re.U)
_QUOTED_RE = re.compile(r"«([^»]+)»")


def _words(text: str) -> list[str]:
    return _PUNCT_RE.sub(" ", text.lower()).split()


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def eval_content(rec: dict) -> list[str]:
    """The parts of an evaluation item that must not appear in training data."""
    prompt = rec["prompt"]
    parts = [rec.get("reference") or ""] if not rec.get("open") else []
    quoted = _QUOTED_RE.findall(prompt)
    if quoted:                       # translation: the source sentence
        parts += quoted
    elif "\n\n" in prompt:           # summarisation: the passage
        parts.append(prompt.split("\n\n", 1)[1])
    else:                            # QA: the question itself
        parts.append(prompt)
    return [p for p in parts if p.strip()]


class Decontaminator:
    def __init__(self, contents: Iterable[str], n: int = 8, min_short_words: int = 4):
        self.n = n
        self.index: set[tuple[str, ...]] = set()
        self.short: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        for t in contents:
            w = _words(t)
            if len(w) >= n:
                self.index |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
            elif len(w) >= min_short_words:
                self.short[len(w)].add(tuple(w))

    @classmethod
    def from_eval_prompts(cls, path: str | Path, n: int = 8) -> "Decontaminator":
        contents: list[str] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    contents += eval_content(json.loads(line))
        return cls(contents, n)

    def is_contaminated(self, text: str) -> bool:
        w = _words(text)
        n = self.n
        if any(tuple(w[i:i + n]) in self.index for i in range(len(w) - n + 1)):
            return True
        for k, seqs in self.short.items():
            if any(tuple(w[i:i + k]) in seqs for i in range(len(w) - k + 1)):
                return True
        return False
