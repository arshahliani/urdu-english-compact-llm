"""Readers that turn every raw source format into a stream of document strings."""
from __future__ import annotations

import bz2
import csv
import gzip
import json
import lzma
import sys
from pathlib import Path
from typing import Iterator


def open_text(path: str | Path):
    path = str(path)
    kw = dict(encoding="utf-8", errors="replace", newline="")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", **kw)
    if path.endswith(".xz"):
        return lzma.open(path, "rt", **kw)
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", **kw)
    return open(path, "r", **kw)


def iter_documents(src: dict, base_dir: str | Path) -> Iterator[str]:
    """Yield raw documents of one source described by a ``urdu.sources`` entry.

    Formats: parquet | jsonl | csv | txt-blank (blank-line separated) |
    txt-lines (one sentence per line, grouped into pseudo-documents of
    ``group_size`` lines).
    """
    fmt = src["format"]
    path = Path(base_dir) / src["path"]
    fields = src.get("field", "text").split(",")
    if fmt == "parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=fields):
            cols = [batch.column(f).to_pylist() for f in fields]
            for parts in zip(*cols):
                yield "\n".join(str(p) for p in parts if p)
        return
    with open_text(path) as fh:
        if fmt == "jsonl":
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield "\n".join(str(rec.get(k, "")) for k in fields if rec.get(k))
        elif fmt == "csv":
            csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
            for rec in csv.DictReader(fh):
                yield "\n".join(str(rec.get(k) or "") for k in fields if rec.get(k))
        elif fmt == "txt-blank":
            buf: list[str] = []
            for line in fh:
                if line.strip():
                    buf.append(line.rstrip("\r\n"))
                elif buf:
                    yield "\n".join(buf)
                    buf = []
            if buf:
                yield "\n".join(buf)
        elif fmt == "txt-lines":
            n = int(src.get("group_size", 50))
            buf = []
            for line in fh:
                if line.strip():
                    buf.append(line.rstrip("\r\n"))
                if len(buf) >= n:
                    yield "\n".join(buf)
                    buf = []
            if buf:
                yield "\n".join(buf)
        else:
            raise ValueError(f"unknown format {fmt!r} for source {src['name']}")
