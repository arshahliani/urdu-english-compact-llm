"""Reproducible random sampling of rows from large parquet datasets on the Hub.

Instead of streaming a dataset front-to-back (slow and fragile on a home
connection: ``datasets`` streaming repeatedly stalled on FineWeb-Edu and
SmolTalk), we pick random *row groups* (~1,000 rows each) from random parquet
files of the dataset, read only those through ``HfFileSystem`` (HTTP range
requests), and take at most ``rows_per_group`` shuffled rows from each one.
This gives a diverse sample spread over the whole dataset, downloads only what
is used, and the same seed always yields the same sample.
"""
from __future__ import annotations

import random
from typing import Iterator, Sequence


def _find_parquet(fs, root: str, subdirs: Sequence[str], must_contain: str) -> list[str]:
    for sub in subdirs:
        path = f"{root}/{sub}"
        if fs.exists(path):
            files = sorted(p for p in fs.find(path) if p.endswith(".parquet") and must_contain in p.rsplit("/", 1)[-1])
            if files:
                return files
    raise FileNotFoundError(f"no parquet files under {root} in {list(subdirs)}")


def iter_sampled_rows(hf_id: str, subdirs: Sequence[str], columns: Sequence[str], seed: int,
                      rows_per_group: int | None = 250, must_contain: str = "", max_groups: int = 100_000
                      ) -> Iterator[dict]:
    """Yield dict rows (only ``columns``) from random row groups of ``hf_id``'s parquet files."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = _find_parquet(fs, f"datasets/{hf_id}", subdirs, must_contain)
    rng = random.Random(f"{seed}-{hf_id}-{'/'.join(subdirs)}")
    n_groups: dict[str, int] = {}
    used: set[tuple[str, int]] = set()
    for _ in range(max_groups):
        # stop once every row group of every file has been read
        if len(n_groups) == len(files) and len(used) >= sum(n_groups.values()):
            return
        path = rng.choice(files)
        if path in n_groups:
            free = [g for g in range(n_groups[path]) if (path, g) not in used]
            if not free:
                continue
            g = rng.choice(free)
        else:
            g = None
        with fs.open(path, "rb", block_size=4 << 20) as fh:
            pf = pq.ParquetFile(fh)
            n_groups.setdefault(path, pf.metadata.num_row_groups)
            if g is None:
                free = [i for i in range(n_groups[path]) if (path, i) not in used]
                g = rng.choice(free)
            used.add((path, g))
            rows = pf.read_row_group(g, columns=list(columns)).to_pylist()
        rng.shuffle(rows)
        yield from (rows if rows_per_group is None else rows[:rows_per_group])


def iter_sampled_docs(hf_id: str, hf_config: str, field: str, seed: int, docs_per_group: int = 250) -> Iterator[str]:
    """Text-only convenience wrapper; handles the <config>/ and sample/<size>/ layouts."""
    subdirs = [hf_config, hf_config.replace("-", "/"), f"sample/{hf_config.split('-')[-1]}"]
    for row in iter_sampled_rows(hf_id, subdirs, [field], seed, docs_per_group):
        if row[field]:
            yield row[field]
