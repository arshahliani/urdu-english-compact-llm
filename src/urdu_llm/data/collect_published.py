"""Download the first N MB of a published Urdu corpus, decompressing on the fly.

Replaces A1's collect_cc100.py / collect_ufal.py, which stored the whole
compressed archive (CC-100 Urdu is ~0.9 GB xz, several GB of text). We only
need a few hundred MB, so the HTTP stream is decompressed incrementally and
the download stops once ``--max-mb`` of text has been written, at a line
boundary. An evidence JSON records URL, time, byte counts and SHA-256.

Examples:
    python -m urdu_llm.data.collect_published --name cc100_ur --max-mb 300 \
        --url https://data.statmt.org/cc-100/ur.txt.xz
    python -m urdu_llm.data.collect_published --name ufal_ur --max-mb 120 --url <LINDAT bitstream>
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import lzma
import os
import zlib

import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

PROJECT_UA = ("UrduEnglishCompactLLM/1.0 (student course project; "
              "https://github.com/arshahliani/urdu-english-compact-llm)")


def make_decompressor(url: str, first_bytes: bytes):
    """Return an object with .decompress(bytes) for xz / gzip / plain streams."""
    if url.endswith(".xz") or first_bytes.startswith(b"\xfd7zXZ"):
        return lzma.LZMADecompressor()
    if url.endswith(".gz") or first_bytes.startswith(b"\x1f\x8b"):
        return zlib.decompressobj(16 + zlib.MAX_WBITS)  # gzip container

    class _Plain:
        @staticmethod
        def decompress(b):
            return b

    return _Plain()


def stream_text(url: str, out_path: str, max_bytes: int, chunk: int = 1 << 20) -> dict:
    sha = hashlib.sha256()
    written = downloaded = 0
    pending = b""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with requests.get(url, stream=True, timeout=(30, 120), headers={"User-Agent": PROJECT_UA}) as r, \
            open(out_path, "wb") as fout:
        r.raise_for_status()
        dec = None
        bar = tqdm(total=max_bytes, unit="B", unit_scale=True, desc=os.path.basename(out_path)) if tqdm else None
        for raw in r.iter_content(chunk_size=chunk):
            if not raw:
                continue
            downloaded += len(raw)
            if dec is None:
                dec = make_decompressor(url, raw[:8])
            pending += dec.decompress(raw)
            cut = pending.rfind(b"\n")
            if cut < 0:
                continue
            block, pending = pending[: cut + 1], pending[cut + 1:]
            if written + len(block) > max_bytes:  # stop at the last full line under the cap
                block = block[: block.rfind(b"\n", 0, max_bytes - written) + 1]
                fout.write(block)
                sha.update(block)
                written += len(block)
                break
            fout.write(block)
            sha.update(block)
            written += len(block)
            if bar:
                bar.update(len(block))
        if bar:
            bar.close()
    return {"compressed_bytes_downloaded": downloaded, "text_bytes": written, "text_sha256": sha.hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--max-mb", type=float, default=300)
    ap.add_argument("--out-dir", default="data/raw")
    args = ap.parse_args()

    out = os.path.join(args.out_dir, f"{args.name}.txt")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    info = stream_text(args.url, out, int(args.max_mb * 2**20))
    evidence = {"name": args.name, "url": args.url, "fetched_utc": started,
                "max_mb": args.max_mb, "output": out, **info}
    with open(os.path.join(args.out_dir, f"{args.name}.evidence.json"), "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
