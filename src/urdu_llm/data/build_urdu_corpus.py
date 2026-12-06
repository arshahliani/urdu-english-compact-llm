"""Build the cleaned, deduplicated Urdu CPT corpus from the raw sources.

    python -m urdu_llm.data.build_urdu_corpus --config configs/data/data.yaml

Pipeline (every step's removals are counted, per source, for the report):

  pass 1 (per document, streaming)
    1  extract text        strip HTML / wiki markup / URLs / e-mails / menu lines
    2  repair Unicode      fix mojibake lines; drop unrepairable ones
    3  normalise           A1 normaliser (letter variants, digits, invisibles, NFC)
    4  line language       keep lines that are mostly Urdu script (A1 filter)
    5  exact duplicates    MD5 of the normalised document
  between passes
       boilerplate lines   lines that occur in >= N different documents
  pass 2
    6  boilerplate         remove those lines
    7  quality filters     length, word length, symbols, repetition, language
    8  near duplicates     MinHash-LSH, Jaccard >= 0.8 on word 5-grams
    9  split               MD5(text) -> held-out (PPL eval) / val (CPT loss) / train

Outputs (under paths.data_dir):
  urdu_clean/{train,val,heldout}.jsonl   {"id","source","text","n_words","n_tokens"}
  eval/urdu_heldout.jsonl                copy of the held-out split (never trained on)
  stats/urdu_corpus_stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..config import load_config
from ..utils import get_logger, set_seed
from .minhash import MinHashDeduplicator
from .normalize import normalize
from .sources import iter_documents
from .textclean import (QualityConfig, detokenize, fix_mojibake, quality_check, strip_markup,
                        strip_site_suffixes, urdu_line_ok)

log = get_logger("build_urdu_corpus")

STEPS = ["1_extract_text", "2_repair_unicode", "3_normalize", "4_line_language",
         "5_exact_duplicates", "6_boilerplate_lines", "7_quality", "8_near_duplicates"]
MAX_BOILERPLATE_LINE_CHARS = 300


def blen(s: str) -> int:
    return len(s.encode("utf-8"))


def _line_key(line: str) -> int:
    return int.from_bytes(hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest(), "little")


def clean_document(raw: str, min_ratio: float, removed: dict, detok: bool = False) -> str:
    """Steps 1-4 for one document; ``removed[step]`` accumulates bytes removed."""
    b0 = blen(raw)
    t1 = strip_site_suffixes(strip_markup(raw))
    b1 = blen(t1)
    removed["1_extract_text"] += b0 - b1
    lines = []
    for ln in t1.split("\n"):
        fixed = fix_mojibake(ln)
        if fixed is not None:
            lines.append(fixed)
    t2 = "\n".join(lines)
    b2 = blen(t2)
    removed["2_repair_unicode"] += b1 - b2
    t3 = normalize(t2)
    if detok:
        t3 = detokenize(t3)
    b3 = blen(t3)
    removed["3_normalize"] += b2 - b3
    t4 = "\n".join(ln for ln in t3.split("\n") if urdu_line_ok(ln, min_ratio))
    removed["4_line_language"] += b3 - blen(t4)
    return t4


def split_of(text: str, heldout_pm: int, val_pm: int) -> str:
    h = int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:4], "little") % 1000
    if h < heldout_pm:
        return "heldout"
    if h < heldout_pm + val_pm:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/data.yaml")
    ap.add_argument("--max-docs-per-source", type=int, default=0, help="debug: cap raw documents")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    set_seed(cfg["project"]["seed"])
    ucfg = cfg["urdu"]
    data_dir = Path(cfg["paths"]["data_dir"])
    work = data_dir / "work"
    out_dir = data_dir / "urdu_clean"
    for d in (work, out_dir, data_dir / "stats", data_dir / "eval"):
        d.mkdir(parents=True, exist_ok=True)

    from tqdm import tqdm
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    clean_cfg = ucfg["cleaning"]
    qcfg = QualityConfig.from_dict(clean_cfg["quality"])
    t0 = time.time()

    # per-source statistics
    stats = {s["name"]: {"raw_docs": 0, "raw_bytes": 0, "removed_bytes": Counter(), "removed_docs": Counter(),
                         "quality_fail": Counter(), "final": {k: {"docs": 0, "words": 0, "tokens": 0, "bytes": 0}
                                                               for k in ("train", "val", "heldout")}}
             for s in ucfg["sources"]}

    # ------------------------------------------------------------------ pass 1
    seen = set()
    line_counts: Counter = Counter()
    stage1 = work / "urdu_stage1.jsonl"
    with open(stage1, "w", encoding="utf-8") as out:
        for src in ucfg["sources"]:
            path = data_dir / src["path"]
            if not path.exists():
                log.warning("source %s missing (%s) - skipped", src["name"], path)
                continue
            st = stats[src["name"]]
            for i, raw in enumerate(tqdm(iter_documents(src, data_dir), desc=f"pass1 {src['name']}", unit="doc")):
                if args.max_docs_per_source and i >= args.max_docs_per_source:
                    break
                st["raw_docs"] += 1
                st["raw_bytes"] += blen(raw)
                text = clean_document(raw, clean_cfg["min_urdu_line_ratio"], st["removed_bytes"],
                                      detok=bool(src.get("detokenize")))
                if not text:
                    st["removed_docs"]["4_line_language"] += 1
                    continue
                digest = hashlib.md5(text.encode("utf-8")).digest()
                if digest in seen:
                    st["removed_docs"]["5_exact_duplicates"] += 1
                    st["removed_bytes"]["5_exact_duplicates"] += blen(text)
                    continue
                seen.add(digest)
                line_counts.update({_line_key(ln) for ln in text.split("\n")
                                    if len(ln) <= MAX_BOILERPLATE_LINE_CHARS})
                out.write(json.dumps({"s": src["name"], "t": text}, ensure_ascii=False) + "\n")
    del seen
    min_docs = clean_cfg["boilerplate_min_docs"]
    boiler = {k for k, c in line_counts.items() if c >= min_docs} if min_docs else set()
    del line_counts
    log.info("pass 1 done in %.1f min; %d boilerplate line types", (time.time() - t0) / 60, len(boiler))

    # ------------------------------------------------------------------ pass 2
    dedup = MinHashDeduplicator(seed=cfg["project"]["seed"], **clean_cfg["minhash"])
    sp = ucfg["split"]
    writers = {k: open(out_dir / f"{k}.jsonl", "w", encoding="utf-8") for k in ("train", "val", "heldout")}
    pending: list[dict] = []

    def flush():
        if not pending:
            return
        lens = [len(x) for x in tok([p["text"] for p in pending], add_special_tokens=False)["input_ids"]]
        for rec, n_tok in zip(pending, lens):
            rec["n_tokens"] = n_tok
            split = rec.pop("_split")
            f = stats[rec["source"]]["final"][split]
            f["docs"] += 1
            f["words"] += rec["n_words"]
            f["tokens"] += n_tok
            f["bytes"] += blen(rec["text"])
            writers[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
        pending.clear()

    with open(stage1, encoding="utf-8") as fh:
        for line in tqdm(fh, desc="pass2", unit="doc"):
            rec = json.loads(line)
            name, text = rec["s"], rec["t"]
            st = stats[name]
            before = blen(text)
            if boiler:
                text = "\n".join(ln for ln in text.split("\n") if _line_key(ln) not in boiler)
            st["removed_bytes"]["6_boilerplate_lines"] += before - blen(text)
            reason = quality_check(text, qcfg)
            if reason:
                st["quality_fail"][reason] += 1
                st["removed_docs"]["7_quality"] += 1
                st["removed_bytes"]["7_quality"] += blen(text)
                continue
            if dedup.is_duplicate(text):
                st["removed_docs"]["8_near_duplicates"] += 1
                st["removed_bytes"]["8_near_duplicates"] += blen(text)
                continue
            pending.append({"id": hashlib.md5(text.encode("utf-8")).hexdigest()[:16], "source": name,
                            "text": text, "n_words": len(text.split()),
                            "_split": split_of(text, sp["heldout_per_mille"], sp["val_per_mille"])})
            if len(pending) >= 512:
                flush()
    flush()
    for w in writers.values():
        w.close()
    stage1.unlink()
    shutil.copyfile(out_dir / "heldout.jsonl", data_dir / "eval" / "urdu_heldout.jsonl")

    # ------------------------------------------------------------------ stats
    totals = defaultdict(lambda: {"docs": 0, "words": 0, "tokens": 0, "bytes": 0})
    for st in stats.values():
        for split, f in st["final"].items():
            for k, v in f.items():
                totals[split][k] += v
    result = {
        "pipeline_steps": STEPS,
        "params": {"cleaning": clean_cfg, "split": sp, "tokenizer": cfg["tokenizer"]},
        "sources": {n: {**{k: v for k, v in st.items() if k not in ("removed_bytes", "removed_docs", "quality_fail")},
                        "removed_bytes": dict(st["removed_bytes"]), "removed_docs": dict(st["removed_docs"]),
                        "quality_fail": dict(st["quality_fail"])} for n, st in stats.items()},
        "totals": dict(totals),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    with open(data_dir / "stats" / "urdu_corpus_stats.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    for split, t in totals.items():
        log.info("%-8s docs=%9d words=%12d tokens=%12d MB=%8.1f", split, t["docs"], t["words"], t["tokens"],
                 t["bytes"] / 2**20)
    log.info("done in %.1f min", result["minutes"])


if __name__ == "__main__":
    main()
