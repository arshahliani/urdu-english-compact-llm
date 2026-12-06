"""Build the English replay buffer (and English held-out set) by streaming from the Hub.

    python -m urdu_llm.data.build_english_replay --config configs/data/data.yaml

Each source (FineWeb-Edu sample-10BT, English Wikipedia) is sampled by random
parquet row groups (``hf_sample.iter_sampled_docs``, seeded), filtered (min length, must be English by script/stopword
check, exact + MinHash near-duplicate removal) and token-counted with the Qwen
tokenizer. Documents fill, in this order, the source's share of
  heldout (PPL evaluation, never trained on) -> val (CPT validation loss) -> train.
Nothing is downloaded beyond what is needed.

Outputs: english/{train,val,heldout}.jsonl, eval/english_heldout.jsonl,
         stats/english_replay_stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from ..config import load_config
from ..lang import EN, detect_language
from ..utils import get_logger, set_seed
from .hf_sample import iter_sampled_docs
from .minhash import MinHashDeduplicator

log = get_logger("build_english_replay")
SPLITS = ("heldout", "val", "train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/data.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["project"]["seed"]
    set_seed(seed)
    ecfg = cfg["english"]
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = data_dir / "english"
    for d in (out_dir, data_dir / "stats", data_dir / "eval"):
        d.mkdir(parents=True, exist_ok=True)

    from tqdm import tqdm
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    dedup = MinHashDeduplicator(seed=seed, **ecfg["minhash"])
    seen: set[bytes] = set()
    writers = {k: open(out_dir / f"{k}.jsonl", "w", encoding="utf-8") for k in SPLITS}
    stats: dict = {"sources": {}, "params": {k: v for k, v in ecfg.items() if k != "sources"}}
    t0 = time.time()

    for src in ecfg["sources"]:
        quota = {"heldout": ecfg["heldout_tokens"] * src["share"], "val": ecfg["val_tokens"] * src["share"],
                 "train": ecfg["train_tokens"] * src["share"]}
        filled = {k: {"docs": 0, "tokens": 0, "words": 0} for k in SPLITS}
        rejected = {"too_short": 0, "not_english": 0, "exact_duplicate": 0, "near_duplicate": 0}
        stream = iter_sampled_docs(src["hf_id"], src["hf_config"], src["field"], seed,
                                   docs_per_group=ecfg["docs_per_group"])
        split_idx, seen_docs = 0, 0
        bar = tqdm(total=int(sum(quota.values())), unit="tok", unit_scale=True, desc=src["name"])
        for text in stream:
            seen_docs += 1
            text = text.strip()
            n_words = len(text.split())
            if n_words < ecfg["min_words"]:
                rejected["too_short"] += 1
                continue
            if detect_language(text) != EN:
                rejected["not_english"] += 1
                continue
            digest = hashlib.md5(text.encode("utf-8")).digest()
            if digest in seen:
                rejected["exact_duplicate"] += 1
                continue
            seen.add(digest)
            if dedup.is_duplicate(text):
                rejected["near_duplicate"] += 1
                continue
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
            split = SPLITS[split_idx]
            rec = {"id": digest.hex()[:16], "source": src["name"], "text": text, "n_words": n_words,
                   "n_tokens": n_tok}
            writers[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
            f = filled[split]
            f["docs"] += 1
            f["tokens"] += n_tok
            f["words"] += n_words
            bar.update(n_tok)
            if f["tokens"] >= quota[split]:
                split_idx += 1
                if split_idx == len(SPLITS):
                    break
        bar.close()
        stats["sources"][src["name"]] = {"hf_id": src["hf_id"], "hf_config": src["hf_config"],
                                         "licence": src.get("licence"), "share": src["share"],
                                         "streamed_docs": seen_docs, "rejected": rejected, "splits": filled}
        log.info("%s: %s", src["name"], {k: v["tokens"] for k, v in filled.items()})

    for w in writers.values():
        w.close()
    shutil.copyfile(out_dir / "heldout.jsonl", data_dir / "eval" / "english_heldout.jsonl")
    stats["minutes"] = round((time.time() - t0) / 60, 1)
    with open(data_dir / "stats" / "english_replay_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    log.info("done in %.1f min", stats["minutes"])


if __name__ == "__main__":
    main()
