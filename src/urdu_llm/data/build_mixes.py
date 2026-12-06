"""Build the token-level Urdu/English CPT mixes.

    python -m urdu_llm.data.build_mixes --config configs/data/data.yaml

For a mix with ``tokens = T`` and ``urdu_ratio = r``:
  * Urdu tokens  U = r * T, split over sources by ``urdu.source_weights``
    (water-filling: if a source runs out, its deficit is re-distributed over
    the remaining sources in proportion to their weights);
  * English tokens E = T - U from the English replay pool.

Every source pool is shuffled ONCE with the project seed and every mix takes a
PREFIX of it. Hence the ablation mixes are nested - the Urdu documents of u50
are a subset of those of u70, u90, u100 - so Q1 compares data proportions,
not different random samples.

Outputs: mixes/<name>/train.jsonl ({"id","source","lang","text","n_tokens"},
         documents shuffled) and mixes/<name>/manifest.json.
Validation data is shared by all runs: urdu_clean/val.jsonl, english/val.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..config import load_config
from ..utils import get_logger

log = get_logger("build_mixes")


def water_fill(target: float, weights: dict[str, float], available: dict[str, int]) -> dict[str, float]:
    """Split ``target`` tokens over sources by weight, capped at availability."""
    quota = {s: 0.0 for s in weights}
    active = {s for s, w in weights.items() if w > 0 and available.get(s, 0) > 0}
    remaining = float(target)
    while remaining > 1e-6 and active:
        wsum = sum(weights[s] for s in active)
        capped = set()
        for s in active:
            share = remaining * weights[s] / wsum
            room = available[s] - quota[s]
            if share >= room:
                quota[s] += room
                capped.add(s)
            else:
                quota[s] += share
        remaining = target - sum(quota.values())
        if not capped:
            break
        active -= capped
    if target - sum(quota.values()) > 1:
        raise ValueError(f"not enough Urdu data: need {target:,.0f} tokens, have {sum(available.values()):,}")
    return quota


def load_pool(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def take_prefix(docs: list[dict], tokens: float) -> list[dict]:
    out, total = [], 0
    for d in docs:
        if total >= tokens:
            break
        out.append(d)
        total += d["n_tokens"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/data.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["project"]["seed"]
    data_dir = Path(cfg["paths"]["data_dir"])
    weights = cfg["urdu"]["source_weights"]

    urdu_by_src: dict[str, list[dict]] = defaultdict(list)
    for d in load_pool(data_dir / "urdu_clean" / "train.jsonl"):
        urdu_by_src[d["source"]].append(d)
    english = load_pool(data_dir / "english" / "train.jsonl")
    for name in sorted(urdu_by_src):
        random.Random(f"{seed}-{name}").shuffle(urdu_by_src[name])
    random.Random(f"{seed}-english").shuffle(english)
    available = {s: sum(d["n_tokens"] for d in docs) for s, docs in urdu_by_src.items()}
    eng_available = sum(d["n_tokens"] for d in english)
    log.info("available Urdu tokens: %s | English: %s", available, f"{eng_available:,}")

    summary = {}
    for name, mix in cfg["mixes"].items():
        total, ratio = mix["tokens"], mix["urdu_ratio"]
        u_target, e_target = total * ratio, total * (1 - ratio)
        if e_target > eng_available * 1.001:
            raise ValueError(f"{name}: need {e_target:,.0f} English tokens, have {eng_available:,}")
        quota = water_fill(u_target, weights, available)
        docs = []
        for src, q in quota.items():
            docs += [{**d, "lang": "ur"} for d in take_prefix(urdu_by_src.get(src, []), q)]
        docs += [{**d, "lang": "en"} for d in take_prefix(english, e_target)]
        random.Random(f"{seed}-mix-{name}").shuffle(docs)

        out = data_dir / "mixes" / name
        out.mkdir(parents=True, exist_ok=True)
        by_src: dict[str, dict] = defaultdict(lambda: {"docs": 0, "tokens": 0})
        with open(out / "train.jsonl", "w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps({k: d[k] for k in ("id", "source", "lang", "text", "n_tokens")},
                                    ensure_ascii=False) + "\n")
                by_src[d["source"]]["docs"] += 1
                by_src[d["source"]]["tokens"] += d["n_tokens"]
        ur_tok = sum(d["n_tokens"] for d in docs if d["lang"] == "ur")
        en_tok = sum(d["n_tokens"] for d in docs if d["lang"] == "en")
        manifest = {"name": name, "target_tokens": total, "target_urdu_ratio": ratio,
                    "urdu_tokens": ur_tok, "english_tokens": en_tok, "total_tokens": ur_tok + en_tok,
                    "actual_urdu_ratio": round(ur_tok / max(1, ur_tok + en_tok), 4), "docs": len(docs),
                    "urdu_quota_by_source": {k: round(v) for k, v in quota.items()},
                    "by_source": dict(by_src), "seed": seed,
                    "val_files": ["urdu_clean/val.jsonl", "english/val.jsonl"]}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summary[name] = {k: manifest[k] for k in ("total_tokens", "actual_urdu_ratio", "docs")}
        log.info("%-9s %s", name, summary[name])
    (data_dir / "stats").mkdir(exist_ok=True)
    (data_dir / "stats" / "mixes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
