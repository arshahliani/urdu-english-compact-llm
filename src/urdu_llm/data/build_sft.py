"""Build the bilingual (Urdu + English) SFT dataset in ChatML message format.

    python -m urdu_llm.data.build_sft --config configs/data/data.yaml

Sources (see configs/data/data.yaml for caps and licences)
  urdu_instruct  large-traversaal/urdu-instruct   QA, generation, reasoning, translation (both
                                                  directions), classification, sentiment, safety
  aya_urdu       CohereLabs/aya_dataset (Urdu)    human-written Urdu prompts/answers
  ursum          mahwizzzz/ursum                  Urdu news summarisation (BBC Urdu)
  smoltalk       HuggingFaceTB/smoltalk subsets   English chat, summarisation, rewriting

Quality / consistency rules applied to every example
  * expected response language = language of the instruction (quoted text ignored);
    for translation = the requested target language;
  * the response must actually be in that language (``lang.detect_language``) -
    teaches "Urdu in -> Urdu out, English in -> English out";
  * Urdu reasoning answers: English labels "Reasoning:/Answer:" -> "وضاحت:/جواب:";
  * conversation <= ``sft.max_tokens`` Qwen tokens with our ChatML template;
  * exact-duplicate prompts removed; 8-gram decontamination against the eval prompts.

Outputs: sft/{train,val}.jsonl  {"id","source","task","lang","expected_lang","messages"}
         stats/sft_stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..chat import apply_template_to_tokenizer, validate_messages
from ..config import REPO_ROOT, load_config
from ..lang import (EN, UR, detect_language, instruction_language, strip_quoted,
                    translation_target)
from ..utils import get_logger, set_seed
from .decontaminate import Decontaminator
from .normalize import normalize

log = get_logger("build_sft")

URSUM_TEMPLATES = [
    "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\n{article}",
    "اس مضمون کا ایک دو جملوں میں خلاصہ بیان کریں۔\n\n{article}",
    "نیچے دی گئی تحریر پڑھ کر اس کا خلاصہ اردو میں لکھیں:\n\n{article}",
    "{article}\n\nاوپر دی گئی خبر کا خلاصہ کیا ہے؟",
    "مندرجہ ذیل متن کے اہم نکات مختصراً بیان کریں:\n\n{article}",
]


def _norm_ur(text: str) -> str:
    """Apply the A1 normaliser to Urdu text (same conventions as the CPT corpus)."""
    return normalize(text) if detect_language(text) in (UR, "mixed") else text.strip()


def response_language_ok(response: str, expected: str) -> bool:
    lang = detect_language(response)
    if lang == expected:
        return True
    # answers that quote the source sentence are judged without the quote
    return detect_language(strip_quoted(response)) == expected


def make_example(source, task, user, assistant, expected):
    return {"source": source, "task": task, "lang": instruction_language(user), "expected_lang": expected,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


# ----------------------------------------------------------------------------- sources
def load_urdu_instruct(scfg, rng, rejected):
    from datasets import load_dataset

    ds = load_dataset(scfg["hf_id"], split="train")
    by_cat = defaultdict(list)
    for row in ds:
        by_cat[row["category"]].append(row)
    out = []
    for cat, cap in scfg["category_caps"].items():
        rows = by_cat.get(cat, [])
        rng.shuffle(rows)
        kept = 0
        for row in rows:
            if kept >= cap:
                break
            ins, resp = row["instruction"].strip(), row["output"].strip()
            if not ins or not resp:
                rejected["empty"] += 1
                continue
            if cat == "translation":
                expected = translation_target(ins) or detect_language(resp)
            else:
                expected = instruction_language(ins)
            if expected not in (UR, EN):
                rejected["instruction_language_unclear"] += 1
                continue
            if cat == "reasoning" and expected == UR:
                resp = re.sub(r"^\s*Reasoning\s*:", "وضاحت:", resp, flags=re.M)
                resp = re.sub(r"^\s*Answer\s*:", "جواب:", resp, flags=re.M)
            if not response_language_ok(resp, expected):
                rejected["response_language_mismatch"] += 1
                continue
            out.append(make_example("urdu_instruct", cat, _norm_ur(ins), _norm_ur(resp), expected))
            kept += 1
    return out


def load_aya_urdu(scfg, rng, rejected):
    from datasets import load_dataset

    ds = load_dataset(scfg["hf_id"], split="train").filter(lambda r: r["language"] == scfg["language"])
    rows = list(ds)
    rng.shuffle(rows)
    out = []
    for row in rows[: scfg.get("cap") or len(rows)]:
        ins, resp = row["inputs"].strip(), row["targets"].strip()
        expected = instruction_language(ins)
        if expected != UR or not response_language_ok(resp, UR):
            rejected["response_language_mismatch"] += 1
            continue
        out.append(make_example("aya_urdu", "open_qa", _norm_ur(ins), _norm_ur(resp), UR))
    return out


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    end = cut.rfind("۔")
    return cut[: end + 1] if end > len(cut) // 2 else cut


def load_ursum(scfg, rng, rejected, fits):
    from datasets import load_dataset

    ds = load_dataset(scfg["hf_id"], split="train")
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    out = []
    for i in idx:
        if len(out) >= scfg["cap"]:
            break
        row = ds[i]
        article = _truncate_words(normalize(row["text"] or ""), scfg["max_article_words"])
        summary = normalize(row["summary"] or "")
        if len(article.split()) < 60 or len(summary.split()) < 8:
            rejected["too_short"] += 1
            continue
        prompt = rng.choice(URSUM_TEMPLATES).format(article=article)
        ex = make_example("ursum", "summarization", prompt, summary, UR)
        if not fits(ex["messages"]):
            rejected["too_long"] += 1
            continue
        out.append(ex)
    return out


def _cached_rows(cache: Path, fresh_rows):
    """Replay rows from ``cache`` if it exists, else stream ``fresh_rows`` and record them.

    Sampled Hub rows are written as they are consumed, so a rerun (or a run after
    a dropped connection) reads exactly the same rows from disk.
    """
    if cache.exists():
        with open(cache, encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)
        return
    tmp = cache.with_suffix(".partial")
    cache.parent.mkdir(parents=True, exist_ok=True)
    completed = False
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for row in fresh_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                yield row
        completed = True
    except GeneratorExit:  # consumer reached its cap and closed us: the prefix read so far is the sample
        completed = True
        raise
    finally:
        if completed:
            tmp.replace(cache)  # only a complete (or deliberately capped) read becomes the cache


def load_smoltalk(scfg, rng, rejected, seed, fits, cache_dir: Path):
    from .hf_sample import iter_sampled_rows

    out = []
    for subset, cap in scfg["subset_caps"].items():
        cols = ["messages"] + (["quality"] if subset == "smol-magpie-ultra" else [])
        # small subsets are taken whole; large ones are sampled across many row groups
        per_group = None if subset in scfg.get("take_all_rows", []) else 200
        fresh = iter_sampled_rows(scfg["hf_id"], [f"data/{subset}"], cols, seed, rows_per_group=per_group,
                                  must_contain="train-")
        rows = _cached_rows(cache_dir / f"{subset}.seed{seed}.jsonl", fresh)
        kept = 0
        for row in rows:
            if kept >= cap:
                rows.close()  # finalises the cache file
                break
            if row.get("quality") not in (None, "good", "excellent"):
                rejected["low_quality"] += 1
                continue
            msgs = [{"role": m["role"], "content": m["content"].strip()} for m in row["messages"]]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                rejected["malformed"] += 1
                continue
            if any(detect_language(m["content"]) == UR for m in msgs):
                rejected["unexpected_urdu"] += 1
                continue
            if not fits(msgs):
                rejected["too_long"] += 1
                continue
            task = {"smol-summarize": "summarization", "smol-rewrite": "rewriting",
                    "everyday-conversations": "chat"}.get(subset, "general")
            out.append({"source": f"smoltalk/{subset}", "task": task, "lang": EN, "expected_lang": EN,
                        "messages": msgs})
            kept += 1
        log.info("smoltalk/%s: %d examples", subset, kept)
    return out


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/data.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["project"]["seed"]
    set_seed(seed)
    scfg = cfg["sft"]
    data_dir = Path(cfg["paths"]["data_dir"])
    (data_dir / "sft").mkdir(parents=True, exist_ok=True)
    (data_dir / "stats").mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    apply_template_to_tokenizer(tok)
    decon = Decontaminator.from_eval_prompts(REPO_ROOT / cfg["eval_prompts"])

    def n_tokens(messages) -> int:
        # transformers >= 5 returns a dict from apply_chat_template(tokenize=True)
        return len(tok.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"])

    def fits(messages) -> bool:
        try:
            return n_tokens(validate_messages(messages)) <= scfg["max_tokens"]
        except ValueError:
            return False

    rejected = Counter()
    src = scfg["sources"]
    examples = []
    examples += load_urdu_instruct(src["urdu_instruct"], random.Random(f"{seed}-ui"), rejected)
    examples += load_aya_urdu(src["aya_urdu"], random.Random(f"{seed}-aya"), rejected)
    examples += load_ursum(src["ursum"], random.Random(f"{seed}-ursum"), rejected, fits)
    examples += load_smoltalk(src["smoltalk"], random.Random(f"{seed}-st"), rejected, seed, fits,
                              data_dir / "raw" / "smoltalk")
    log.info("loaded %d candidate examples", len(examples))

    seen, final = set(), []
    for ex in examples:
        try:
            ex["messages"] = validate_messages(ex["messages"])
        except ValueError:
            rejected["invalid_messages"] += 1
            continue
        # dedup on ALL user turns: many chats share an opening such as "Hi"
        users = "\n".join(m["content"] for m in ex["messages"] if m["role"] == "user")
        key = hashlib.md5(" ".join(users.split()).encode("utf-8")).hexdigest()
        if key in seen:
            rejected["duplicate_prompt"] += 1
            continue
        seen.add(key)
        if any(decon.is_contaminated(m["content"]) for m in ex["messages"]):
            rejected["eval_contamination"] += 1
            continue
        n_tok = n_tokens(ex["messages"])
        if n_tok > scfg["max_tokens"]:
            rejected["too_long"] += 1
            continue
        ex["n_tokens"] = n_tok
        ex["id"] = key[:16]
        final.append(ex)

    rng = random.Random(f"{seed}-sft-split")
    rng.shuffle(final)
    n_val = int(len(final) * scfg["val_fraction"])
    splits = {"val": final[:n_val], "train": final[n_val:]}
    for name, rows in splits.items():
        with open(data_dir / "sft" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for ex in rows:
                fh.write(json.dumps({k: ex[k] for k in ("id", "source", "task", "lang", "expected_lang",
                                                        "n_tokens", "messages")}, ensure_ascii=False) + "\n")

    def summarize(rows):
        return {"examples": len(rows), "tokens": sum(r["n_tokens"] for r in rows),
                "by_source": dict(Counter(r["source"] for r in rows)),
                "by_task": dict(Counter(r["task"] for r in rows)),
                "by_expected_lang": dict(Counter(r["expected_lang"] for r in rows)),
                "by_prompt_lang": dict(Counter(r["lang"] for r in rows))}

    stats = {"train": summarize(splits["train"]), "val": summarize(splits["val"]),
             "rejected": dict(rejected), "max_tokens": scfg["max_tokens"],
             "licences": {k: v.get("licence") for k, v in src.items()}}
    (data_dir / "stats" / "sft_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("train=%d val=%d rejected=%s", len(splits["train"]), len(splits["val"]), dict(rejected))


if __name__ == "__main__":
    main()
