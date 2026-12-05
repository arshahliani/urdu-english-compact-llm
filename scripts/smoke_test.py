#!/usr/bin/env python
"""Environment smoke test (CPU, ~1 min): run before any stage, locally or on Kaggle.

Checks
  1. every config in configs/ loads and resolves;
  2. the Qwen2.5-0.5B tokenizer + model config download from the Hub;
  3. our ChatML template renders identically through transformers and through
     urdu_llm.chat.format_chatml, and the assistant-token mask covers exactly
     the assistant replies (needed for assistant-only SFT loss);
  4. tokenizer fertility (tokens per word) on Urdu vs English - the baseline
     inefficiency that motivates continual pre-training.

Usage:  python scripts/smoke_test.py [--out outputs/smoke_test.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from urdu_llm.chat import apply_template_to_tokenizer, format_chatml  # noqa: E402
from urdu_llm.config import REPO_ROOT, load_config  # noqa: E402
from urdu_llm.lang import detect_language  # noqa: E402
from urdu_llm.utils import environment_info, get_logger  # noqa: E402

log = get_logger("smoke_test")

# Short original samples (not from any eval set) for a fertility sanity check.
SAMPLES = {
    "ur": (
        "پاکستان ایک خوبصورت ملک ہے جس کے شمال میں بلند پہاڑ اور جنوب میں سمندر ہے۔ "
        "یہاں کے لوگ مہمان نواز ہیں اور مختلف زبانیں بولتے ہیں، لیکن اردو قومی زبان ہے۔ "
        "تعلیم اور صحت کے شعبوں میں بہتری کے لیے حکومت نے کئی نئے منصوبے شروع کیے ہیں۔"
    ),
    "en": (
        "Pakistan is a beautiful country with high mountains in the north and the sea in the south. "
        "Its people are hospitable and speak many languages, but Urdu is the national language. "
        "The government has started several new projects to improve education and health."
    ),
}

CONVERSATION = [
    {"role": "user", "content": "اردو کا ایک مشہور شاعر بتائیں۔"},
    {"role": "assistant", "content": "علامہ محمد اقبال اردو کے مشہور شاعر ہیں۔"},
    {"role": "user", "content": "Translate to English: شکریہ"},
    {"role": "assistant", "content": "Thank you."},
]


def check_configs() -> list[str]:
    names = []
    for path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        cfg = load_config(path)
        assert "${" not in repr(cfg), f"unresolved reference in {path}"
        names.append(str(path.relative_to(REPO_ROOT)).replace("\\", "/"))
    log.info("configs OK: %d files", len(names))
    return names


def check_tokenizer(model_id: str) -> dict:
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    mcfg = AutoConfig.from_pretrained(model_id)
    apply_template_to_tokenizer(tok)

    # (3a) template equality
    for gen in (False, True):
        msgs = CONVERSATION if not gen else CONVERSATION[:3]
        hf = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)
        ours = format_chatml(msgs, add_generation_prompt=gen)
        assert hf == ours, f"template mismatch (add_generation_prompt={gen})"

    # (3b) assistant mask == tokens of the assistant replies (+ their <|im_end|>)
    enc = tok.apply_chat_template(
        CONVERSATION, tokenize=True, return_dict=True, return_assistant_tokens_mask=True
    )
    ids, mask = enc["input_ids"], enc["assistant_masks"]
    trained = tok.decode([i for i, m in zip(ids, mask) if m])
    expected = "".join(m["content"] + "<|im_end|>" for m in CONVERSATION if m["role"] == "assistant")
    assert trained == expected, f"assistant mask wrong: {trained!r}"
    log.info("%s: ChatML template + assistant mask OK", model_id)

    # (4) fertility
    fertility = {}
    for lang, text in SAMPLES.items():
        assert detect_language(text) == lang
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        n_words = len(text.split())
        fertility[lang] = {"tokens": n_tok, "words": n_words, "tokens_per_word": round(n_tok / n_words, 3)}
    log.info("fertility: %s", fertility)

    return {
        "model_id": model_id,
        "vocab_size_tokenizer": len(tok),
        "vocab_size_model": mcfg.vocab_size,
        "tie_word_embeddings": mcfg.tie_word_embeddings,
        "hidden_size": mcfg.hidden_size,
        "num_layers": mcfg.num_hidden_layers,
        "max_position_embeddings": mcfg.max_position_embeddings,
        "eos_token": tok.eos_token,
        "pad_token": tok.pad_token,
        "fertility": fertility,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/smoke_test.json")
    args = ap.parse_args()

    base = load_config("configs/base.yaml")
    report = {"environment": environment_info(), "configs": check_configs(), "models": []}
    for model_id in (base["model"]["base_id"], base["model"]["instruct_id"]):
        report["models"].append(check_tokenizer(model_id))

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("all checks passed -> %s", out)


if __name__ == "__main__":
    main()
