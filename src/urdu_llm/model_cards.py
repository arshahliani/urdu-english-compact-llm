"""Stage 5 - write (and optionally upload) Hugging Face model cards from the result files.

    python -m urdu_llm.model_cards               # write to outputs/model_cards/<suffix>/README.md
    python -m urdu_llm.model_cards --push        # ... and upload to the model repos

Numbers come from ``report/results`` so cards never drift from the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import REPO_ROOT, load_config
from .hub import repo_id
from .utils import get_logger

log = get_logger("urdu_llm.model_cards")
RES = REPO_ROOT / "report" / "results"
GITHUB = "https://github.com/arshahliani/urdu-english-compact-llm"


def _j(name: str) -> dict:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _eval_section() -> str:
    p = RES / "eval_summary.md"
    if not p.exists():
        return "Full evaluation (perplexity, Gemini LLM-as-a-judge, chrF++, language consistency): see the GitHub repository.\n"
    body = p.read_text(encoding="utf-8").split("\n", 1)[1]
    return body.replace("\n## ", "\n### ")


def _front(base: str, tags: list[str]) -> str:
    t = "\n".join(f"- {x}" for x in ["urdu", "bilingual", "qwen2", *tags])
    return (f"---\nlicense: apache-2.0\nlanguage:\n- ur\n- en\nbase_model: {base}\nlibrary_name: transformers\n"
            f"pipeline_tag: text-generation\ntags:\n{t}\n---\n")


USAGE = '''```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{rid}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
messages = [{{"role": "system", "content": "You are a helpful bilingual assistant. Reply in Urdu when the user writes in Urdu and in English when the user writes in English."}},
            {{"role": "user", "content": "پاکستان کا قومی شاعر کون ہے؟"}}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=256, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```
'''


def sft_card(cfg: dict, which: str) -> str:
    final = which == "cpt"
    rid = repo_id(cfg, "sft" if final else "sft-from-base")
    m, c = _j(f"sft_from_{which}_metrics.json"), _j(f"sft_from_{which}_calibration.json")
    base = repo_id(cfg, "cpt") if final else "Qwen/Qwen2.5-0.5B"
    title = ("Urdu–English compact assistant (Qwen2.5-0.5B → CPT → SFT)" if final
             else "Q2 baseline: Qwen2.5-0.5B → SFT (no Urdu continual pre-training)")
    intro = ("The **final model** of the project: Qwen2.5-0.5B continually pre-trained on ~60 M tokens of cleaned "
             "Urdu text with a 30 % English replay buffer, then instruction-tuned on 40 k bilingual ChatML "
             "conversations. It answers in Urdu when asked in Urdu and in English when asked in English."
             if final else
             "Research baseline for **Q2 (does CPT → SFT beat direct SFT?)**: identical SFT recipe and data as "
             f"[`{repo_id(cfg, 'sft')}`](https://huggingface.co/{repo_id(cfg, 'sft')}), but starting from the original "
             "Qwen2.5-0.5B instead of the Urdu CPT model. Use the final model for anything other than comparison.")
    rows = ""
    if m:
        rows = (f"| SFT validation loss (start → end) | {m['val_loss_before']:.3f} → **{m['val_loss']:.3f}** |\n"
                f"| Training | {m['steps']} steps, {m['examples_seen']:,} conversations ({m['epochs']} epochs), "
                f"{m['gpus']}× T4 {m['precision']}, {m['train_minutes']:.0f} min |\n")
    if c:
        rows += (f"| Stop accuracy before → after calibration | {100 * c['before']['stop_accuracy']:.0f} % → "
                 f"{100 * c['after']['stop_accuracy']:.1f} % |\n")
    return (_front(base, ["sft", "chatml", "lora-merged"]) + f"# {title}\n\n{intro}\n\n"
            f"Code, data pipeline and technical report: [{GITHUB}]({GITHUB}).\n\n"
            "## Usage\n\nThe tokenizer carries the ChatML template used in training; generation stops at "
            "`<|im_end|>`.\n\n" + USAGE.format(rid=rid) +
            "\n## Training\n\n"
            "* LoRA r = 64 / α = 128 on all linear layers (merged into these weights), TRL `SFTTrainer`, loss on "
            "assistant tokens only, LR 1e-4 cosine, 32 conversations per step, length-grouped batches.\n"
            "* Data: 40 k bilingual ChatML conversations (58 % Urdu answers; QA, summarisation, translation, "
            "general instructions).\n"
            "* **Stop-token calibration**: the base model's `<|im_start|>`/`<|im_end|>` embedding rows are untrained "
            "(identical to thousands of unused rows), so after LoRA SFT the model never stopped. A 200-step stage "
            "trained only those two rows (1,792 parameters).\n\n"
            f"| | |\n|---|---|\n{rows}\n## Evaluation\n\n{_eval_section()}\n"
            "## Limitations\n\nA 0.5 B-parameter model: it hallucinates facts, especially names, dates and numbers, "
            "and long Urdu answers can drift. Not for medical, legal or financial advice. The Urdu pre-training data "
            "is mostly news and Wikipedia text and carries their biases.\n")


def cpt_card(cfg: dict) -> str:
    m = _j("cpt_u70_metrics.json")
    rid = repo_id(cfg, "cpt")
    rows = ""
    if m:
        f, b = m.get("final", {}), m.get("before", {})
        for lang in ("urdu", "english"):
            if f"eval_{lang}_ppl" in b and f"val_{lang}_ppl" in f:
                rows += (f"| {lang.capitalize()} validation perplexity | {b[f'eval_{lang}_ppl']:.2f} | "
                         f"**{f[f'val_{lang}_ppl']:.2f}** |\n")
    table = f"| Metric | Qwen2.5-0.5B | after CPT |\n|---|---:|---:|\n{rows}" if rows else ""
    return (_front("Qwen/Qwen2.5-0.5B", ["continual-pretraining", "lora-merged"]) +
            "# Qwen2.5-0.5B + Urdu continual pre-training (70 % Urdu / 30 % English replay)\n\n"
            "A **base (not chat) model**: Qwen2.5-0.5B continually pre-trained with LoRA (r = 64, all linear layers) "
            "plus trainable embeddings on ~60 M tokens — cleaned Urdu Wikipedia, news, CC-100 and UFAL text mixed "
            "with a 30 % English replay buffer to limit forgetting. It is the starting point of the instruction "
            f"model [`{repo_id(cfg, 'sft')}`](https://huggingface.co/{repo_id(cfg, 'sft')}).\n\n"
            f"Code and report: [{GITHUB}]({GITHUB}).\n\n## Perplexity\n\n{table}\n"
            "The ablation over Urdu shares (50/70/90/100 %) is in the repository (research question Q1).\n\n"
            "## Usage\n\n```python\nfrom transformers import pipeline\n"
            f"pipe = pipeline(\"text-generation\", model=\"{rid}\")\n"
            "print(pipe(\"پاکستان کا دارالحکومت\", max_new_tokens=50)[0][\"generated_text\"])\n```\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cards = {"sft": sft_card(cfg, "cpt"), "sft-from-base": sft_card(cfg, "base"), "cpt": cpt_card(cfg)}
    out = Path(cfg["paths"]["output_dir"]) / "model_cards"
    for suffix, text in cards.items():
        d = out / suffix
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(text, encoding="utf-8")
        log.info("wrote %s", d / "README.md")
        if args.push:
            from huggingface_hub import HfApi

            HfApi().upload_file(path_or_fileobj=str(d / "README.md"), path_in_repo="README.md",
                                repo_id=repo_id(cfg, suffix), commit_message="model card")
            log.info("uploaded card -> https://huggingface.co/%s", repo_id(cfg, suffix))


if __name__ == "__main__":
    main()
