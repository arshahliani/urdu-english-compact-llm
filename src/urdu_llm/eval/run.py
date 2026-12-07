"""Stage 4a - perplexity and answer generation for every model under test (GPU).

    python -m urdu_llm.eval.run --config configs/eval/eval.yaml                       # all models
    python -m urdu_llm.eval.run --config configs/eval/eval.yaml --models qwen_base,sft_from_cpt --device cuda:1

Perplexity: sliding window (1,024 tokens, stride 512) over the held-out Urdu and
English sets built in Stage 1 - every scored token has at least 512 tokens of
context, and no token is scored twice.

Generation: the 60 bilingual evaluation prompts, rendered with OUR ChatML
template and bilingual system prompt for every model (the same instruction for
all), greedy decoding, stopping at ``<|im_end|>``, ``<|im_start|>`` or
``<|endoftext|>``.

Writes ``<results_dir>/ppl_<model>.json`` and ``<results_dir>/gen_<model>.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from ..chat import apply_template_to_tokenizer
from ..config import REPO_ROOT, load_config
from ..lang import detect_language
from ..utils import get_logger, read_jsonl

log = get_logger("urdu_llm.eval")
STOP_TOKENS = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]


def resolve_model(cfg: dict, spec: dict) -> str:
    if spec.get("hub_suffix"):
        from ..hub import repo_id

        return repo_id(cfg, spec["hub_suffix"])
    return spec["path"]


def load_model(path: str, device: str, native_template: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if not native_template:   # our ChatML template + bilingual system prompt (default for every model)
        apply_template_to_tokenizer(tok)
    tok.pad_token = "<|endoftext|>"
    # fp32 weights + fp16 autocast on T4 (as in training); bf16 where supported natively
    native_bf16 = device.startswith("cuda") and torch.cuda.get_device_capability(device)[0] >= 8
    dtype = torch.bfloat16 if native_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return model, tok


def autocast(device: str):
    import torch

    on_cuda = device.startswith("cuda")
    return torch.autocast("cuda" if on_cuda else "cpu", dtype=torch.float16, enabled=on_cuda and
                          torch.cuda.get_device_capability(device)[0] < 8)


def sliding_window_ppl(model, tok, path: str | Path, device: str, max_len: int, stride: int,
                       max_tokens: int, batch_size: int) -> dict:
    """Perplexity of the concatenated documents (EOS-separated), Hugging Face sliding-window recipe."""
    import torch

    ids: list[int] = []
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    for r in read_jsonl(path):
        ids += tok(r["text"], add_special_tokens=False)["input_ids"] + [eos]
        if len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    windows = []                       # (begin, end, n_new): score only tokens not scored before
    prev_end = 0
    for begin in range(0, len(ids), stride):
        end = min(begin + max_len, len(ids))
        windows.append((begin, end, end - prev_end))
        prev_end = end
        if end == len(ids):
            break
    nll, count = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        width = max(e - b for b, e, _ in chunk)
        inp = torch.full((len(chunk), width), eos, dtype=torch.long)
        lab = torch.full((len(chunk), width), -100, dtype=torch.long)
        for j, (b, e, n_new) in enumerate(chunk):
            seg = torch.tensor(ids[b:e])
            inp[j, :e - b] = seg
            lab[j, e - b - n_new:e - b] = seg[-n_new:]
        inp, lab = inp.to(device), lab.to(device)
        with torch.no_grad(), autocast(device):
            logits = model(input_ids=inp).logits
        logits = logits[:, :-1].float()
        target = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        nll += loss.item()
        count += int((target != -100).sum())
    return {"tokens": count, "nll_per_token": nll / count, "ppl": math.exp(nll / count)}


def generate_answers(model, tok, prompts: list[dict], device: str, gcfg: dict) -> list[dict]:
    import torch

    tok.padding_side = "left"
    stop_ids = [tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
    out = []
    bs = gcfg.get("batch_size", 8)
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                         add_generation_prompt=True) for p in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        t0 = time.time()
        with torch.no_grad(), autocast(device):
            gen = model.generate(**enc, max_new_tokens=gcfg["max_new_tokens"], do_sample=gcfg["do_sample"],
                                 repetition_penalty=gcfg.get("repetition_penalty", 1.0),
                                 eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        dt = time.time() - t0
        for p, row in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
            toks = row.tolist()
            n = next((k for k, t in enumerate(toks) if t in stop_ids), len(toks))
            answer = tok.decode(toks[:n], skip_special_tokens=True).strip()
            lang = detect_language(answer)
            out.append({**{k: p[k] for k in ("id", "task", "lang", "expected_lang", "prompt")},
                        "reference": p.get("reference"), "open": p.get("open", False), "answer": answer,
                        "answer_lang": lang, "language_ok": lang == p["expected_lang"],
                        "stopped": n < len(toks), "new_tokens": n, "batch_seconds": round(dt, 1)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "eval" / "eval.yaml"))
    ap.add_argument("--models", help="comma-separated subset of the config's models")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--limit", type=int, help="first N prompts only (smoke tests)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    import torch

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = args.models.split(",") if args.models else list(cfg["models"])
    prompts = list(read_jsonl(REPO_ROOT / cfg["generation"]["prompts"]))[: args.limit]
    pc = cfg["perplexity"]
    for name in names:
        spec = cfg["models"][name]
        path = resolve_model(cfg, spec)
        log.info("[%s] loading %s on %s", name, path, device)
        model, tok = load_model(path, device, spec.get("native_template", False))
        if not args.skip_ppl and spec.get("ppl", True):
            res = {"model": name, "path": path}
            for lang, ds in pc["datasets"].items():
                t0 = time.time()
                res[lang] = sliding_window_ppl(model, tok, ds, device, pc["max_seq_len"], pc["stride"],
                                               pc["max_tokens"], pc.get("batch_size", 2))
                log.info("[%s] %s perplexity %.3f over %s tokens (%.0f s)", name, lang, res[lang]["ppl"],
                         f"{res[lang]['tokens']:,}", time.time() - t0)
            (out_dir / f"ppl_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        if spec.get("generate") and not args.skip_gen:
            t0 = time.time()
            rows = generate_answers(model, tok, prompts, device, cfg["generation"])
            with open(out_dir / f"gen_{name}.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps({"model": name, **r}, ensure_ascii=False) + "\n")
            log.info("[%s] %d answers in %.0f s | language-consistent %.0f %% | stopped %.0f %%", name, len(rows),
                     time.time() - t0, 100 * sum(r["language_ok"] for r in rows) / len(rows),
                     100 * sum(r["stopped"] for r in rows) / len(rows))
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
