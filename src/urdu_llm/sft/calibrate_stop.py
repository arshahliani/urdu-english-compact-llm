"""Stage 3b - stop-token calibration of an SFT model.

    torchrun --nproc_per_node 2 -m urdu_llm.sft.calibrate_stop --config configs/sft/sft_from_cpt.yaml

Why this stage exists
---------------------
Qwen2.5-0.5B *base* never saw the ChatML control tokens during pre-training: the
embedding row of ``<|im_end|>`` is bit-identical (cosine 1.000, same norm) to the
rows of ~5,000 other never-trained tokens. The embedding matrix is tied to the
output layer and was frozen during LoRA SFT, so at the end of an answer the model
assigns ``<|im_end|>`` exactly the same logit as thousands of junk tokens - it
cannot win the argmax and generation does not stop (one of the junk tokens is
emitted and the model rambles on).

Fix: starting from the merged SFT model, train ONLY the two embedding rows of
``<|im_start|>`` and ``<|im_end|>`` (shared with the output layer; 2 x 896
parameters) on SFT data with the same assistant-only loss. Everything else stays
frozen, so the model's answers are unchanged - it only learns to stop. Both Q2
models receive the identical calibration.

Reported: *stop accuracy* = share of assistant-turn ends where the model's top-1
prediction is ``<|im_end|>``, before and after, on held-out SFT validation data;
plus greedy sample answers with their stop / language status.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from ..chat import EOS_TOKEN
from ..config import load_config
from ..cpt.train import is_main_process, training_arguments, world_size
from ..utils import get_logger, read_jsonl, resolve_precision, set_seed
from .train import generate_samples, length_grouped_order, load_tokenizer, pick_sample_prompts

log = get_logger("urdu_llm.sft.calibrate")
SPECIAL = ["<|im_start|>", "<|im_end|>"]


def resolve_sft_model(cfg: dict) -> str:
    local = Path(cfg["paths"]["output_dir"]) / cfg["run_name"] / "merged"
    if (local / "config.json").exists():
        return str(local)
    from ..hub import repo_id

    return repo_id(cfg, cfg["hub_push"]["merged_suffix"])


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    enc = tok.apply_chat_template(messages, tokenize=True, return_dict=True, return_assistant_tokens_mask=True)
    ids, mask = enc["input_ids"], enc["assistant_masks"]
    if len(ids) > max_len or 1 not in mask:
        return None
    return {"input_ids": ids, "labels": [t if m else -100 for t, m in zip(ids, mask)]}


def collate(pad_id: int):
    import torch

    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    return fn


def stop_accuracy(model, examples: list[dict], im_end: int) -> dict:
    """Top-1 == <|im_end|> at every position whose label is <|im_end|> (end of an assistant turn)."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    hit = tot = 0
    ranks = []
    for ex in examples:
        ids = torch.tensor([ex["input_ids"]], device=device)
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            logits = model(input_ids=ids).logits[0].float()
        lab = ex["labels"]
        for p in range(1, len(lab)):
            if lab[p] == im_end:
                row = logits[p - 1]
                tot += 1
                hit += int(row.argmax().item() == im_end)
                ranks.append(int((row > row[im_end]).sum().item()))
    ranks.sort()
    return {"stop_accuracy": hit / max(1, tot), "positions": tot,
            "median_rank_of_im_end": ranks[len(ranks) // 2] if ranks else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the SFT config of the run to calibrate")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-examples", type=int, default=200)
    ap.add_argument("--model", help="model to calibrate (default: the run's merged SFT model, local or Hub)")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, Trainer

    seed = cfg["project"]["seed"]
    set_seed(seed)
    precision = resolve_precision(cfg["model"]["precision"])
    tr = cfg["train"]
    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["output_dir"]) / cfg["run_name"] / "calibrated"
    src = args.model or resolve_sft_model(cfg)
    tok = load_tokenizer(src)
    special_ids = [tok.convert_tokens_to_ids(t) for t in SPECIAL]
    im_end = tok.convert_tokens_to_ids(EOS_TOKEN)
    max_len = cfg["model"]["max_seq_len"]

    bs, ws = tr["per_device_batch_size"], world_size()
    grad_accum = max(1, tr["global_batch"] // (bs * ws))
    n_train = args.steps * bs * ws * grad_accum
    rows = list(read_jsonl(data_dir / "sft" / "train.jsonl"))
    random.Random(f"{seed}-calibrate").shuffle(rows)
    train = [e for e in (encode(tok, r["messages"], max_len) for r in rows[: int(n_train * 1.05)]) if e][:n_train]
    order = length_grouped_order([len(e["input_ids"]) for e in train], bs, seed)
    train = [train[i] for i in order]
    val = [e for e in (encode(tok, r["messages"], max_len)
                       for r in list(read_jsonl(data_dir / "sft" / "val.jsonl"))[: args.val_examples]) if e]

    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, attn_implementation=cfg["model"]["attn_implementation"])
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    emb = model.get_input_embeddings()
    emb.weight.data = emb.weight.data.float()
    emb.weight.requires_grad_(True)
    row_mask = torch.zeros(emb.weight.shape[0], 1)
    row_mask[special_ids] = 1.0
    emb.weight.register_hook(lambda g: g * row_mask.to(g.device, g.dtype))   # only the 2 special rows learn
    before_rows = emb.weight.data[special_ids].clone()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if is_main_process():
        model.to(device)
        before = stop_accuracy(model, val, im_end)
        log.info("model=%s | stop accuracy BEFORE: %.3f (%d answer ends, median rank of <|im_end|> %s)",
                 src, before["stop_accuracy"], before["positions"], before["median_rank_of_im_end"])
        model.train()

    targs = training_arguments(
        __import__("transformers").TrainingArguments,
        output_dir=str(out_dir / "checkpoints"), per_device_train_batch_size=bs,
        gradient_accumulation_steps=grad_accum, learning_rate=args.lr, lr_scheduler_type="constant",
        warmup_steps=0, weight_decay=0.0, max_steps=args.steps, logging_steps=10, save_strategy="no",
        report_to=[], fp16=precision == "fp16", bf16=precision == "bf16", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, ddp_find_unused_parameters=False,
        remove_unused_columns=False, seed=seed, use_cpu=not torch.cuda.is_available())
    optimizer = torch.optim.AdamW([emb.weight], lr=args.lr, weight_decay=0.0)

    class OrderedTrainer(Trainer):
        def _get_train_sampler(self, *a, **k):
            from torch.utils.data import SequentialSampler

            return SequentialSampler(self.train_dataset)

    trainer = OrderedTrainer(model=model, args=targs, train_dataset=train, data_collator=collate(tok.pad_token_id),
                             optimizers=(optimizer, None))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if not trainer.is_world_process_zero():
        return

    model = trainer.model
    with torch.no_grad():
        changed = (emb.weight.data[special_ids].cpu() - before_rows.cpu()).norm(dim=1).tolist()
    after = stop_accuracy(model, val, im_end)
    log.info("stop accuracy AFTER: %.3f (median rank %s) | special rows moved by %s",
             after["stop_accuracy"], after["median_rank_of_im_end"], [round(c, 4) for c in changed])

    model.generation_config.eos_token_id = [im_end, tok.convert_tokens_to_ids("<|endoftext|>")]
    samples = generate_samples(model, tok, pick_sample_prompts(tr.get("sample_prompts", 12), seed), max_new_tokens=256)
    for s in samples:
        s["stopped"] = len(tok(s["answer"], add_special_tokens=False)["input_ids"]) < 250
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = {"run_name": cfg["run_name"], "source_model": src, "steps": args.steps, "lr": args.lr,
               "trained_rows": SPECIAL, "train_minutes": round(minutes, 1), "before": before, "after": after,
               "special_row_change_norm": changed,
               "sample_stop_rate": sum(s["stopped"] for s in samples) / max(1, len(samples)),
               "sample_language_consistency": sum(s["language_ok"] for s in samples) / max(1, len(samples))}
    (out_dir / "calibration.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info("summary: %s", json.dumps(summary, indent=1))

    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(str(out_dir / "model"), safe_serialization=True)
    tok.save_pretrained(str(out_dir / "model"))
    model.generation_config.save_pretrained(str(out_dir / "model"))

    if not args.no_push and os.environ.get("HF_TOKEN"):
        import shutil

        from ..hub import upload_folder

        upload_folder(cfg, out_dir / "model", cfg["hub_push"]["merged_suffix"],
                      message=f"{cfg['run_name']}: stop-token calibration (<|im_start|>/<|im_end|> rows)")
        rep = out_dir / "report"
        rep.mkdir(exist_ok=True)
        for f in ("calibration.json", "samples.jsonl"):
            shutil.copy(out_dir / f, rep / f"calibration_{f}" if f == "samples.jsonl" else rep / f)
        upload_folder(cfg, rep, "sft-adapters", path_in_repo=cfg["run_name"],
                      message=f"{cfg['run_name']}: calibration report")
    log.info("done: %s", out_dir)


if __name__ == "__main__":
    main()
