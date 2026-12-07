"""Stage 3 - supervised fine-tuning (SFT) into a bilingual ChatML assistant.

    python -m urdu_llm.sft.train --config configs/sft/sft_from_cpt.yaml    # final model
    python -m urdu_llm.sft.train --config configs/sft/sft_from_base.yaml   # Q2 baseline
    torchrun --nproc_per_node 2 -m urdu_llm.sft.train --config ...         # Kaggle T4 x2

* TRL ``SFTTrainer`` on the conversational SFT set built in Stage 1
  (``data/sft/{train,val}.jsonl``, 40k ChatML conversations, 58 % Urdu answers);
* our ChatML template (``urdu_llm.chat``) with ``{% generation %}`` markers, so the
  loss covers **assistant tokens only** (including the closing ``<|im_end|>``, which
  teaches the model to stop) and never the prompts;
* EOS = ``<|im_end|>`` (the base model's EOS is ``<|endoftext|>``), pad = ``<|endoftext|>``;
* LoRA r = 64 on all linear layers; length-grouped batches (similar lengths in one
  batch, batches in random order) instead of packing, because packing without
  flash-attention would let conversations attend to each other;
* the two runs (from CPT / from base) share every setting except the starting weights.

Outputs (``outputs/<run_name>/``): ``adapter/``, ``merged/`` (standalone model with
the chat template and generation config), ``metrics.json``, ``log_history.json``,
``loss_curves.png``, ``samples.jsonl`` (greedy answers to evaluation prompts with
their detected language).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from ..chat import EOS_TOKEN, PAD_TOKEN, apply_template_to_tokenizer
from ..config import REPO_ROOT, load_config
from ..cpt.train import is_main_process, training_arguments, world_size
from ..utils import get_logger, prepare_run_dir, read_jsonl, resolve_precision, set_seed

log = get_logger("urdu_llm.sft")


# ----------------------------------------------------------------------------- data
def length_grouped_order(lengths: list[int], batch_size: int, seed: int, mega: int = 64) -> list[int]:
    """Indices in an order where each consecutive ``batch_size`` group has similar lengths.

    The data is shuffled, cut into mega-chunks of ``batch_size * mega`` examples,
    each chunk is sorted by length and split into batches, and the batches are
    shuffled - random batch order, but little padding inside a batch.
    """
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    chunk = batch_size * mega
    batches: list[list[int]] = []
    for i in range(0, len(idx), chunk):
        part = sorted(idx[i:i + chunk], key=lambda j: -lengths[j])
        batches += [part[k:k + batch_size] for k in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return [j for b in batches for j in b]


def load_sft_split(path: Path) -> list[dict]:
    return [{"messages": r["messages"], "n_tokens": r.get("n_tokens", 0)} for r in read_jsonl(path)]


def resolve_init(cfg: dict) -> str:
    """Local merged CPT checkpoint if present, else its copy on the Hub, else a Hub id."""
    path = str(cfg["init"]["model_path"])
    if Path(path).is_dir():
        return path
    suffix = cfg["init"].get("hub_suffix")
    if suffix:
        from ..hub import repo_id

        rid = repo_id(cfg, suffix)
        log.info("%s not found locally -> using %s from the Hub", path, rid)
        return rid
    return path  # a Hub model id such as Qwen/Qwen2.5-0.5B


def load_tokenizer(init: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(init)
    apply_template_to_tokenizer(tok)
    tok.eos_token = EOS_TOKEN      # <|im_end|>: a chat turn ends here
    tok.pad_token = PAD_TOKEN      # <|endoftext|>
    tok.padding_side = "right"
    return tok


def set_generation_eos(model, tok) -> None:
    """Stop generation at <|im_end|> (and, defensively, at <|endoftext|>)."""
    ids = [tok.convert_tokens_to_ids(EOS_TOKEN), tok.convert_tokens_to_ids(PAD_TOKEN)]
    model.generation_config.eos_token_id = ids
    model.generation_config.pad_token_id = ids[1]
    model.config.eos_token_id = ids[0]
    model.config.pad_token_id = ids[1]


# ----------------------------------------------------------------------------- samples
def generate_samples(model, tok, prompts: list[dict], max_new_tokens: int = 256) -> list[dict]:
    import torch

    from ..lang import detect_language

    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    out = []
    for p in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                       add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 eos_token_id=model.generation_config.eos_token_id,
                                 pad_token_id=tok.pad_token_id)
        answer = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        lang = detect_language(answer)
        out.append({"id": p["id"], "task": p["task"], "expected_lang": p["expected_lang"], "prompt": p["prompt"],
                    "answer": answer, "answer_lang": lang, "language_ok": lang == p["expected_lang"]})
    return out


def pick_sample_prompts(n: int, seed: int) -> list[dict]:
    rows = list(read_jsonl(REPO_ROOT / "eval_prompts" / "bilingual_prompts.jsonl"))
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["task"], r["expected_lang"]), []).append(r)
    rng = random.Random(seed)
    picked: list[dict] = []
    while len(picked) < n and any(groups.values()):          # round-robin over task x language
        for key in sorted(groups):
            if groups[key] and len(picked) < n:
                picked.append(groups[key].pop(rng.randrange(len(groups[key]))))
    return picked


# ----------------------------------------------------------------------------- main
def make_progress_callback(total_steps: int):
    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.t0, self.s0 = time.time(), state.global_step

        def on_log(self, args, state, control, logs=None, **kw):
            done = state.global_step - self.s0
            if not logs or "loss" not in logs or done <= 0 or not state.is_world_process_zero:
                return
            eta = (total_steps - state.global_step) * (time.time() - self.t0) / done
            log.info("step %d/%d | loss %.4f | ETA %.0f min", state.global_step, total_steps, logs["loss"], eta / 60)

    return Progress


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-push", action="store_true", help="never upload to the Hub")
    ap.add_argument("overrides", nargs="*", help="key.sub=value config overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from trl import SFTConfig, SFTTrainer

    from ..utils import disable_incompatible_torchao

    disable_incompatible_torchao()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    precision = resolve_precision(cfg["model"]["precision"])
    run_dir = prepare_run_dir(cfg) if is_main_process() else Path(cfg["paths"]["output_dir"]) / cfg["run_name"]
    tr, dc = cfg["train"], cfg["data"]
    data_dir = Path(cfg["paths"]["data_dir"])
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(run_dir / "runs"))

    init = resolve_init(cfg)
    tok = load_tokenizer(init)

    # ---- data: epochs are materialised as differently-shuffled, length-grouped copies
    bs, ws = tr["per_device_batch_size"], world_size()
    grad_accum = max(1, tr["global_batch"] // (bs * ws))
    train_rows = load_sft_split(data_dir / "sft" / "train.jsonl")
    val_rows = load_sft_split(data_dir / "sft" / "val.jsonl")
    lengths = [r["n_tokens"] for r in train_rows]
    order: list[int] = []
    for epoch in range(tr["num_epochs"]):
        if dc.get("length_grouped", True):
            order += length_grouped_order(lengths, bs, seed + epoch)
        else:
            o = list(range(len(train_rows)))
            random.Random(seed + epoch).shuffle(o)
            order += o
    train_ds = Dataset.from_list([{"messages": train_rows[i]["messages"]} for i in order])
    val_ds = Dataset.from_list([{"messages": r["messages"]} for r in val_rows])
    total_steps = len(train_ds) // (bs * ws * grad_accum)
    if is_main_process():
        log.info("init=%s | precision=%s | GPUs=%d | batch %d x accum %d x %d = %d conversations/step | "
                 "%d epochs x %s examples -> %d steps", init, precision, ws, bs, grad_accum, ws,
                 bs * grad_accum * ws, tr["num_epochs"], f"{len(train_rows):,}", total_steps)

    sargs = training_arguments(
        SFTConfig,
        output_dir=str(run_dir / "checkpoints"),
        run_name=cfg["run_name"],
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=tr.get("per_device_eval_batch_size", bs),
        gradient_accumulation_steps=grad_accum,
        learning_rate=tr["learning_rate"],
        lr_scheduler_type=tr["lr_scheduler"],
        warmup_steps=max(1, int(tr["warmup_ratio"] * total_steps)),
        weight_decay=tr["weight_decay"],
        max_grad_norm=tr["max_grad_norm"],
        num_train_epochs=1,                      # epochs are already in the materialised order
        eval_strategy="steps",
        eval_steps=tr["eval_steps"],
        eval_on_start=True,
        save_strategy="steps",
        save_steps=tr["save_steps"],
        save_total_limit=tr["save_total_limit"],
        logging_steps=cfg["logging"]["logging_steps"],
        report_to=[cfg["logging"]["report_to"]] if cfg["logging"].get("report_to") else [],
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        gradient_checkpointing=tr["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        prediction_loss_only=True,
        seed=seed,
        data_seed=seed,
        use_cpu=not torch.cuda.is_available(),
        # --- TRL
        max_length=cfg["model"]["max_seq_len"],
        assistant_only_loss=dc["assistant_only_loss"],
        packing=dc.get("packing", False),
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        dataset_num_proc=2,
    )

    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(init, dtype=dtype,
                                                 attn_implementation=cfg["model"]["attn_implementation"])
    model.config.use_cache = False
    set_generation_eos(model, tok)
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=list(lc["target_modules"]), bias="none",
                                             task_type="CAUSAL_LM"))
    if is_main_process():
        model.print_trainable_parameters()

    class LengthGroupedSFTTrainer(SFTTrainer):
        """Keep the pre-computed (shuffled, length-grouped) order instead of a random sampler."""

        def _get_train_sampler(self, *a, **k):
            from torch.utils.data import SequentialSampler

            if not dc.get("length_grouped", True):
                return super()._get_train_sampler(*a, **k)
            return SequentialSampler(self.train_dataset)

    trainer = LengthGroupedSFTTrainer(model=model, args=sargs, train_dataset=train_ds, eval_dataset=val_ds,
                                      processing_class=tok, callbacks=[make_progress_callback(total_steps)()])
    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if not trainer.is_world_process_zero():
        return

    adapter_dir = run_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    history = trainer.state.log_history
    (run_dir / "log_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

    # ---- quick bilingual sanity check: greedy answers to a few evaluation prompts
    samples = generate_samples(trainer.model, tok, pick_sample_prompts(tr.get("sample_prompts", 12), seed))
    with open(run_dir / "samples.jsonl", "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    lang_ok = sum(s["language_ok"] for s in samples) / max(1, len(samples))

    before = next((e["eval_loss"] for e in history if e.get("step") == 0 and "eval_loss" in e), None)
    summary = {"run_name": cfg["run_name"], "init": init, "steps": trainer.state.global_step,
               "examples_seen": trainer.state.global_step * bs * ws * grad_accum, "epochs": tr["num_epochs"],
               "train_minutes": round(train_minutes, 1), "precision": precision, "gpus": ws,
               "val_loss_before": before, "val_loss": final_eval["eval_loss"],
               "val_ppl": math.exp(final_eval["eval_loss"]), "sample_language_consistency": lang_ok}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info("final: %s", json.dumps(summary, indent=1))

    from .plot import plot_sft_run

    plot_sft_run(run_dir)

    push = not args.no_push and bool(os.environ.get("HF_TOKEN"))
    hub_cfg = cfg.get("hub_push", {})
    if cfg.get("merge"):
        from ..cpt.merge import merge_adapter

        del trainer
        model = None
        torch.cuda.empty_cache()
        merged_dir = merge_adapter(init, adapter_dir, run_dir / "merged")
        from transformers import GenerationConfig

        gen = GenerationConfig.from_pretrained(str(merged_dir))
        gen.eos_token_id = [tok.convert_tokens_to_ids(EOS_TOKEN), tok.convert_tokens_to_ids(PAD_TOKEN)]
        gen.pad_token_id = tok.convert_tokens_to_ids(PAD_TOKEN)
        gen.save_pretrained(str(merged_dir))
        mcfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
        mcfg["eos_token_id"] = gen.eos_token_id[0]
        mcfg["pad_token_id"] = gen.pad_token_id
        (merged_dir / "config.json").write_text(json.dumps(mcfg, indent=2), encoding="utf-8")
        if push and hub_cfg.get("merged"):
            from ..hub import upload_folder

            upload_folder(cfg, merged_dir, hub_cfg["merged_suffix"], message=f"merged {cfg['run_name']}")
    if push and hub_cfg.get("adapter", True):
        import shutil

        from ..hub import upload_folder

        for extra in ("metrics.json", "log_history.json", "loss_curves.png", "samples.jsonl",
                      "config.resolved.yaml", "environment.json"):
            if (run_dir / extra).exists():
                shutil.copy(run_dir / extra, adapter_dir / extra)
        upload_folder(cfg, adapter_dir, "sft-adapters", path_in_repo=cfg["run_name"],
                      message=f"adapter {cfg['run_name']}")
    elif not push:
        log.info("Hub upload skipped (no HF_TOKEN or --no-push)")
    if tr.get("cleanup_checkpoints", True):
        import shutil

        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
