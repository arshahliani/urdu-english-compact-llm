"""Stage 2 - continual pre-training (CPT) of Qwen2.5-0.5B on Urdu + English replay.

    python -m urdu_llm.cpt.train --config configs/cpt/cpt_u70.yaml
    torchrun --nproc_per_node 2 -m urdu_llm.cpt.train --config ...   # Kaggle T4 x2

What it does
------------
* packs the mix (``data/mixes/<mix>/train.jsonl``) into 1,024-token blocks and
  trains for ``train.token_budget`` tokens (one pass, no repetition);
* LoRA (r = 64) on every linear layer of every block, plus - because Urdu is
  under-represented in the original pre-training - the tied input/output
  embedding matrix with a 10x smaller learning rate;
* evaluates the loss on BOTH the Urdu and the English validation sets at the
  start (= base model) and every ``eval_steps`` steps, so the curves show Urdu
  improving and whether English is forgotten;
* at the end, measures held-out loss / perplexity, saves the adapter + the
  trained embeddings, plots the curves, optionally merges everything into a
  standalone model and uploads to the Hub.

Outputs (``outputs/<run_name>/``): ``config.resolved.yaml``, ``environment.json``,
``log_history.json``, ``metrics.json``, ``loss_curves.png``, ``adapter/``,
``merged/`` (main run), TensorBoard logs in ``runs/``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from ..config import load_config
from ..utils import get_logger, prepare_run_dir, resolve_precision, set_seed

log = get_logger("urdu_llm.cpt")

EMBED_FILE = "embed_tokens.safetensors"


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def build_model(cfg: dict, precision: str):
    import torch
    from peft import LoraConfig, get_peft_model
    from ..utils import disable_incompatible_torchao

    disable_incompatible_torchao()
    from transformers import AutoModelForCausalLM

    # Trainable weights must be fp32 for fp16 mixed precision (T4); with bf16
    # (Ampere+) the frozen weights can stay in bf16 to save memory.
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["base_id"], dtype=dtype,
                                                 attn_implementation=cfg["model"]["attn_implementation"])
    model.config.use_cache = False
    method = cfg["train"]["method"]
    if method == "full":
        return model
    if method != "lora":
        raise ValueError(f"unsupported train.method {method!r} (lora | full)")
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=list(lc["target_modules"]), bias="none", task_type="CAUSAL_LM"))
    if lc.get("train_embeddings"):
        emb = model.get_input_embeddings()
        emb.weight.data = emb.weight.data.float()   # trainable -> fp32 master copy
        emb.weight.requires_grad_(True)              # tied: also the LM head
    if is_main_process():
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        log.info("trainable parameters: %s / %s (%.1f %%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)
    return model


def training_arguments(cls, **kwargs):
    """Build TrainingArguments, dropping options this transformers version does not know.

    Kaggle images and local installs differ (4.x vs 5.x: e.g. ``logging_dir`` moved
    to the TENSORBOARD_LOGGING_DIR env var in 5.0), so stay compatible with both.
    """
    import inspect

    known = inspect.signature(cls.__init__).parameters
    dropped = sorted(k for k in kwargs if k not in known)
    if dropped and is_main_process():
        log.info("TrainingArguments: ignoring options unknown to this version: %s", dropped)
    return cls(**{k: v for k, v in kwargs.items() if k in known})


def make_trainer_class():
    from transformers import Trainer

    class CPTTrainer(Trainer):
        """Trainer with a separate (smaller) learning rate for the embedding matrix."""

        embedding_lr: float | None = None

        def create_optimizer(self, model=None):
            if self.optimizer is not None or self.embedding_lr is None:
                return super().create_optimizer(model) if model is not None else super().create_optimizer()
            import torch

            target = self.model
            emb = target.get_input_embeddings().weight
            others = [p for p in target.parameters() if p.requires_grad and p is not emb]
            groups = [{"params": others, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay}]
            if emb.requires_grad:
                groups.append({"params": [emb], "lr": self.embedding_lr, "weight_decay": 0.0})
            self.optimizer = torch.optim.AdamW(groups, betas=(self.args.adam_beta1, self.args.adam_beta2),
                                               eps=self.args.adam_epsilon, fused=torch.cuda.is_available())
            return self.optimizer

    return CPTTrainer


def make_throughput_callback(tokens_per_step: int, total_steps: int):
    from transformers import TrainerCallback

    class Throughput(TrainerCallback):
        """Adds tokens/s and an ETA to the logs (useful to plan Kaggle sessions)."""

        def on_train_begin(self, args, state, control, **kw):
            self.t0, self.s0 = time.time(), state.global_step

        def on_log(self, args, state, control, logs=None, **kw):
            done = state.global_step - self.s0
            if logs is None or done <= 0 or "loss" not in logs:
                return
            dt = time.time() - self.t0
            tps = done * tokens_per_step / dt
            logs["tokens_per_sec"] = round(tps)
            logs["tokens_seen"] = state.global_step * tokens_per_step
            eta = (total_steps - state.global_step) * dt / done
            if state.is_world_process_zero:
                log.info("step %d/%d | loss %.4f | %.0f tok/s | ETA %.0f min", state.global_step, total_steps,
                         logs["loss"], tps, eta / 60)

    return Throughput


def save_embeddings(model, out_dir: Path) -> None:
    from safetensors.torch import save_file

    weight = model.get_input_embeddings().weight
    if weight.requires_grad:
        save_file({"weight": weight.detach().float().cpu().contiguous()}, str(out_dir / EMBED_FILE))


def summarise(metrics: dict, history: list[dict]) -> dict:
    """Before (step 0) / after numbers for the report."""
    out: dict = {"final": metrics}
    for e in history:
        if e.get("step") == 0:
            for k, v in e.items():
                if k.startswith("eval_") and k.endswith("_loss"):
                    out.setdefault("before", {})[k] = v
                    out["before"][k.replace("_loss", "_ppl")] = math.exp(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in the run dir")
    ap.add_argument("--no-push", action="store_true", help="never upload to the Hub")
    ap.add_argument("overrides", nargs="*", help="key.sub=value config overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    # less fragmentation with the large, varying logits tensors (must be set before CUDA init)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer, TrainingArguments

    from .data import BlockDataset, load_blocks

    seed = cfg["project"]["seed"]
    set_seed(seed)
    precision = resolve_precision(cfg["model"]["precision"])
    run_dir = prepare_run_dir(cfg) if is_main_process() else Path(cfg["paths"]["output_dir"]) / cfg["run_name"]
    tr, dc = cfg["train"], cfg["data"]
    seq_len = cfg["model"]["max_seq_len"]
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_dir = data_dir / "cache"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base_id"])
    # Documents are separated by <|endoftext|> (Qwen's pre-training document separator).
    if tokenizer.eos_token != "<|endoftext|>":
        tokenizer.eos_token = "<|endoftext|>"

    # global batch in tokens -> gradient accumulation for this hardware
    bs, ws = tr["per_device_batch_size"], world_size()
    grad_accum = max(1, tr["tokens_per_step"] // (bs * seq_len * ws))
    tokens_per_step = bs * seq_len * ws * grad_accum

    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(run_dir / "runs"))  # transformers >= 5
    targs = training_arguments(
        TrainingArguments,
        output_dir=str(run_dir / "checkpoints"),
        run_name=cfg["run_name"],
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=tr.get("per_device_eval_batch_size", bs),
        gradient_accumulation_steps=grad_accum,
        learning_rate=tr["learning_rate"],
        lr_scheduler_type=tr["lr_scheduler"],
        weight_decay=tr["weight_decay"],
        max_grad_norm=tr["max_grad_norm"],
        num_train_epochs=1,
        eval_strategy="steps",
        eval_steps=tr["eval_steps"],
        eval_on_start=True,                 # step-0 loss = the untouched base model
        save_strategy="steps",
        save_steps=tr["save_steps"],
        save_total_limit=tr["save_total_limit"],
        logging_steps=cfg["logging"]["logging_steps"],
        logging_dir=str(run_dir / "runs"),
        report_to=[cfg["logging"]["report_to"]] if cfg["logging"].get("report_to") else [],
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        gradient_checkpointing=tr["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        prediction_loss_only=True,          # never keep [batch, 1024, 152k] logits during eval
        seed=seed,
        data_seed=seed,
        use_cpu=not torch.cuda.is_available(),
    )

    # Tokenise once (rank 0), the other ranks read the cache.
    with targs.main_process_first(desc="tokenise"):
        train_blocks = load_blocks(data_dir / "mixes" / dc["mix"] / "train.jsonl", tokenizer, seq_len, cache_dir,
                                   seed=seed)
        val = {lang: load_blocks(p, tokenizer, seq_len, cache_dir, max_tokens=dc.get("val_max_tokens"), seed=seed)
               for lang, p in dc["val_files"].items()}
        heldout = {lang: load_blocks(p, tokenizer, seq_len, cache_dir, seed=seed)
                   for lang, p in (dc.get("heldout_files") or {}).items()}

    n_blocks = min(len(train_blocks), tr["token_budget"] // seq_len)
    train_ds = BlockDataset(train_blocks, limit=n_blocks)
    total_steps = n_blocks // (bs * ws * grad_accum)
    targs.warmup_steps = max(1, int(tr["warmup_ratio"] * total_steps))
    if is_main_process():
        log.info("precision=%s | GPUs=%d | batch %d x accum %d x %d GPU(s) = %s tokens/step | %s blocks "
                 "-> %d steps (%s tokens)", precision, ws, bs, grad_accum, ws, f"{tokens_per_step:,}",
                 f"{n_blocks:,}", total_steps, f"{total_steps * tokens_per_step:,}")

    model = build_model(cfg, precision)
    Trainer = make_trainer_class()
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset={k: BlockDataset(v) for k, v in val.items()},
                      processing_class=tokenizer,
                      callbacks=[make_throughput_callback(tokens_per_step, total_steps)()])
    if cfg.get("lora", {}).get("train_embeddings") and tr["method"] == "lora":
        trainer.embedding_lr = cfg["lora"]["embedding_lr"]

    resume = args.resume and any((run_dir / "checkpoints").glob("checkpoint-*"))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    train_minutes = (time.time() - t0) / 60

    # ---- final evaluation on validation + held-out sets
    metrics: dict = {}
    for name, ds in [*(("val_" + k, v) for k, v in val.items()), *(("heldout_" + k, v) for k, v in heldout.items())]:
        m = trainer.evaluate(eval_dataset=BlockDataset(ds), metric_key_prefix=name)
        metrics[f"{name}_loss"] = m[f"{name}_loss"]
        metrics[f"{name}_ppl"] = math.exp(m[f"{name}_loss"])

    # Only rank 0 saves / merges / uploads; the others leave the process group now
    # (otherwise torchrun can wait on them long after the work is done).
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if not trainer.is_world_process_zero():
        return
    adapter_dir = run_dir / "adapter"
    # plain save_pretrained: no collective calls (the process group is already closed)
    trainer.model.save_pretrained(str(adapter_dir))   # LoRA weights + adapter_config.json
    tokenizer.save_pretrained(str(adapter_dir))
    save_embeddings(trainer.model, adapter_dir)
    history = trainer.state.log_history
    (run_dir / "log_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    summary = summarise(metrics, history)
    summary.update({"run_name": cfg["run_name"], "mix": dc["mix"], "urdu_ratio": dc.get("urdu_ratio"),
                    "steps": trainer.state.global_step, "tokens_per_step": tokens_per_step,
                    "train_tokens": trainer.state.global_step * tokens_per_step,
                    "train_minutes": round(train_minutes, 1), "precision": precision, "gpus": ws})
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info("final metrics: %s", json.dumps(metrics, indent=1))

    from .plot_curves import plot_run

    plot_run(run_dir)

    push = not args.no_push and bool(os.environ.get("HF_TOKEN"))
    hub_cfg = cfg.get("hub_push", {})
    if cfg.get("merge"):
        from .merge import merge_adapter

        del trainer, model
        torch.cuda.empty_cache()
        merged_dir = merge_adapter(cfg["model"]["base_id"], adapter_dir, run_dir / "merged")
        if push and hub_cfg.get("merged"):
            from ..hub import upload_folder

            upload_folder(cfg, merged_dir, "cpt", message=f"merged {cfg['run_name']}")
    if push and hub_cfg.get("adapter", True):
        from ..hub import upload_folder

        for extra in ("metrics.json", "log_history.json", "loss_curves.png", "config.resolved.yaml",
                      "environment.json"):
            if (run_dir / extra).exists():
                import shutil

                shutil.copy(run_dir / extra, adapter_dir / extra)
        upload_folder(cfg, adapter_dir, "cpt-adapters", path_in_repo=cfg["run_name"],
                      message=f"adapter {cfg['run_name']}")
    elif not push:
        log.info("Hub upload skipped (no HF_TOKEN or --no-push)")

    # Intermediate checkpoints (LoRA + fp32 embeddings + optimizer state, ~2 GB each)
    # are only needed to resume a crashed run. Deleting them after success keeps
    # Kaggle from spending GPU-quota time saving gigabytes of notebook output.
    if tr.get("cleanup_checkpoints", True):
        import shutil

        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
        log.info("removed intermediate checkpoints (final adapter kept in %s)", adapter_dir)
    log.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
