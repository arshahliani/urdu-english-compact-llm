#!/usr/bin/env python
"""Generate notebooks/kaggle_runner.ipynb - the single launcher used for every GPU stage.

Keeping the notebook generated from this script means the notebook in git is
always clean (no outputs, no secrets) and identical for every stage; only the
STAGE cell changes. Regenerate with:  python scripts/make_kaggle_notebook.py
"""
import json
from pathlib import Path

REPO = "https://github.com/arshahliani/urdu-english-compact-llm.git"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


cells = [
    md("""
# Urdu-English compact LLM - Kaggle runner

One notebook for every GPU stage of the pipeline (CPT, SFT, evaluation).

**Before running**
1. *Settings -> Accelerator*: **GPU T4 x2** (or P100). *Settings -> Internet*: **on**.
2. *Add-ons -> Secrets*: add and attach `HF_TOKEN` (write access), `HF_USERNAME`,
   and for evaluation `GEMINI_API_KEY`. Secrets are never printed or written to disk.
3. Data: stages that train download the processed Stage 1 data from the private Hub
   dataset `<HF_USERNAME>/urdu-english-qwen2.5-0.5b-data` automatically (needs `HF_TOKEN`).
4. Set `STAGE` / `BRANCH` in the next cell, then *Run all* (or *Save Version -> Save & Run All*
   for long runs - it keeps running after you close the browser).
"""),
    code("""
# ---- choose what to run ----------------------------------------------------
BRANCH = "part2-cpt"   # git branch of the repository to run
STAGE = "cpt_u70"      # see the STAGES table below
"""),
    code(f"""
import os, subprocess, sys
REPO_DIR = "/kaggle/working/urdu-english-compact-llm"
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "{REPO}", REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
os.chdir(REPO_DIR)
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
"""),
    code("""
# Kaggle already provides torch + CUDA; install the rest on top (quietly).
!pip install -q -r requirements.txt
!pip install -q -e . --no-deps
!pip uninstall -y -q torchao   # old preinstalled build breaks peft; not used here
"""),
    code("""
# Secrets -> environment variables (values are never printed).
from kaggle_secrets import UserSecretsClient
_secrets = UserSecretsClient()
for _name in ("HF_TOKEN", "HF_USERNAME", "GEMINI_API_KEY"):
    try:
        os.environ[_name] = _secrets.get_secret(_name)
        print(f"{_name}: set")
    except Exception:
        print(f"{_name}: not attached (only needed by some stages)")
"""),
    code("""
# Every stage is a plain script with a config file, so it runs identically
# outside Kaggle. New stages are added here as the project progresses.
import torch
GPUS = max(1, torch.cuda.device_count())      # use every GPU (T4 x2 -> DDP)
CPT = f"torchrun --nproc_per_node={GPUS} -m urdu_llm.cpt.train --config configs/cpt"
PULL = "python -m urdu_llm.hub pull-data && "
STAGES = {
    "smoke_test": "python scripts/smoke_test.py",
    # ---- Stage 2: continual pre-training ------------------------------------
    # ~20 optimizer steps only: checks memory + measures tokens/s before the long runs
    "cpt_throughput_test": PULL + f"{CPT}/cpt_u70.yaml --no-push run_name=cpt_throughput "
                           "train.token_budget=1310720 train.eval_steps=10 merge=false",
    "cpt_u70": PULL + f"{CPT}/cpt_u70.yaml",                       # main run (60 M tokens)
    "cpt_ablations": PULL + " && ".join(f"{CPT}/cpt_abl_u{u}.yaml" for u in (50, 70, 90, 100)),
    **{f"cpt_abl_u{u}": PULL + f"{CPT}/cpt_abl_u{u}.yaml" for u in (50, 70, 90, 100)},
}
cmd = STAGES[STAGE]
print("running:", cmd)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!{cmd}
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_runner.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out)
