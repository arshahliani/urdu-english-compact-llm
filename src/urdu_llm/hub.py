"""Hugging Face Hub helpers: data sync between machines and model uploads.

Data
----
The processed Stage 1 data (CPT mixes, validation / held-out sets, SFT data) is
kept in ONE private dataset repo, ``<user>/<repo_prefix>-data``, so a Kaggle
GPU session can fetch exactly the files the local build produced:

    python -m urdu_llm.hub push-data     # local machine, after Stage 1
    python -m urdu_llm.hub pull-data     # Kaggle, before training

The repo is created PRIVATE: it contains crawled Express News text, which is
used for research only and must not be redistributed. Tokens are read from
``HF_TOKEN`` (env / Kaggle Secrets) or the local ``hf auth login`` cache; they
are never written anywhere by this code.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import REPO_ROOT, load_config
from .utils import get_logger, get_secret

log = get_logger("urdu_llm.hub")

# Files (relative to data_dir) needed by the GPU stages.
DATA_PATTERNS = [
    "mixes/*/train.jsonl", "mixes/*/manifest.json",
    "urdu_clean/val.jsonl", "english/val.jsonl",
    "eval/*.jsonl",
    "sft/train.jsonl", "sft/val.jsonl",
    "stats/*.json",
]


def _token() -> str | None:
    return get_secret("HF_TOKEN", required=False) or None


def hub_username(cfg: dict) -> str:
    user = cfg["hub"].get("username") or os.environ.get("HF_USERNAME")
    if not user:
        from huggingface_hub import HfApi

        user = HfApi(token=_token()).whoami()["name"]
    return user


def repo_id(cfg: dict, suffix: str) -> str:
    return f"{hub_username(cfg)}/{cfg['hub']['repo_prefix']}-{suffix}"


def push_data(cfg: dict) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    rid = repo_id(cfg, "data")
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    data_dir = Path(cfg["paths"]["data_dir"])
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=str(data_dir),
                      allow_patterns=DATA_PATTERNS, commit_message="Stage 1 processed data")
    log.info("pushed data to https://huggingface.co/datasets/%s (private)", rid)
    return rid


def pull_data(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download

    rid = repo_id(cfg, "data")
    data_dir = Path(cfg["paths"]["data_dir"])
    snapshot_download(rid, repo_type="dataset", local_dir=str(data_dir), allow_patterns=DATA_PATTERNS,
                      token=_token())
    log.info("pulled %s -> %s", rid, data_dir)
    return data_dir


def upload_folder(cfg: dict, folder: str | Path, suffix: str, path_in_repo: str | None = None,
                  private: bool | None = None, message: str = "upload") -> str:
    """Upload a local folder to the model repo ``<user>/<repo_prefix>-<suffix>``."""
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    rid = repo_id(cfg, suffix)
    api.create_repo(rid, private=cfg["hub"].get("private", False) if private is None else private,
                    exist_ok=True)
    api.upload_folder(repo_id=rid, folder_path=str(folder), path_in_repo=path_in_repo,
                      commit_message=message, ignore_patterns=["checkpoint-*", "*.pt", "runs/*"])
    log.info("uploaded %s -> https://huggingface.co/%s%s", folder, rid, f"/tree/main/{path_in_repo}" if path_in_repo else "")
    return rid


def push_eval(cfg: dict) -> str:
    """Upload the evaluation outputs (perplexities, generations, judge scores) to the final model repo."""
    folder = Path(cfg["paths"]["output_dir"]) / "eval"
    return upload_folder(cfg, folder, "sft", path_in_repo="eval", message="evaluation results")


def pull_eval(cfg: dict) -> Path:
    from huggingface_hub import snapshot_download

    out = Path(cfg["paths"]["output_dir"])
    snapshot_download(repo_id(cfg, "sft"), local_dir=str(out), allow_patterns=["eval/*"], token=_token())
    log.info("downloaded evaluation results -> %s", out / "eval")
    return out / "eval"


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync processed data / evaluation results with the Hugging Face Hub.")
    ap.add_argument("action", choices=["push-data", "pull-data", "push-eval", "pull-eval"])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    {"push-data": push_data, "pull-data": pull_data, "push-eval": push_eval, "pull-eval": pull_eval}[args.action](cfg)


if __name__ == "__main__":
    main()
