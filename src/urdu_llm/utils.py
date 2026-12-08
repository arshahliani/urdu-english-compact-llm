"""Small shared helpers: seeding, logging, secrets, precision, run directories."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

from .config import dump_config, is_kaggle

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "urdu_llm", log_file: str | os.PathLike | None = None) -> logging.Logger:
    """Console logger (and optional file logger) with one consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(logging.Formatter(_LOG_FORMAT, "%H:%M:%S"))
        logger.addHandler(stream)
        logger.propagate = False
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_secret(name: str, required: bool = True) -> str | None:
    """Read a secret from the environment, falling back to Kaggle Secrets.

    Secrets (HF_TOKEN, GEMINI_API_KEY ...) are never stored in the repository.
    """
    value = os.environ.get(name)
    if not value and is_kaggle():
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            value = UserSecretsClient().get_secret(name)
        except Exception:  # secret not attached to this notebook
            value = None
    if required and not value:
        raise RuntimeError(
            f"Secret '{name}' not found. Set the environment variable or add it under "
            "Kaggle -> Add-ons -> Secrets and attach it to the notebook."
        )
    return value


def resolve_precision(precision: str = "auto") -> str:
    """Return 'bf16', 'fp16' or 'fp32'. 'auto' picks bf16 on Ampere+, fp16 on T4/P100."""
    if precision != "auto":
        return precision
    try:
        import torch
    except ImportError:
        return "fp32"
    if not torch.cuda.is_available():
        return "fp32"
    # is_bf16_supported() is True on a T4 (sm_75) because bf16 is EMULATED there,
    # which is several times slower: require native support (compute capability >= 8).
    major, _ = torch.cuda.get_device_capability(0)
    return "bf16" if major >= 8 and torch.cuda.is_bf16_supported() else "fp16"


def disable_incompatible_torchao(min_version: str = "0.16.0") -> None:
    """Let ``peft`` ignore an old, unused ``torchao`` (Kaggle images ship 0.10).

    peft raises ImportError when it finds torchao older than it supports, even
    though this project never uses torchao quantisation. Removing the package
    is not possible inside a Kaggle notebook's preinstalled environment without
    a restart, so we tell peft it is absent instead.
    """
    try:
        from importlib.metadata import version

        from packaging.version import Version

        if Version(version("torchao")) >= Version(min_version):
            return
    except Exception:  # torchao not installed (or unparsable version) -> nothing to do
        return
    import peft.import_utils as iu

    iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as lt

        lt.is_torchao_available = lambda: False
    except Exception:
        pass


def environment_info() -> dict[str, Any]:
    """Hardware / library versions, saved with every run for the report."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "kaggle": is_kaggle(),
    }
    for lib in ("torch", "transformers", "peft", "trl", "datasets", "accelerate"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            info[lib] = None
    try:
        import torch

        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return info


def prepare_run_dir(cfg: dict) -> Path:
    """Create ``<output_dir>/<run_name>/`` and save the resolved config + environment."""
    run_dir = Path(cfg["paths"]["output_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.resolved.yaml")
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), **environment_info()}
    (run_dir / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def write_jsonl(path: str | os.PathLike, rows) -> int:
    """Write an iterable of dicts as UTF-8 JSON lines; return the row count."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | os.PathLike):
    """Yield dicts from a UTF-8 JSON-lines file."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
