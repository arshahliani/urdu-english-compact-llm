"""Experiment configuration: YAML files with inheritance, interpolation and overrides.

Every training / evaluation run is described by ONE yaml file in ``configs/``,
so each experiment in the report can be reproduced with a single command.

Features
--------
* ``_base_: other.yaml``   - inherit from another file (path relative to this
  file, chains allowed); child keys are deep-merged over the parent.
* ``${a.b.c}``             - interpolate another key of the final config.
* ``key.sub=value``        - command-line overrides (value parsed as YAML).
* ``URDU_LLM_DATA_DIR`` / ``URDU_LLM_OUTPUT_DIR`` env vars override
  ``paths.data_dir`` / ``paths.output_dir``; on Kaggle both default to
  ``/kaggle/working/...``. ``HF_USERNAME`` fills ``hub.username``.
* Relative ``paths.*`` are resolved against the repository root.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_INTERP_RE = re.compile(r"\$\{([A-Za-z0-9_.]+)\}")
_MAX_INTERP_PASSES = 10


class ConfigError(ValueError):
    """Raised for malformed configs (missing keys, cycles, bad overrides)."""


class _Loader(yaml.SafeLoader):
    """SafeLoader that reads ``1e-4`` / ``3E5`` as floats.

    Plain PyYAML follows YAML 1.1, where a float needs a dot ("1.0e-4"), so
    ``learning_rate: 1e-4`` would silently become the STRING "1e-4".
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _yaml_load(text_or_stream):
    return yaml.load(text_or_stream, Loader=_Loader)  # noqa: S506 - SafeLoader subclass


# ----------------------------------------------------------------------------
# Dict helpers
# ----------------------------------------------------------------------------
def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: ``override`` merged recursively over ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get_by_path(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"unknown config key '{dotted}'")
        node = node[part]
    return node


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ConfigError(f"cannot set '{dotted}': '{part}' is not a mapping")
    node[parts[-1]] = value


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _load_with_bases(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(p.name for p in (*seen, path))
        raise ConfigError(f"circular _base_ chain: {chain}")
    with open(path, encoding="utf-8") as fh:
        data = _yaml_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at top level")
    base_ref = data.pop("_base_", None)
    if base_ref is None:
        return data
    parent = _load_with_bases((path.parent / base_ref), (*seen, path))
    return deep_merge(parent, data)


def _interpolate(cfg: dict) -> dict:
    """Resolve ``${a.b}`` references (repeatedly, so references may chain)."""

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        if isinstance(node, str):
            whole = _INTERP_RE.fullmatch(node)
            if whole:  # keep the referenced type (int, list ...) for "${x}"
                return get_by_path(cfg, whole.group(1))
            return _INTERP_RE.sub(lambda m: str(get_by_path(cfg, m.group(1))), node)
        return node

    for _ in range(_MAX_INTERP_PASSES):
        new = resolve(cfg)
        if new == cfg:
            return new
        cfg = new
    raise ConfigError("unresolved ${...} references (cycle?)")


def _apply_environment(cfg: dict) -> None:
    on_kaggle = is_kaggle()
    paths = cfg.setdefault("paths", {})
    for key, env in (("data_dir", "URDU_LLM_DATA_DIR"), ("output_dir", "URDU_LLM_OUTPUT_DIR")):
        if os.environ.get(env):
            paths[key] = os.environ[env]
        elif on_kaggle and key in paths and not os.path.isabs(str(paths[key])):
            paths[key] = f"/kaggle/working/{paths[key]}"
        if key in paths and not os.path.isabs(str(paths[key])):
            paths[key] = str((REPO_ROOT / paths[key]).resolve())
    if os.environ.get("HF_USERNAME") and isinstance(cfg.get("hub"), dict):
        cfg["hub"]["username"] = os.environ["HF_USERNAME"]


def parse_overrides(overrides: Iterable[str]) -> list[tuple[str, Any]]:
    parsed = []
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"override '{item}' must look like key.sub=value")
        key, raw = item.split("=", 1)
        parsed.append((key.strip(), _yaml_load(raw)))
    return parsed


def load_config(path: str | os.PathLike, overrides: Iterable[str] = ()) -> dict:
    """Load ``path`` (with its ``_base_`` chain), apply env + CLI overrides, interpolate."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    cfg = _load_with_bases(path)
    _apply_environment(cfg)
    for key, value in parse_overrides(overrides):
        set_by_path(cfg, key, value)
    cfg = _interpolate(cfg)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def dump_config(cfg: dict, path: str | os.PathLike) -> None:
    """Write the fully resolved config next to a run's outputs (reproducibility)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)


def is_kaggle() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").is_dir()
