from pathlib import Path

import pytest

from urdu_llm.config import REPO_ROOT, ConfigError, deep_merge, load_config

CONFIG_FILES = sorted((REPO_ROOT / "configs").rglob("*.yaml"))


def test_deep_merge_is_recursive_and_pure():
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    out = deep_merge(base, {"a": {"y": 3}, "c": 4})
    assert out == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 1}


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_every_config_loads_and_resolves(path: Path):
    cfg = load_config(path)
    text = repr(cfg)
    assert "${" not in text, "unresolved interpolation"
    assert cfg["model"]["base_id"] == "Qwen/Qwen2.5-0.5B"
    assert Path(cfg["paths"]["output_dir"]).is_absolute()


def test_q1_ablations_differ_only_in_mix():
    """Research question 1 must be a controlled experiment."""
    runs = {u: load_config(f"configs/cpt/cpt_abl_u{u}.yaml") for u in (50, 70, 90, 100)}
    ref = runs[70]
    for u, cfg in runs.items():
        assert cfg["data"]["urdu_ratio"] == pytest.approx(u / 100)
        assert cfg["train"] == ref["train"]
        assert cfg["lora"] == ref["lora"]
        assert cfg["project"]["seed"] == ref["project"]["seed"]


def test_main_cpt_replay_share_within_brief():
    cfg = load_config("configs/cpt/cpt_u70.yaml")
    assert 0.20 <= round(1 - cfg["data"]["urdu_ratio"], 6) <= 0.30


def test_q2_sft_runs_differ_only_in_init():
    """Research question 2: CPT->SFT vs direct SFT, everything else equal."""
    a = load_config("configs/sft/sft_from_cpt.yaml")
    b = load_config("configs/sft/sft_from_base.yaml")
    for key in ("data", "train", "lora", "project", "model"):
        assert a[key] == b[key], key
    assert a["init"]["model_path"].endswith("cpt_u70/merged")
    assert b["init"]["model_path"] == "Qwen/Qwen2.5-0.5B"


def test_cli_override_and_type_parsing():
    cfg = load_config("configs/cpt/cpt_u70.yaml", ["train.learning_rate=1e-4", "lora.r=16"])
    assert cfg["train"]["learning_rate"] == pytest.approx(1e-4)
    assert cfg["lora"]["r"] == 16


def test_env_overrides_output_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("URDU_LLM_OUTPUT_DIR", str(tmp_path))
    cfg = load_config("configs/sft/sft_from_cpt.yaml")
    assert cfg["init"]["model_path"] == f"{tmp_path}/cpt_u70/merged"


def test_bad_override_rejected():
    with pytest.raises(ConfigError):
        load_config("configs/base.yaml", ["no_equals_sign"])


def test_circular_base_detected(tmp_path):
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "a.yaml")


def test_scientific_notation_is_float(tmp_path):
    (tmp_path / "c.yaml").write_text("lr: 1e-4\nn: 3E5\nname: abc\n", encoding="utf-8")
    cfg = load_config(tmp_path / "c.yaml")
    assert cfg["lr"] == pytest.approx(1e-4) and isinstance(cfg["n"], float)
    assert cfg["name"] == "abc"
