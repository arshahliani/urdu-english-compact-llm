"""Unit tests for Stage 2 helpers (no GPU / model download needed)."""
import json

import numpy as np

from urdu_llm.config import REPO_ROOT, load_config
from urdu_llm.cpt.data import BlockDataset, pack_token_stream


def test_pack_token_stream_adds_eos_and_drops_remainder():
    blocks = pack_token_stream([[1, 2, 3], [4, 5], [6, 7, 8, 9]], eos_id=0, seq_len=4)
    # stream: 1 2 3 0 4 5 0 6 7 8 9 0  -> 3 full blocks
    assert blocks.tolist() == [[1, 2, 3, 0], [4, 5, 0, 6], [7, 8, 9, 0]]
    assert pack_token_stream([[1]], eos_id=0, seq_len=4).shape == (0, 4)


def test_block_dataset_labels_equal_inputs():
    pytest = __import__("pytest")
    pytest.importorskip("torch")
    ds = BlockDataset(np.arange(12, dtype=np.uint32).reshape(3, 4), limit=2)
    assert len(ds) == 2
    item = ds[1]
    assert item["input_ids"].tolist() == [4, 5, 6, 7] == item["labels"].tolist()
    assert int(item["attention_mask"].sum()) == 4


def test_cpt_configs_are_controlled_ablations():
    """Q1 runs must differ ONLY in the mix / Urdu share (and run name)."""
    cfgs = {u: load_config(REPO_ROOT / "configs" / "cpt" / f"cpt_abl_u{u}.yaml") for u in (50, 70, 90, 100)}
    ref = json.dumps({**cfgs[50], "run_name": None, "_config_path": None, "data": {**cfgs[50]["data"], "mix": None, "urdu_ratio": None}},
                     sort_keys=True)
    for u, c in cfgs.items():
        assert c["data"]["mix"] == f"u{u}" and abs(c["data"]["urdu_ratio"] - u / 100) < 1e-9
        assert c["train"]["token_budget"] == 20_000_000 and c["merge"] is False
        same = json.dumps({**c, "run_name": None, "_config_path": None, "data": {**c["data"], "mix": None, "urdu_ratio": None}},
                          sort_keys=True)
        assert same == ref
    main = load_config(REPO_ROOT / "configs" / "cpt" / "cpt_u70.yaml")
    assert main["merge"] is True and main["data"]["urdu_ratio"] == 0.7
    assert main["train"]["tokens_per_step"] % (main["train"]["per_device_batch_size"] * main["model"]["max_seq_len"]) == 0


def test_old_torchao_is_hidden_from_peft(monkeypatch):
    """Kaggle ships torchao 0.10, which makes peft raise ImportError on get_peft_model."""
    import importlib.metadata as md

    pytest = __import__("pytest")
    pytest.importorskip("peft")
    import peft.import_utils as iu
    import peft.tuners.lora.torchao as lt

    from urdu_llm.utils import disable_incompatible_torchao

    real_version = md.version
    monkeypatch.setattr(md, "version", lambda name: "0.10.0" if name == "torchao" else real_version(name))
    monkeypatch.setattr(iu, "is_torchao_available", lambda: (_ for _ in ()).throw(ImportError("old torchao")))
    monkeypatch.setattr(lt, "is_torchao_available", iu.is_torchao_available)
    disable_incompatible_torchao()
    assert iu.is_torchao_available() is False and lt.is_torchao_available() is False


def test_t4_uses_fp16_not_emulated_bf16(monkeypatch):
    torch = __import__("pytest").importorskip("torch")
    from urdu_llm.utils import resolve_precision

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # what a T4 reports
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    assert resolve_precision("auto") == "fp16"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 0))
    assert resolve_precision("auto") == "bf16"
