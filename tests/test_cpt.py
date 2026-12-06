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
