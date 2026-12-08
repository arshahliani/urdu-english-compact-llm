"""Unit tests for Stage 3 helpers (no model download)."""
import json
from collections import Counter

from urdu_llm.config import REPO_ROOT, load_config
from urdu_llm.sft.train import length_grouped_order, pick_sample_prompts


def test_length_grouped_order_is_a_permutation_with_homogeneous_batches():
    import random

    rng = random.Random(0)
    lengths = [rng.randint(20, 1024) for _ in range(1000)]
    order = length_grouped_order(lengths, batch_size=4, seed=1)
    assert sorted(order) == list(range(1000))
    spread = [max(lengths[i] for i in order[k:k + 4]) - min(lengths[i] for i in order[k:k + 4])
              for k in range(0, 1000, 4)]
    rand_spread = [max(lengths[k:k + 4]) - min(lengths[k:k + 4]) for k in range(0, 1000, 4)]
    assert sum(spread) < 0.2 * sum(rand_spread)          # far less padding than random batches
    assert order != length_grouped_order(lengths, batch_size=4, seed=2)   # different per epoch


def test_sample_prompts_cover_every_task_and_language():
    picked = pick_sample_prompts(12, seed=42)
    assert len(picked) == 12 and len({p["id"] for p in picked}) == 12
    assert set(Counter((p["task"], p["expected_lang"]) for p in picked).values()) == {2}


def test_q2_runs_differ_only_in_starting_weights():
    a = load_config(REPO_ROOT / "configs" / "sft" / "sft_from_cpt.yaml")
    b = load_config(REPO_ROOT / "configs" / "sft" / "sft_from_base.yaml")

    def strip(c):
        c = json.loads(json.dumps(c))
        for k in ("run_name", "init", "_config_path"):
            c.pop(k, None)
        c["hub_push"].pop("merged_suffix")
        return c

    assert strip(a) == strip(b)
    assert a["init"]["model_path"].endswith("cpt_u70/merged") and b["init"]["model_path"] == "Qwen/Qwen2.5-0.5B"
    assert a["data"]["assistant_only_loss"] and not a["data"]["packing"]
