"""Evaluation helpers: judge parsing/prompting, sliding-window perplexity, aggregation."""
import json
import math

import pytest

from urdu_llm.eval.judge import build_prompt, parse_scores
from urdu_llm.eval.report import aggregate, markdown

CRIT = ["helpfulness", "correctness", "fluency", "language_consistency"]


def test_parse_scores_clamps_and_tolerates_wrapping():
    text = 'Sure:\n{"1": {"helpfulness": 11, "correctness": 7.6, "fluency": 0, "language_consistency": 10, ' \
           '"rationale": "ok"}, "2": {"helpfulness": 3, "correctness": 3, "fluency": 3, "language_consistency": 3}}'
    s = parse_scores(text, 2, CRIT)
    assert s[1] == {"helpfulness": 10, "correctness": 8, "fluency": 1, "language_consistency": 10, "rationale": "ok"}
    assert s[2]["fluency"] == 3
    with pytest.raises(ValueError):
        parse_scores('{"1": {"helpfulness": 1, "correctness": 1, "fluency": 1, "language_consistency": 1}}', 2, CRIT)


def test_build_prompt_is_blind_and_hides_open_references():
    item = {"task": "qa", "expected_lang": "ur", "prompt": "Q?", "reference": "REF", "open": False}
    p = build_prompt(item, ["a", ""])
    assert "REF" in p and "ANSWER 2" in p and "[empty answer]" in p and "Urdu" in p
    assert "REF" not in build_prompt({**item, "open": True}, ["a", "b"])


class _UniformLM:
    """Stand-in model: uniform next-token distribution over V tokens -> perplexity exactly V."""
    V = 50

    def __call__(self, input_ids):
        import torch

        class Out:
            logits = torch.zeros(*input_ids.shape, self.V)
        return Out()


class _Tok:
    def convert_tokens_to_ids(self, t):
        return 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % 40) for c in text]}


def test_sliding_window_scores_every_token_once(tmp_path):
    pytest.importorskip("torch")
    from urdu_llm.eval.run import sliding_window_ppl

    f = tmp_path / "d.jsonl"
    f.write_text("\n".join(json.dumps({"text": "x" * n}) for n in (300, 500, 700)), encoding="utf-8")
    r = sliding_window_ppl(_UniformLM(), _Tok(), f, "cpu", max_len=256, stride=128, max_tokens=10_000, batch_size=3)
    assert r["tokens"] == 1503 - 1          # 1,500 chars + 3 EOS, all but the first token scored once
    assert r["ppl"] == pytest.approx(_UniformLM.V, rel=1e-5)


def test_aggregate_and_markdown(tmp_path):
    pytest.importorskip("sacrebleu")
    res = tmp_path / "eval"
    res.mkdir()
    (res / "ppl_qwen_base.json").write_text(json.dumps({"model": "qwen_base", "urdu": {"ppl": 14.0},
                                                        "english": {"ppl": 15.0}}))
    for m, ans in (("qwen_base", "wrong"), ("sft_from_cpt", "Islamabad is the capital.")):
        with open(res / f"gen_{m}.jsonl", "w", encoding="utf-8") as fh:
            for i, lang in enumerate(("en", "ur")):
                fh.write(json.dumps({"model": m, "id": f"q{i}", "task": "qa", "expected_lang": lang,
                                     "reference": "Islamabad is the capital.", "open": False, "answer": ans,
                                     "language_ok": m == "sft_from_cpt", "stopped": True, "new_tokens": 5}) + "\n")
    with open(res / "judge.jsonl", "w", encoding="utf-8") as fh:
        for i, lang in enumerate(("en", "ur")):
            for k in range(2):
                fh.write(json.dumps({"id": f"q{i}", "task": "qa", "expected_lang": lang, "order": k, "judge": "g",
                                     "scores": {"qwen_base": dict.fromkeys(CRIT, 2),
                                                "sft_from_cpt": dict.fromkeys(CRIT, 8)}}) + "\n")
    cfg = {"results_dir": str(res), "judge": {"criteria": CRIT}}
    s = aggregate(cfg)
    assert s["perplexity"]["qwen_base"] == {"urdu": 14.0, "english": 15.0}
    assert s["generation"]["sft_from_cpt"]["language_consistency"] == 1.0
    assert s["generation"]["sft_from_cpt"]["chrf_qa"] == pytest.approx(100.0)
    assert s["generation"]["qwen_base"]["chrf_qa"] < 30
    assert math.isnan(s["generation"]["qwen_base"]["chrf_translation"])
    assert s["judge"]["sft_from_cpt"]["overall_ur"] == 8 and s["judge"]["qwen_base"]["overall"] == 2
    assert s["pairwise"]["qwen_base vs sft_from_cpt"] == {"wins": 0, "losses": 2, "ties": 0, "win_rate": 0.0}
    md = markdown(s)
    assert "CPT → SFT (final)" in md and "| 8.0 |" in md


def test_judge_model_probe_and_permanent_errors():
    from urdu_llm.eval.judge import is_permanent, pick_model

    class Models:
        def generate_content(self, model, contents):
            if model == "retired":
                raise RuntimeError("404 NOT_FOUND. This model is no longer available to new users")
            if model == "busy":
                raise RuntimeError("429 RESOURCE_EXHAUSTED quota")
            return "OK"

    class Client:
        models = Models()

    assert pick_model(Client(), ["retired", "good"]) == "good"
    assert pick_model(Client(), ["retired", "busy", "good"]) == "busy"     # exists, only rate-limited
    with pytest.raises(SystemExit):
        pick_model(Client(), ["retired"])
    assert is_permanent(RuntimeError("404 NOT_FOUND")) and not is_permanent(RuntimeError("429 RESOURCE_EXHAUSTED"))


def test_judge_agreement_identical_and_reversed():
    from urdu_llm.eval.report import judge_agreement

    def rows(sc):
        return [{"id": f"q{i}", "order": 0, "scores": {m: dict.fromkeys(CRIT, v) for m, v in s.items()}}
                for i, s in enumerate(sc)]
    a = rows([{"x": 2, "y": 8, "z": 5}, {"x": 9, "y": 1, "z": 4}])
    same = judge_agreement(a, a, CRIT)
    assert same["pearson_r"] == pytest.approx(1.0) and same["pair_order_agreement"] == 1.0
    flipped = judge_agreement(a, rows([{"x": 8, "y": 2, "z": 5}, {"x": 1, "y": 9, "z": 6}]), CRIT)
    assert flipped["pair_order_agreement"] == 0.0
