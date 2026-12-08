"""Stage 4b - LLM-as-a-judge (Gemini) over the generated answers.

    python -m urdu_llm.eval.judge --config configs/eval/eval.yaml      # needs GEMINI_API_KEY

Listwise, blind judging: for each evaluation prompt the judge sees the question,
the expected answer language, the reference answer (when the prompt has one)
and the answers of ALL models at once, labelled "Answer 1..N" in a seeded
random order - model names are never shown. It returns 1-10 scores for
helpfulness, correctness, fluency and language consistency (plus a one-line
rationale) for every answer, as JSON. Every prompt is judged ``orders`` times
(default 2) with the answer order reversed, and scores are averaged, which
cancels the judge's position bias. Results are appended to
``<results_dir>/judge.jsonl`` immediately, so an interrupted run resumes where
it stopped (free-tier rate limits).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from ..config import REPO_ROOT, load_config
from ..utils import get_logger, get_secret, read_jsonl

log = get_logger("urdu_llm.eval.judge")
LANG_NAME = {"ur": "Urdu", "en": "English"}

RUBRIC = """You are a strict, impartial evaluator of a bilingual Urdu-English assistant.
Score EACH answer independently on four criteria, each an integer from 1 (very poor) to 10 (excellent):

- helpfulness: does it do what the user asked (answer the question / summarise in the requested length / translate)?
- correctness: is the content factually correct and faithful to the source text or reference? Penalise hallucinations.
- fluency: is it grammatical, natural, well-formed {lang} without repetition, garbage tokens or unrelated text?
- language_consistency: is the WHOLE answer written in {lang} (the required answer language)? 10 = entirely {lang};
  1 = mostly another language. Quoted names or technical terms in another script are acceptable.

Rules: an empty, cut-off or rambling answer scores low on helpfulness and fluency. Do not reward length.
Judge answers only against the task, not against each other's style. The reference answer (if given) is one
acceptable answer, not the only one.

TASK TYPE: {task}
REQUIRED ANSWER LANGUAGE: {lang}
USER PROMPT:
<<<
{prompt}
>>>
{reference_block}
{answers_block}

Return ONLY a JSON object of the form
{{"1": {{"helpfulness": int, "correctness": int, "fluency": int, "language_consistency": int, "rationale": "one short sentence"}}, "2": {{...}}, ...}}
with one entry for every answer number above."""


def build_prompt(item: dict, answers: list[str]) -> str:
    ref = item.get("reference")
    ref_block = f"REFERENCE ANSWER:\n<<<\n{ref}\n>>>" if ref and not item.get("open") else "(no reference answer)"
    ans_block = "\n".join(f"ANSWER {i + 1}:\n<<<\n{a if a.strip() else '[empty answer]'}\n>>>"
                          for i, a in enumerate(answers))
    return RUBRIC.format(task=item["task"], lang=LANG_NAME[item["expected_lang"]], prompt=item["prompt"],
                         reference_block=ref_block, answers_block=ans_block)


def parse_scores(text: str, n: int, criteria: list[str]) -> dict[int, dict]:
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0) if m else text)
    out = {}
    for i in range(1, n + 1):
        row = data.get(str(i)) or data.get(i)
        if row is None:
            raise ValueError(f"judge output misses answer {i}")
        out[i] = {c: max(1, min(10, int(round(float(row[c]))))) for c in criteria}
        out[i]["rationale"] = str(row.get("rationale", ""))[:300]
    return out


PERMANENT = ("404", "NOT_FOUND", "400", "INVALID_ARGUMENT", "API_KEY_INVALID", "403", "PERMISSION_DENIED")


def is_permanent(err: Exception) -> bool:
    """Errors that retrying cannot fix (retired model, bad key, bad request) - quota/5xx are transient."""
    msg = str(err)
    return any(code in msg for code in PERMANENT) and "RESOURCE_EXHAUSTED" not in msg


def pick_model(client, candidates: list[str]) -> str:
    """First candidate that answers a one-word probe (Google retires model ids for new API keys)."""
    for name in candidates:
        try:
            client.models.generate_content(model=name, contents="Reply with the single word OK.")
            return name
        except Exception as e:  # noqa: BLE001
            log.warning("judge model %s unusable: %s", name, str(e)[:160])
            if not is_permanent(e):     # rate-limited but exists -> use it, the main loop backs off
                return name
    raise SystemExit(f"none of the judge models {candidates} is available for this API key")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "eval" / "eval.yaml"))
    ap.add_argument("--limit", type=int, help="judge only the first N prompts (testing)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    jc = cfg["judge"]
    res_dir = Path(cfg["results_dir"])
    models = [m for m, s in cfg["models"].items() if s.get("generate") and (res_dir / f"gen_{m}.jsonl").exists()]
    if len(models) < 2:
        raise SystemExit(f"need generations of >= 2 models in {res_dir}")
    gens = {m: {r["id"]: r for r in read_jsonl(res_dir / f"gen_{m}.jsonl")} for m in models}
    items = list(gens[models[0]].values())[: args.limit]

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=get_secret(jc["api_key_env"]))
    candidates = jc["model"] if isinstance(jc["model"], list) else [jc["model"]]
    judge_model = pick_model(client, candidates)
    out_path = res_dir / "judge.jsonl"
    # resume only rows judged with exactly this set of models (adding a model re-judges everything)
    done = {(r["id"], r["order"]) for r in read_jsonl(out_path)
            if sorted(r["scores"]) == sorted(models) and r["judge"] == judge_model} if out_path.exists() else set()
    interval = 60.0 / jc.get("requests_per_minute", 8)
    seed = cfg["project"]["seed"]
    log.info("judge=%s | models=%s | %d prompts x %d orders (%d already done)", judge_model, models, len(items),
             jc["orders"], len(done))

    last = 0.0
    failed = streak = 0
    for item in items:
        if streak >= 3:   # several prompts in a row exhausted every retry: the daily quota is used up
            log.error("3 prompts in a row failed - stopping (daily quota?); re-run eval_judge later to resume")
            break
        base_order = models[:]
        random.Random(f"{seed}-{item['id']}").shuffle(base_order)
        for k in range(jc["orders"]):
            if (item["id"], k) in done:
                continue
            order = base_order if k % 2 == 0 else base_order[::-1]
            prompt = build_prompt(item, [gens[m][item["id"]]["answer"] for m in order])
            for attempt in range(6):
                wait = interval - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
                last = time.time()
                try:
                    resp = client.models.generate_content(
                        model=judge_model, contents=prompt,
                        config=types.GenerateContentConfig(temperature=jc["temperature"],
                                                           response_mime_type="application/json"))
                    scores = parse_scores(resp.text or "", len(order), jc["criteria"])
                    break
                except Exception as e:  # rate limit / transient / malformed JSON -> back off and retry
                    if is_permanent(e):
                        raise SystemExit(f"judge request failed permanently: {str(e)[:300]}")
                    delay = min(120, 10 * 2 ** attempt)
                    log.warning("%s order %d attempt %d failed: %s -> retry in %ds", item["id"], k, attempt + 1,
                                str(e)[:200], delay)
                    time.sleep(delay)
            else:
                log.error("giving up on %s order %d", item["id"], k)
                failed += 1
                streak += 1
                continue
            streak = 0
            row = {"id": item["id"], "task": item["task"], "expected_lang": item["expected_lang"], "order": k,
                   "judge": judge_model,
                   "scores": {m: scores[i + 1] for i, m in enumerate(order)}, "positions": order}
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.info("%s order %d: %s", item["id"], k,
                     {m: sum(scores[i + 1][c] for c in jc["criteria"]) / len(jc["criteria"])
                      for i, m in enumerate(order)})
    judged = sum(1 for r in read_jsonl(out_path) if sorted(r["scores"]) == sorted(models)
                 and r["judge"] == judge_model) if out_path.exists() else 0
    log.info("judge finished: %d / %d judgements stored, %d failed (re-run to fill gaps)", judged,
             len(items) * jc["orders"], failed)
    if judged == 0:
        raise SystemExit("no judgements were produced")


if __name__ == "__main__":
    main()
