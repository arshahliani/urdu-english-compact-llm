"""Stage 4c - aggregate all evaluation results into tables, figures and a summary.

    python -m urdu_llm.eval.report --config configs/eval/eval.yaml

Reads ``<results_dir>/{ppl_*.json, gen_*.jsonl, judge.jsonl}`` and writes
``report/results/eval_summary.{json,md}`` and ``report/figures/eval_*.png``.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from ..config import REPO_ROOT, load_config
from ..utils import get_logger, read_jsonl

log = get_logger("urdu_llm.eval.report")
OUT = REPO_ROOT / "report" / "results"
FIG = REPO_ROOT / "report" / "figures"
LABEL = {"qwen_base": "Qwen2.5-0.5B (base)", "qwen_instruct": "Instruct, our prompt",
         "qwen_instruct_native": "Instruct, own prompt", "cpt_u70": "CPT (ours)",
         "sft_from_base": "base → SFT (Q2)", "sft_from_cpt": "CPT → SFT (final)"}
# fixed colour per model (identity, never rank)
COLOR = {"qwen_base": "#257de0", "qwen_instruct": "#f47230", "qwen_instruct_native": "#8b6fd6",
         "sft_from_base": "#00b894", "sft_from_cpt": "#f2a600", "cpt_u70": "#ee7fac"}
PPL_LABEL = {**LABEL, "qwen_instruct": "Qwen2.5-0.5B-Instruct"}   # perplexity does not depend on the prompt
MODEL_ORDER = ["qwen_base", "qwen_instruct", "qwen_instruct_native", "sft_from_base", "sft_from_cpt"]


def chrf(hyp: str, ref: str) -> float:
    import sacrebleu

    return sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score   # chrF++


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def judge_agreement(a_rows: list[dict], b_rows: list[dict], crit: list[str]) -> dict:
    """Agreement of two judges on the (prompt, order) pairs both judged: Pearson r of per-answer overall
    scores, and how often they order a pair of answers the same way (ties excluded)."""
    import itertools

    a = {(r["id"], r["order"]): r["scores"] for r in a_rows}
    b = {(r["id"], r["order"]): r["scores"] for r in b_rows}
    xs, ys, same, pairs = [], [], 0, 0
    for key in a.keys() & b.keys():
        oa = {m: mean(v[c] for c in crit) for m, v in a[key].items()}
        ob = {m: mean(v[c] for c in crit) for m, v in b[key].items()}
        for m in oa:
            xs.append(oa[m])
            ys.append(ob[m])
        for m1, m2 in itertools.combinations(sorted(oa), 2):
            da, db = oa[m1] - oa[m2], ob[m1] - ob[m2]
            if da and db:
                pairs += 1
                same += (da > 0) == (db > 0)
    n = len(xs)
    if n < 3:
        return {"shared_judgements": len(a.keys() & b.keys())}
    mx, my = mean(xs), mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return {"shared_judgements": len(a.keys() & b.keys()), "pearson_r": cov / (sx * sy) if sx and sy else float("nan"),
            "pair_order_agreement": same / pairs if pairs else float("nan"), "compared_pairs": pairs}


def aggregate(cfg: dict) -> dict:
    res = Path(cfg["results_dir"])
    crit = cfg["judge"]["criteria"]
    out: dict = {"perplexity": {}, "generation": {}, "judge": {}, "pairwise": {}}
    for p in sorted(res.glob("ppl_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out["perplexity"][d["model"]] = {k: d[k]["ppl"] for k in ("urdu", "english") if k in d}

    gens = {}
    for p in sorted(res.glob("gen_*.jsonl")):
        rows = list(read_jsonl(p))
        m = rows[0]["model"]
        gens[m] = rows
        g = {"language_consistency": mean(r["language_ok"] for r in rows),
             "stop_rate": mean(r["stopped"] for r in rows),
             "mean_new_tokens": mean(r["new_tokens"] for r in rows)}
        for task in ("qa", "summarization", "translation"):
            scored = [chrf(r["answer"], r["reference"]) for r in rows
                      if r["task"] == task and r.get("reference") and not r.get("open")]
            g[f"chrf_{task}"] = mean(scored)
        for lang in ("ur", "en"):
            g[f"language_consistency_{lang}"] = mean(r["language_ok"] for r in rows if r["expected_lang"] == lang)
        out["generation"][m] = g

    jpath = res / "judge.jsonl"
    if jpath.exists():
        judged = list(read_jsonl(jpath))
        if judged:   # keep only rows judged with the latest model set (a re-judge with more models appends)
            latest = sorted(judged[-1]["scores"])
            judged = [r for r in judged if sorted(r["scores"]) == latest]
        by_judge = defaultdict(list)
        for r in judged:
            by_judge[r["judge"]].append(r)
        if by_judge:   # primary judge = the one with most judgements; others only for agreement
            primary = max(by_judge, key=lambda j: len(by_judge[j]))
            out["judge_agreement"] = {j: judge_agreement(by_judge[primary], rows, crit)
                                      for j, rows in by_judge.items() if j != primary}
            judged = by_judge[primary]
        out["judge_model"] = judged[0]["judge"] if judged else None
        per_item: dict = defaultdict(lambda: defaultdict(list))          # (id) -> model -> [overall per order]
        cells: dict = defaultdict(lambda: defaultdict(list))             # model -> key -> scores
        meta = {}
        for r in judged:
            meta[r["id"]] = (r["task"], r["expected_lang"])
            for m, s in r["scores"].items():
                overall = mean(s[c] for c in crit)
                per_item[r["id"]][m].append(overall)
                cells[m]["overall"].append(overall)
                cells[m][f"overall_{r['expected_lang']}"].append(overall)
                cells[m][f"overall_{r['task']}"].append(overall)
                for c in crit:
                    cells[m][c].append(s[c])
        out["judge"] = {m: {k: mean(v) for k, v in d.items()} for m, d in cells.items()}
        # pairwise wins from per-prompt mean scores (both orders averaged)
        models = sorted(cells)
        for a in models:
            for b in models:
                if a >= b:
                    continue
                w = l = t = 0
                for pid, d in per_item.items():
                    if a in d and b in d:
                        sa, sb = mean(d[a]), mean(d[b])
                        w, l, t = w + (sa > sb), l + (sa < sb), t + (sa == sb)
                out["pairwise"][f"{a} vs {b}"] = {"wins": w, "losses": l, "ties": t,
                                                   "win_rate": (w + 0.5 * t) / max(1, w + l + t)}
        out["n_judged_prompts"] = len(per_item)
    return out


def figures(summary: dict) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..cpt.plot_curves import GRID, NEUTRAL, TEXT, _style

    paths = []
    judge = summary.get("judge") or {}
    models = [m for m in MODEL_ORDER if m in judge]
    if models:
        groups = [("overall_ur", "Urdu prompts"), ("overall_en", "English prompts"),
                  ("overall_qa", "QA"), ("overall_summarization", "Summarisation"), ("overall_translation", "Translation")]
        fig, ax = plt.subplots(figsize=(10, 3.9))
        width = 0.8 / len(models)
        for i, m in enumerate(models):
            xs = [g + (i - (len(models) - 1) / 2) * width for g in range(len(groups))]
            ys = [judge[m].get(k, float("nan")) for k, _ in groups]
            ax.bar(xs, ys, width=width - 0.03, color=COLOR[m], label=LABEL[m], zorder=3)
            for x, y in zip(xs, ys):
                if not math.isnan(y):
                    ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center",
                                fontsize=7, color=TEXT)
        ax.set_xticks(range(len(groups)), [g for _, g in groups])
        ax.set_ylim(0, 10.5)
        ax.set_ylabel("judge score (1-10, mean of 4 criteria)", color=NEUTRAL)
        ax.set_title(f"LLM-as-a-judge ({summary.get('judge_model')}) on {summary.get('n_judged_prompts')} bilingual prompts", color=TEXT,
                     fontsize=11, fontweight="bold")
        ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.12))
        _style(ax)
        fig.tight_layout()
        p = FIG / "eval_judge_scores.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    ppl = summary.get("perplexity") or {}
    pm = [m for m in ["qwen_base", "qwen_instruct", "cpt_u70", "sft_from_base", "sft_from_cpt"] if m in ppl]
    if pm:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, lang in zip(axes, ("urdu", "english")):
            ys = [ppl[m].get(lang, float("nan")) for m in pm]
            colors = [COLOR[m] for m in pm]
            ax.barh(range(len(pm)), ys, color=colors, height=0.6, zorder=3)
            for k, y in enumerate(ys):
                ax.annotate(f"{y:.2f}", (y, k), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=8, color=TEXT)
            ax.set_yticks(range(len(pm)), [PPL_LABEL[m] for m in pm])
            ax.invert_yaxis()
            ax.set_title(f"{lang.capitalize()} held-out perplexity", color=TEXT, fontsize=11, fontweight="bold")
            ax.set_xlabel("perplexity (lower is better)", color=NEUTRAL)
            _style(ax)
            ax.grid(axis="x", color=GRID)
            ax.grid(axis="y", visible=False)
        fig.tight_layout()
        p = FIG / "eval_perplexity.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def markdown(summary: dict) -> str:
    L = ["# Evaluation summary", ""]
    if summary.get("judge_model"):
        L += [f"Judge: `{summary['judge_model']}`, {summary.get('n_judged_prompts')} prompts.", ""]
    ppl = summary["perplexity"]
    if ppl:
        L += ["## Perplexity (held-out, sliding window 1,024 / stride 512)", "",
              "| Model | Urdu PPL | English PPL |", "|---|---:|---:|"]
        for m in ["qwen_base", "qwen_instruct", "cpt_u70", "sft_from_base", "sft_from_cpt"]:
            if m in ppl:
                L.append(f"| {PPL_LABEL[m]} | {ppl[m].get('urdu', float('nan')):.2f} | {ppl[m].get('english', float('nan')):.2f} |")
        L.append("")
    gen, judge = summary["generation"], summary.get("judge") or {}
    models = [m for m in MODEL_ORDER if m in gen]
    if models:
        L += ["## Generation on 60 bilingual prompts", "",
              "| Model | Judge overall | Urdu prompts | English prompts | Helpful | Correct | Fluent | Lang. (judge) "
              "| Lang. consistency (auto) | Stops | chrF++ QA | chrF++ summ. | chrF++ transl. |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in models:
            j, g = judge.get(m, {}), gen[m]
            f = lambda d, k, s=1: (f"{d[k] * s:.1f}" if k in d and not math.isnan(d[k]) else "—")
            L.append(f"| {LABEL[m]} | {f(j, 'overall')} | {f(j, 'overall_ur')} | {f(j, 'overall_en')} | "
                     f"{f(j, 'helpfulness')} | {f(j, 'correctness')} | {f(j, 'fluency')} | {f(j, 'language_consistency')} | "
                     f"{f(g, 'language_consistency', 100)} % | {f(g, 'stop_rate', 100)} % | {f(g, 'chrf_qa')} | "
                     f"{f(g, 'chrf_summarization')} | {f(g, 'chrf_translation')} |")
        L.append("")
    for j, ag in (summary.get("judge_agreement") or {}).items():
        if "pearson_r" in ag:
            L += [f"Second judge `{j}` on {ag['shared_judgements']} shared judgements: Pearson r = {ag['pearson_r']:.2f} "
                  f"(per-answer overall score); same preference on {100 * ag['pair_order_agreement']:.0f} % of "
                  f"{ag['compared_pairs']} answer pairs.", ""]
    if summary.get("pairwise"):
        L += [f"## Pairwise (per-prompt judge score, {summary.get('n_judged_prompts')} prompts, both answer orders)", "",
              "| Comparison | Wins | Losses | Ties | Win rate |", "|---|---:|---:|---:|---:|"]
        for k, v in summary["pairwise"].items():
            a, b = k.split(" vs ")
            L.append(f"| {LABEL[a]} vs {LABEL[b]} | {v['wins']} | {v['losses']} | {v['ties']} | {100 * v['win_rate']:.0f} % |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "eval" / "eval.yaml"))
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    summary = aggregate(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / "eval_summary.md").write_text(markdown(summary), encoding="utf-8")
    (Path(cfg["results_dir"]) / "eval_summary.md").write_text(markdown(summary), encoding="utf-8")  # pushed with results
    for p in figures(summary):
        log.info("figure %s", p)
    log.info("wrote %s", OUT / "eval_summary.md")


if __name__ == "__main__":
    main()
