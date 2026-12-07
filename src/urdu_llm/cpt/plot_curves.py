"""Loss-curve figures for CPT runs (report figures).

    python -m urdu_llm.cpt.plot_curves outputs/cpt_u70                 # one run
    python -m urdu_llm.cpt.plot_curves --ablation outputs/cpt_abl_u*   # Q1 comparison

``plot_run`` draws training loss and the Urdu / English validation loss
(evaluated at step 0 = base model, then every ``eval_steps``) against tokens seen.
``plot_ablation`` draws validation perplexity against the Urdu share of the mix,
with the base model (step-0 evaluation of the same sets) as a reference line.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

URDU, ENGLISH, NEUTRAL = "#257de0", "#f47230", "#666666"
TEXT, GRID = "#191919", "#e6e6e6"
FIG_DIR = Path(__file__).resolve().parents[3] / "report" / "figures"


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=NEUTRAL, labelsize=9)
    try:
        ax.ticklabel_format(axis="y", useOffset=False)
    except AttributeError:  # categorical y axis (horizontal bars)
        pass


def _load(run_dir: Path) -> tuple[list[dict], dict]:
    history = json.loads((run_dir / "log_history.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return history, metrics


def plot_run(run_dir: str | Path, out: str | Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    history, metrics = _load(run_dir)
    tps = metrics["tokens_per_step"]
    train = [(e["step"] * tps / 1e6, e["loss"]) for e in history if "loss" in e and "step" in e]
    ev = {lang: [(e["step"] * tps / 1e6, e[f"eval_{lang}_loss"]) for e in history if f"eval_{lang}_loss" in e]
          for lang in ("urdu", "english")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    if train:
        x, y = zip(*train)
        ax.plot(x, y, color=NEUTRAL, linewidth=1.5)
    ax.set_title("Training loss (mixed Urdu + English)", color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlabel("training tokens (millions)", color=NEUTRAL)
    ax.set_ylabel("cross-entropy (nats / token)", color=NEUTRAL)
    _style(ax)

    ax = axes[1]
    for lang, color in (("urdu", URDU), ("english", ENGLISH)):
        if not ev[lang]:
            continue
        x, y = zip(*ev[lang])
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4,
                label=f"{lang.capitalize()} val (PPL {math.exp(y[0]):.1f} → {math.exp(y[-1]):.1f})")
        ax.annotate(lang.capitalize(), (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    color=TEXT, fontsize=9, va="center")
    ax.set_title("Validation loss (step 0 = base model)", color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlabel("training tokens (millions)", color=NEUTRAL)
    ax.legend(frameon=False, fontsize=9, loc="best")
    _style(ax)
    fig.suptitle(f"{metrics['run_name']}: {metrics['mix']} mix", color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    out = Path(out) if out else run_dir / "loss_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_ablation(run_dirs: list[Path], out: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for d in run_dirs:
        _, m = _load(Path(d))
        rows.append((100 * m["urdu_ratio"], m))
    rows.sort(key=lambda r: r[0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, lang, color in ((axes[0], "urdu", URDU), (axes[1], "english", ENGLISH)):
        key = f"val_{lang}_ppl"  # same split as the step-0 base-model value
        xs = [r[0] for r in rows if key in r[1]["final"]]
        ys = [r[1]["final"][key] for r in rows if key in r[1]["final"]]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                        color=TEXT, fontsize=9)
        before = rows[0][1].get("before", {}).get(f"eval_{lang}_ppl")
        if before:
            ax.axhline(before, color=NEUTRAL, linestyle="--", linewidth=1)
            ax.annotate(f"base model {before:.2f}", (xs[0], before), xytext=(0, 4),
                        textcoords="offset points", color=NEUTRAL, fontsize=8)
        ax.set_title(f"{lang.capitalize()} validation perplexity", color=TEXT, fontsize=11, fontweight="bold")
        ax.set_xlabel("Urdu share of CPT tokens (%)", color=NEUTRAL)
        ax.set_xticks(xs)
        _style(ax)
    axes[0].set_ylabel("perplexity (lower is better)", color=NEUTRAL)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.ablation:
        print(plot_ablation(args.runs, args.out or FIG_DIR / "cpt_ablation_ppl.png"))
    else:
        for r in args.runs:
            print(plot_run(r, args.out))


if __name__ == "__main__":
    main()
