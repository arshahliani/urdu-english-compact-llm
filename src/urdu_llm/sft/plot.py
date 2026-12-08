"""Loss curves for SFT runs and the Q2 comparison (CPT->SFT vs base->SFT).

    python -m urdu_llm.sft.plot outputs/sft_from_cpt                       # one run
    python -m urdu_llm.sft.plot --compare outputs/sft_from_cpt outputs/sft_from_base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..cpt.plot_curves import FIG_DIR, GRID, NEUTRAL, TEXT, _style

CPT_COLOR, BASE_COLOR = "#257de0", "#f47230"


def _history(run_dir: Path) -> list[dict]:
    return json.loads((Path(run_dir) / "log_history.json").read_text(encoding="utf-8"))


def plot_sft_run(run_dir: str | Path, out: str | Path | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    h = _history(run_dir)
    train = [(e["step"], e["loss"]) for e in h if "loss" in e]
    val = [(e["step"], e["eval_loss"]) for e in h if "eval_loss" in e]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    if train:
        ax.plot(*zip(*train), color=NEUTRAL, linewidth=1.2, label="training loss (assistant tokens)")
    if val:
        ax.plot(*zip(*val), color=CPT_COLOR, linewidth=2, marker="o", markersize=4, label="validation loss")
    ax.set_title(f"{run_dir.name}: SFT loss", color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlabel("optimizer step", color=NEUTRAL)
    ax.set_ylabel("cross-entropy (nats / token)", color=NEUTRAL)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    out = Path(out) if out else run_dir / "loss_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_compare(cpt_dir: Path, base_dir: Path, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.8))
    for d, color, label in ((cpt_dir, CPT_COLOR, "CPT → SFT"), (base_dir, BASE_COLOR, "base → SFT")):
        val = [(e["step"], e["eval_loss"]) for e in _history(d) if "eval_loss" in e]
        if val:
            x, y = zip(*val)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4, label=f"{label} (final {y[-1]:.3f})")
    ax.set_title("SFT validation loss (bilingual val set)", color=TEXT, fontsize=11, fontweight="bold")
    ax.set_xlabel("optimizer step", color=NEUTRAL)
    ax.set_ylabel("cross-entropy (nats / token)", color=NEUTRAL)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.compare:
        print(plot_compare(a.runs[0], a.runs[1], a.out or FIG_DIR / "sft_q2_val_loss.png"))
    else:
        for r in a.runs:
            print(plot_sft_run(r, a.out))


if __name__ == "__main__":
    main()
