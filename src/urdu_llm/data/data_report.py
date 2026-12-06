"""Dataset statistics, figures and the data card for the report.

    python -m urdu_llm.data.data_report --config configs/data/data.yaml

Reads data/stats/*.json (written by the build scripts) plus a sample of the
jsonl files, and writes
  report/figures/data_*.png   figures for the technical report
  report/DATA_CARD.md         data card: sources, licences, cleaning, sizes, mixes, SFT
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..config import REPO_ROOT, load_config
from ..utils import get_logger

log = get_logger("data_report")

# Reference categorical palette (fixed order, light mode) + text/grid inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
URDU_SOURCES = ["urdu_wikipedia", "express_news", "cc100_urdu", "ufal_urdu"]
SOURCE_LABEL = {"urdu_wikipedia": "Urdu Wikipedia", "express_news": "Express News (own crawl)",
                "cc100_urdu": "CC-100 Urdu (web)", "ufal_urdu": "UFAL Urdu", "english": "English replay",
                "fineweb_edu": "FineWeb-Edu", "english_wikipedia": "English Wikipedia"}


def _style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight"})


def _hbar(ax, labels, values, color, fmt):
    ys = range(len(labels))
    ax.barh(ys, values, color=color, height=0.6, edgecolor="white", linewidth=1)
    ax.set_yticks(list(ys), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    vmax = max(values) if values else 1
    for y, v in zip(ys, values):
        ax.text(v + vmax * 0.01, y, fmt(v), va="center", color=TEXT, fontsize=8)
    ax.set_xlim(0, vmax * 1.18)


def fig_cleaning(plt, ustats, out):
    steps = ustats["pipeline_steps"]
    removed = defaultdict(float)
    for s in ustats["sources"].values():
        for k, v in s["removed_bytes"].items():
            removed[k] += v / 2**20
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    labels = [s.split("_", 1)[1].replace("_", " ") for s in steps]
    _hbar(axes[0], labels, [removed.get(s, 0) for s in steps], SERIES[0], lambda v: f"{v:,.1f} MB")
    axes[0].set_title("Text removed by each cleaning step")
    axes[0].set_xlabel("MB removed (all sources)")

    names = [n for n in URDU_SOURCES if n in ustats["sources"]]
    raw = [ustats["sources"][n]["raw_bytes"] / 2**20 for n in names]
    kept = [sum(f["bytes"] for f in ustats["sources"][n]["final"].values()) / 2**20 for n in names]
    ys = range(len(names))
    ax = axes[1]
    ax.barh([y - 0.18 for y in ys], raw, height=0.34, color=SERIES[0], label="raw", edgecolor="white")
    ax.barh([y + 0.18 for y in ys], kept, height=0.34, color=SERIES[1], label="kept", edgecolor="white")
    for y, r, k in zip(ys, raw, kept):
        ax.text(k + max(raw) * 0.01, y + 0.18, f"{100 * k / max(r, 1e-9):.0f}% kept", va="center", fontsize=8,
                color=TEXT)
    ax.set_yticks(list(ys), [SOURCE_LABEL[n] for n in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(raw) * 1.25)
    ax.set_title("Raw vs cleaned size per source")
    ax.set_xlabel("MB of text")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_mixes(plt, data_dir, cfg, out):
    names = list(cfg["mixes"])
    parts = URDU_SOURCES + ["english"]
    shares = {p: [] for p in parts}
    totals = []
    for n in names:
        m = json.loads((data_dir / "mixes" / n / "manifest.json").read_text(encoding="utf-8"))
        tot = m["total_tokens"]
        totals.append(tot)
        eng = sum(v["tokens"] for k, v in m["by_source"].items() if k not in URDU_SOURCES)
        for p in parts:
            tok = eng if p == "english" else m["by_source"].get(p, {}).get("tokens", 0)
            shares[p].append(100 * tok / tot)
    fig, ax = plt.subplots(figsize=(9, 2.9))
    left = [0.0] * len(names)
    for i, p in enumerate(parts):
        ax.barh(names, shares[p], left=left, color=SERIES[i], height=0.6, edgecolor="white", linewidth=2,
                label=SOURCE_LABEL[p])
        left = [a + b for a, b in zip(left, shares[p])]
    for y, t in enumerate(totals):
        ax.text(101, y, f"{t / 1e6:.1f} M tokens", va="center", fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of training tokens (%)")
    ax.set_title("CPT data mixes: composition by source")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.45, -0.25), fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_lengths(plt, data_dir, out, n=4000):
    import numpy as np

    rng = random.Random(0)

    def sample(path):
        rows = [json.loads(l)["n_tokens"] for l in open(path, encoding="utf-8")]
        return rng.sample(rows, min(n, len(rows)))

    ur = sample(data_dir / "urdu_clean" / "train.jsonl")
    en = sample(data_dir / "english" / "train.jsonl")
    bins = np.logspace(1.5, 4.5, 40)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(ur, bins=bins, histtype="step", linewidth=2, color=SERIES[0], label=f"Urdu (median {np.median(ur):.0f})")
    ax.hist(en, bins=bins, histtype="step", linewidth=2, color=SERIES[1], label=f"English (median {np.median(en):.0f})")
    ax.set_xscale("log")
    ax.set_xlabel("document length (Qwen2.5 tokens, log scale)")
    ax.set_ylabel("documents (sample)")
    ax.set_title("Document length distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_sft(plt, sstats, out):
    tr = sstats["train"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    src = sorted(tr["by_source"].items(), key=lambda kv: -kv[1])
    _hbar(axes[0], [k for k, _ in src], [v for _, v in src], SERIES[0], lambda v: f"{v:,}")
    axes[0].set_title("SFT examples per source")
    tasks = sorted(tr["by_task"].items(), key=lambda kv: -kv[1])
    _hbar(axes[1], [k for k, _ in tasks], [v for _, v in tasks], SERIES[0], lambda v: f"{v:,}")
    ur = tr["by_expected_lang"].get("ur", 0)
    en = tr["by_expected_lang"].get("en", 0)
    axes[1].set_title(f"SFT examples per task (answers: {ur:,} Urdu / {en:,} English)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def write_card(cfg, ustats, estats, sstats, data_dir, path):
    L = ["# Data card - Urdu-English compact LLM", "",
         "Generated by `python -m urdu_llm.data.data_report` from the statistics written by the Stage 1 "
         "build scripts. Token counts use the Qwen2.5 tokenizer.", "", "## Urdu CPT corpus", "",
         "| Source | Genre | Licence | Raw MB | Kept docs | Kept tokens | Tokens/word |",
         "|---|---|---|---:|---:|---:|---:|"]
    src_cfg = {s["name"]: s for s in cfg["urdu"]["sources"]}
    for n, s in ustats["sources"].items():
        docs = sum(f["docs"] for f in s["final"].values())
        tok = sum(f["tokens"] for f in s["final"].values())
        words = sum(f["words"] for f in s["final"].values())
        L.append(f"| {SOURCE_LABEL.get(n, n)} | {src_cfg[n]['genre']} | {src_cfg[n]['licence']} | "
                 f"{s['raw_bytes'] / 2**20:,.1f} | {docs:,} | {tok:,} | {tok / max(words, 1):.2f} |")
    t = ustats["totals"]
    L += ["", "| Split | Documents | Words | Tokens | MB |", "|---|---:|---:|---:|---:|"]
    for split in ("train", "val", "heldout"):
        x = t.get(split, {"docs": 0, "words": 0, "tokens": 0, "bytes": 0})
        L.append(f"| {split} | {x['docs']:,} | {x['words']:,} | {x['tokens']:,} | {x['bytes'] / 2**20:,.1f} |")
    L += ["", "**Cleaning pipeline** (per document): markup stripping, mojibake repair, A1 Unicode normalisation, "
          "Urdu line filter, exact dedup, boilerplate-line removal, quality filters, MinHash-LSH near-dup removal "
          "(Jaccard >= 0.8 on word 5-grams), hash-based split (1 % held-out, 0.5 % validation).", "",
          "| Quality filter | Documents removed |", "|---|---:|"]
    qf = defaultdict(int)
    for s in ustats["sources"].values():
        for k, v in s["quality_fail"].items():
            qf[k] += v
    for k, v in sorted(qf.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v:,} |")
    nd = sum(s["removed_docs"].get("8_near_duplicates", 0) for s in ustats["sources"].values())
    ed = sum(s["removed_docs"].get("5_exact_duplicates", 0) for s in ustats["sources"].values())
    L += ["", f"Exact duplicates removed: {ed:,} documents. Near duplicates removed: {nd:,} documents.", ""]
    L += ["## English replay buffer", "", "| Source | Licence | Train tokens | Val tokens | Held-out tokens |",
          "|---|---|---:|---:|---:|"]
    for n, s in estats["sources"].items():
        sp = s["splits"]
        L.append(f"| {SOURCE_LABEL.get(n, n)} | {s['licence']} | {sp['train']['tokens']:,} | "
                 f"{sp['val']['tokens']:,} | {sp['heldout']['tokens']:,} |")
    L += ["", "## CPT mixes (nested: every ablation mix is a prefix of the same shuffled source pools)", "",
          "| Mix | Total tokens | Urdu share | Documents | Used by |", "|---|---:|---:|---:|---|"]
    used_by = {"u70_main": "cpt_u70 (main)", "u50": "cpt_abl_u50", "u70": "cpt_abl_u70", "u90": "cpt_abl_u90",
               "u100": "cpt_abl_u100"}
    for n in cfg["mixes"]:
        m = json.loads((data_dir / "mixes" / n / "manifest.json").read_text(encoding="utf-8"))
        L.append(f"| {n} | {m['total_tokens']:,} | {100 * m['actual_urdu_ratio']:.1f} % | {m['docs']:,} | "
                 f"{used_by.get(n, '')} |")
    tr = sstats["train"]
    L += ["", "## SFT dataset (ChatML)", "",
          f"Train: {tr['examples']:,} conversations ({tr['tokens']:,} tokens); validation: "
          f"{sstats['val']['examples']:,}. Expected answer language: "
          f"{tr['by_expected_lang'].get('ur', 0):,} Urdu / {tr['by_expected_lang'].get('en', 0):,} English.", "",
          "| Source | Licence | Examples |", "|---|---|---:|"]
    lic = sstats["licences"]
    for k, v in sorted(tr["by_source"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {lic.get(k.split('/')[0], '')} | {v:,} |")
    L += ["", "| Rejected because | Examples |", "|---|---:|"]
    for k, v in sorted(sstats["rejected"].items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v:,} |")
    L += ["", "## Known gaps and biases", "",
          "* News and web text dominate; formal, religious and political registers are over-represented compared "
          "with everyday conversational Urdu.",
          "* UFAL text is shuffled sentences, so its pseudo-documents have no discourse structure (lowest mix "
          "weight, 10 %).",
          "* Urdu Wikipedia contains many short, template-generated articles; most are removed by the 50-word "
          "minimum, but the remaining ones still skew towards geography and biographies.",
          "* Several Urdu SFT sources are machine-generated or machine-translated; translation-ese and occasional "
          "factual errors are expected.",
          "* Roman Urdu (Urdu in Latin script) is deliberately excluded from CPT; the model is not expected to handle it well.",
          "* Express News text is used for non-commercial research only and is not redistributed.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/data.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    data_dir = Path(cfg["paths"]["data_dir"])
    figs = REPO_ROOT / "report" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    load = lambda n: json.loads((data_dir / "stats" / n).read_text(encoding="utf-8"))  # noqa: E731
    ustats, estats, sstats = load("urdu_corpus_stats.json"), load("english_replay_stats.json"), load("sft_stats.json")
    fig_cleaning(plt, ustats, figs / "data_cleaning.png")
    fig_mixes(plt, data_dir, cfg, figs / "data_mixes.png")
    fig_lengths(plt, data_dir, figs / "data_doc_lengths.png")
    fig_sft(plt, sstats, figs / "data_sft.png")
    write_card(cfg, ustats, estats, sstats, data_dir, REPO_ROOT / "report" / "DATA_CARD.md")
    log.info("figures -> %s ; data card -> report/DATA_CARD.md", figs)


if __name__ == "__main__":
    main()
