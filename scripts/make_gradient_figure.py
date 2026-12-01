#!/usr/bin/env python3
"""Fig. 8 — the mechanism gradient (the paper's centerpiece figure).

Seven systems on one ruler (ECT-QA local_base, n=656 each; deepseek reader+judge, e5-large embedder,
paired-bootstrap 95% CIs). Values are read from the canonical artifacts at build time — no hardcoded
results — so the figure can never drift from the data (claims discipline).

Output: docs/figures/fig8_gradient.png (300dpi) + .pdf
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
OUT = REPO / "docs" / "figures"

# mechanism classes -> validated palette (dataviz skill: CVD-checked, labels give contrast relief)
C_FLAT, C_GRAPH, C_FILT, C_REF = "#2a78d6", "#c98500", "#199e70", "#6b7280"

RNG = np.random.default_rng(11)


def _ci(vals, nboot=10000):
    v = np.asarray(vals, float)
    boots = [np.mean(RNG.choice(v, len(v), replace=True)) for _ in range(nboot)]
    return float(np.mean(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _mode_scores(artifact, mode):
    rows = json.loads((DATA / artifact).read_text())["rows"]
    return [r[mode]["correct"] for r in rows if isinstance(r.get(mode), dict)]


def main():
    # (label, class-color, marker, artifact, mode)
    spec = [
        ("closed-book\n(no retrieval)",          C_REF,   "o", "tgrag_ectqa_closedbook_deepseek-chat.json", "closedbook"),
        ("flat retrieval\n(version-blind)",      C_FLAT,  "o", "tgrag_ectqa_vtext_deepseek_e5-large.json",  "naive"),
        ("HippoRAG 2\n(KG + PPR)",               C_GRAPH, "s", "tgrag_ectqa_hipporag_deepseek_e5-large.json", "hipporag"),
        ("LightRAG\n(entity graph, hybrid)",     C_GRAPH, "s", "tgrag_ectqa_lightrag_deepseek_e5-large.json", "lightrag"),
        ("flat + date-in-text\n(faithful NaiveRAG)", C_FLAT, "o", "tgrag_ectqa_vtext_deepseek_e5-large.json", "vtext"),
        ("TG-RAG\n(temporal KG + PPR)",          C_GRAPH, "s", "tgrag_ectqa_tgragfix_deepseek_e5-large.json", "tgrag"),
        ("temporal filter\n(no graph)",          C_FILT,  "D", "tgrag_ectqa_vtext_deepseek_e5-large.json",  "vaware"),
    ]
    rows = []
    for label, color, marker, art, mode in spec:
        m, lo, hi = _ci(_mode_scores(art, mode))
        rows.append((label, color, marker, m, lo, hi))
        print(f"  {mode:10s} {m:.3f} [{lo:.3f},{hi:.3f}]")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9.5,
        "axes.edgecolor": "#c9c9c4", "axes.linewidth": 0.8,
        "xtick.color": "#5b5b56", "ytick.color": "#2b2b28",
    })
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ys = np.arange(len(rows))[::-1]

    naive_mean = rows[1][3]
    ax.axvline(naive_mean, color="#c9c9c4", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate("flat baseline", xy=(naive_mean, ys[0] + 0.55), fontsize=7.5,
                color="#8a8a84", ha="center", va="bottom")

    for (label, color, marker, m, lo, hi), y in zip(rows, ys):
        open_marker = color == C_REF
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2,
                alpha=0.55 if open_marker else 1.0)
        ax.plot(m, y, marker, color="white" if open_marker else color,
                markeredgecolor=color, markeredgewidth=1.4, markersize=7.5, zorder=3)
        ax.annotate(f"{m:.2f}", xy=(hi + 0.012, y), va="center", fontsize=8.6,
                    color="#2b2b28", fontweight="bold")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(0.15, 0.88)
    ax.set_xlabel("answer accuracy (fact-level judge, n=656, 95% CI)", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececea", lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    # class legend (color + shape carry mechanism class; values are direct-labeled)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", color=C_FLAT, label="flat retrieval"),
        Line2D([], [], marker="s", ls="", color=C_GRAPH, label="graph system"),
        Line2D([], [], marker="D", ls="", color=C_FILT, label="temporal filter"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", color=C_REF, label="no retrieval"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, handletextpad=0.3,
              borderaxespad=0.2)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig8_gradient.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig8_gradient.pdf", bbox_inches="tight")
    print(f"wrote {OUT/'fig8_gradient.png'} + .pdf")


if __name__ == "__main__":
    raise SystemExit(main())
