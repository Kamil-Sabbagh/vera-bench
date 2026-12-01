#!/usr/bin/env python3
"""Fig. 9 — Direction B per-category: TG-RAG native on VERA-Bench (full 36 games) vs fair-flat.

Reads games_bench/data/tgrag_verabench_full36.json (no hardcoded numbers). Paired-by-category
grouped dot plot in the same visual system as fig8 (validated palette; direct labels).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "games_bench" / "data" / "tgrag_verabench_full36.json"
OUT = REPO / "docs" / "figures"

C_FLAT, C_GRAPH = "#2a78d6", "#c98500"          # same classes as fig8 (validated)
ORDER = ["as_of_multi", "temporal_multi_hop", "temporal_cross_ref", "cross_ref", "change_multi", "stop_early"]
LABEL = {"as_of_multi": "point-in-time lookup", "temporal_multi_hop": "temporal multi-hop",
         "temporal_cross_ref": "temporal cross-ref", "cross_ref": "cross-ref",
         "change_multi": "change-tracking", "stop_early": "stop-early"}


def main():
    rows = json.loads(ART.read_text())["rows"]
    cats = {}
    for r in rows:
        if r["hit"] is None or r["system"] == "structured":
            continue
        d = cats.setdefault(r["cat"], {"fair-flat@5": [], "tgrag-graph": []})
        d[r["system"]].append(float(bool(r["hit"])))
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5,
                         "axes.edgecolor": "#c9c9c4", "axes.linewidth": 0.8})
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ys = np.arange(len(ORDER))[::-1]
    for cat, y in zip(ORDER, ys):
        f = np.mean(cats[cat]["fair-flat@5"]); t = np.mean(cats[cat]["tgrag-graph"])
        n = len(cats[cat]["fair-flat@5"])
        ax.plot([min(f, t), max(f, t)], [y, y], color="#dddcd6", lw=1.6, zorder=1)
        ax.plot(f, y, "o", color=C_FLAT, markersize=7.5, zorder=3)
        ax.plot(t, y, "s", color=C_GRAPH, markersize=7, zorder=3)
        # direct labels, offset away from each other; ties get ONE label on the left
        lo_v, hi_v = (t, f) if t < f else (f, t)
        if hi_v - lo_v < 0.02:
            ax.annotate(f"{hi_v:.2f}", xy=(lo_v - 0.02, y), ha="right", va="center", fontsize=8.2, color="#2b2b28")
        else:
            ax.annotate(f"{lo_v:.2f}", xy=(lo_v - 0.015, y), ha="right", va="center", fontsize=8.2, color="#2b2b28")
            ax.annotate(f"{hi_v:.2f}", xy=(hi_v + 0.015, y), ha="left", va="center", fontsize=8.2, color="#2b2b28")
        ax.annotate(f"n={n}", xy=(1.04, y), ha="left", va="center", fontsize=7.2, color="#8a8a84")
    ax.set_yticks(ys)
    ax.set_yticklabels([LABEL[c] for c in ORDER], fontsize=8.8)
    ax.set_xlim(0.25, 1.12)
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel("accuracy (deterministic scorer, per question category)", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#ececea", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_FLAT, label="fair-flat@5"),
                       Line2D([], [], marker="s", ls="", color=C_GRAPH, label="TG-RAG (native)")],
              loc="lower left", frameon=False, fontsize=8, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_directionb.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "fig9_directionb.pdf", bbox_inches="tight")
    print(f"wrote {OUT/'fig9_directionb.png'} + .pdf")


if __name__ == "__main__":
    raise SystemExit(main())
