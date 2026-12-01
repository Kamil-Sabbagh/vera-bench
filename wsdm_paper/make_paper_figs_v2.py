#!/usr/bin/env python3
"""Paper figures v2 — one visual system across all five figures.

Palette validated with the dataviz six-checks validator (light surface #fcfcfb):
  BLUE #2a78d6 flat/fair retrieval · AMBER #b07700 graph/structured systems (darkened
  from #c98500 to clear 3:1 contrast) · TEAL #199e70 temporal filter · GRAY #6b7280
  de-emphasis/reference (naive, closed-book, full-context) — identity carried by open
  markers + direct labels, not hue. Marker shapes (o/s/D/^) are the CVD secondary channel.

Values are read from canonical artifacts at build time wherever they exist (claims
discipline); fig_settings inlines the audited Table-2 numbers, doc-tested elsewhere.

Writes wsdm_paper/figures/{fig1_timeline.png, fig_settings.png, fig_scale.png,
fig8_gradient.pdf, fig9_directionb.pdf} — same names/aspects as v1, so main.tex is unchanged.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
DATA = REPO / "games_bench" / "data"
OUT = Path(__file__).resolve().parent / "figures"

BLUE, AMBER, TEAL, GRAY = "#2a78d6", "#b07700", "#199e70", "#6b7280"
INK, MUT, HAIR, EDGE, SURF = "#2b2b28", "#5f5f5a", "#ececea", "#c9c9c4", "#ffffff"

plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 10.5,
    "axes.edgecolor": EDGE, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": MUT, "ytick.color": INK, "xtick.labelsize": 9.6, "ytick.labelsize": 9.6,
    "legend.frameon": False, "figure.dpi": 150,
})


def style_ax(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=HAIR, lw=0.6)
    ax.set_axisbelow(True)


# ── fig1: versioned-clause timeline (schematic) ───────────────────────────────
def fig1_timeline():
    import re
    from games_bench.v4h_gen import build_games, _corpus
    g = [x for x in build_games(family="a") if x["id"] == "ashvale"][0]
    c = _corpus(g)
    years = g["years"][:c.max_v + 1]
    W = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven",
                                     "eight", "nine", "ten", "eleven", "twelve", "thirteen",
                                     "fourteen", "fifteen", "sixteen"])}
    vals = []
    for v in range(c.max_v + 1):
        t = c.at(v).render(f"{g['id']}-1.1.2")
        m = re.search(r"(\w+)\s+points", t.lower())
        vals.append(W.get(m.group(1)) if m else None)

    fig, ax = plt.subplots(figsize=(7, 3.3))
    amts = {a["year"]: a["number"] for a in g["amendments"] if any(ch[1] == "1.1.2" for ch in a["changes"])}
    for yr, no in amts.items():
        ax.axvline(yr, color="#e3e2dd", lw=1.0, zorder=1)
        ax.annotate(f"Am. {no}", (yr, 14.0), color=MUT, fontsize=9, ha="center", va="top", zorder=2)
    ax.step(years, vals, where="post", color=BLUE, lw=2, zorder=3, solid_joinstyle="round")
    ax.plot(years, vals, "o", color=BLUE, markersize=7, markeredgecolor=SURF,
            markeredgewidth=1.6, zorder=4)
    for x, y in zip(years, vals):
        ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=10, color=INK)
    ax.set_xlabel("edition year", fontsize=10.5)
    ax.set_ylabel("points (gold value of §1.1.2)", fontsize=10.5)
    ax.set_ylim(0, 14.2)
    style_ax(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig1_timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig1_timeline.png")


# ── fig_settings: four settings, three arms (Table-2-synced values) ───────────
def fig_settings():
    settings = ["retrieval\n(multi-hop)", "scale\n(multi-hop)", "extraction\n(implicit)",
                "cross-document\nscoping"]
    naive = [2, 38, 0, 35]
    fair = [96, 89, 100, 98]
    struct = [99, 93, None, 100]
    x = np.arange(len(settings)); w = 0.23; off = 0.26

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.bar(x - off, naive, w, label="naive baseline", color=GRAY)
    ax.bar(x, fair, w, label="strongest fair baseline", color=BLUE)
    xs = [xi + off for xi, v in zip(x, struct) if v is not None]
    vs = [v for v in struct if v is not None]
    ax.bar(xs, vs, w, label="structured graph (text-induced)", color=AMBER, hatch="//", edgecolor=SURF, linewidth=0.4)
    for xi, v in zip(x - off, naive):
        ax.annotate(f"{v}", (xi, v + 2.5), ha="center", fontsize=9.2, color=INK)
    for xi, v in zip(x, fair):
        ax.annotate(f"{v}", (xi, v + 2.5), ha="center", fontsize=9.2, color=INK)
    for xi, v in zip(xs, vs):
        ax.annotate(f"{v}", (xi, v + 2.5), ha="center", fontsize=9.2, color=INK)
    ax.annotate("—", (x[2] + off, 2.5), ha="center", fontsize=11, color=MUT)
    ax.set_xticks(x); ax.set_xticklabels(settings, fontsize=9.6)
    ax.set_ylabel("recall / accuracy (%)", fontsize=10.5)
    ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100])
    style_ax(ax)
    ax.legend(fontsize=9.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              borderaxespad=0, handlelength=1.2, handleheight=1.0, columnspacing=1.4)
    fig.tight_layout(); fig.savefig(OUT / "fig_settings.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig_settings.png")


# ── fig_scale: scale tiers, recall + query-time cost ──────────────────────────
def fig_scale():
    d = json.load(open(DATA / "sat_scale_tiers.json"))
    tiers = d["tiers"]
    x = [d["tier_tokens"][t] for t in tiers]
    fk = [k for k in d["recall"] if k.startswith("flat@")][0]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.9, 2.4))

    def rec(sysname):
        return [(None if d["recall"][sysname].get(t) is None else 100 * d["recall"][sysname][t])
                for t in tiers]

    series = [("structured index (L1 recall, exact)", "structured", AMBER, "o"),
              (f"{fk} (L1 recall, fixed budget)", fk, BLUE, "s"),
              ("full-context reader (answer accuracy)", "full-context", GRAY, "^")]
    for label, key, col, mk in series:
        ys = rec(key)
        pts = [(xi, v) for xi, v in zip(x, ys) if v is not None]
        if not pts:
            continue                          # no data (e.g. reader line pending) -> no ghost legend entry
        axL.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=col, lw=2, zorder=3)
        axL.plot([p[0] for p in pts], [p[1] for p in pts], mk, color=col, markersize=6.5,
                 markeredgecolor=SURF, markeredgewidth=1.4, zorder=4, label=label)
    axL.set_xscale("log")
    axL.set_xlabel("corpus size (tokens)", fontsize=10)
    axL.set_ylabel("recall / accuracy (%)", fontsize=10)
    axL.set_ylim(0, 108); axL.set_yticks([0, 25, 50, 75, 100])
    axL.set_title("(a) recall vs corpus size", fontsize=10, color=INK, loc="left", pad=6)
    style_ax(axL)

    for label, key, col, mk in series:
        ys = [max(d["cost_tokens"][key].get(t) or 1, 1) for t in tiers]
        axR.plot(x, ys, "-", color=col, lw=2, zorder=3)
        axR.plot(x, ys, mk, color=col, markersize=6.5, markeredgecolor=SURF,
                 markeredgewidth=1.4, zorder=4)
    axR.set_xscale("log"); axR.set_yscale("log")
    axR.set_xlabel("corpus size (tokens)", fontsize=10)
    axR.set_ylabel("query-time input tokens", fontsize=10)
    axR.set_title("(b) query-time cost vs corpus size", fontsize=10, color=INK, loc="left", pad=6)
    style_ax(axR)

    axL.legend(fontsize=8, loc="lower left", handletextpad=0.35, borderaxespad=0.3,
               labelspacing=0.35)
    fig.tight_layout()
    fig.savefig(OUT / "fig_scale.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig_scale.png")


# ── fig8: the mechanism gradient (dot-whisker, artifact-driven) ───────────────
def fig8_gradient():
    rng = np.random.default_rng(11)

    def ci(vals, nboot=10000):
        v = np.asarray(vals, float)
        boots = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(nboot)]
        return float(np.mean(v)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    def scores(artifact, mode):
        rows = json.loads((DATA / artifact).read_text())["rows"]
        return [r[mode]["correct"] for r in rows if isinstance(r.get(mode), dict)]

    spec = [
        ("closed-book\n(no retrieval)",              GRAY,  "o", "tgrag_ectqa_closedbook_deepseek-chat.json", "closedbook"),
        ("naive: flat retrieval\n(version-blind)",   BLUE,  "o", "tgrag_ectqa_vtext_deepseek_e5-large.json",  "naive"),
        ("HippoRAG 2\n(KG + PPR)",                   AMBER, "s", "tgrag_ectqa_hipporag_deepseek_e5-large.json", "hipporag"),
        ("LightRAG\n(entity graph, hybrid)",         AMBER, "s", "tgrag_ectqa_lightrag_deepseek_e5-large.json", "lightrag"),
        ("vtext: flat + date-in-text\n(faithful NaiveRAG)", BLUE,  "o", "tgrag_ectqa_vtext_deepseek_e5-large.json",  "vtext"),
        ("TG-RAG\n(temporal KG + PPR)",              AMBER, "s", "tgrag_ectqa_tgragclean_deepseek_e5-large.json", "tgrag"),
        ("vaware: temporal filter\n(no graph)",      TEAL,  "D", "tgrag_ectqa_vtext_deepseek_e5-large.json",  "vaware"),
    ]
    rows = []
    for label, color, marker, art, mode in spec:
        m, lo, hi = ci(scores(art, mode))
        rows.append((label, color, marker, m, lo, hi))
        print(f"  {mode:10s} {m:.3f} [{lo:.3f},{hi:.3f}]")

    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ys = np.arange(len(rows))[::-1]
    naive_mean = rows[1][3]
    ax.set_ylim(-0.55, len(rows) - 0.15)
    ax.axvline(naive_mean, color=EDGE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.annotate("flat baseline", xy=(naive_mean, len(rows) - 0.42), fontsize=8.5,
                color=MUT, ha="center", va="bottom")
    for (label, color, marker, m, lo, hi), y in zip(rows, ys):
        open_marker = color == GRAY
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2,
                alpha=0.5 if open_marker else 0.9)
        ax.plot(m, y, marker, color=SURF if open_marker else color,
                markeredgecolor=color if open_marker else SURF,
                markeredgewidth=1.4, markersize=8, zorder=4)
        if not open_marker:                       # surface ring, then the filled mark
            ax.plot(m, y, marker, color=color, markeredgecolor=SURF,
                    markeredgewidth=1.4, markersize=8, zorder=4)
        ax.annotate(f"{m:.2f}", xy=(hi + 0.013, y), va="center", fontsize=9.6,
                    color=INK, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.6)
    ax.set_xlim(0.15, 0.88)
    ax.set_xlabel("answer accuracy (fact-level judge, n=656, 95% CI)", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    style_ax(ax, grid_axis="x")
    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, markeredgecolor=SURF, label="flat retrieval"),
        Line2D([], [], marker="s", ls="", color=AMBER, markeredgecolor=SURF, label="graph system"),
        Line2D([], [], marker="D", ls="", color=TEAL, markeredgecolor=SURF, label="temporal filter"),
        Line2D([], [], marker="o", ls="", markerfacecolor=SURF, color=GRAY, label="no retrieval"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig8_gradient.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig8_gradient.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig8_gradient.pdf/.png")


# ── fig9: Direction B per-category dumbbell (artifact-driven) ─────────────────
def fig9_directionb():
    rows = json.loads((DATA / "tgrag_verabench_full36_textrouter.json").read_text())["rows"]   # PRIMARY: text router, fixed scorer
    ORDER = ["as_of_multi", "temporal_multi_hop", "temporal_cross_ref", "cross_ref",
             "change_multi", "stop_early"]
    LABEL = {"as_of_multi": "point-in-time lookup\n(as_of_multi)", "temporal_multi_hop": "temporal multi-hop\n(temporal_multi_hop)",
             "temporal_cross_ref": "temporal cross-ref\n(temporal_cross_ref)", "cross_ref": "cross-ref\n(cross_ref)",
             "change_multi": "change-tracking\n(change_multi)", "stop_early": "stop-early\n(stop_early)"}
    cats = {}
    for r in rows:
        if r["hit"] is None or r["system"] == "structured":
            continue
        cats.setdefault(r["cat"], {"fair-flat@5": [], "tgrag-graph": []})[r["system"]].append(
            float(bool(r["hit"])))

    fig, ax = plt.subplots(figsize=(6.6, 2.55))
    ys = np.arange(len(ORDER))[::-1]
    for cat, y in zip(ORDER, ys):
        f = np.mean(cats[cat]["fair-flat@5"]); t = np.mean(cats[cat]["tgrag-graph"])
        n = len(cats[cat]["fair-flat@5"])
        ax.plot([min(f, t), max(f, t)], [y, y], color="#dddcd6", lw=1.6, zorder=1)
        tie = abs(f - t) < 0.02
        ax.plot(t, y, "s", color=AMBER, markersize=10.5 if tie else 7.5,
                markeredgecolor=SURF, markeredgewidth=1.3, zorder=3)
        ax.plot(f, y, "o", color=BLUE, markersize=7.5 if tie else 8, markeredgecolor=SURF,
                markeredgewidth=1.3, zorder=4)
        lo_v, hi_v = (t, f) if t < f else (f, t)
        if hi_v - lo_v < 0.02:
            ax.annotate(f"{hi_v:.2f}", xy=(lo_v - 0.022, y), ha="right", va="center",
                        fontsize=9.2, color=INK)
        else:
            ax.annotate(f"{lo_v:.2f}", xy=(lo_v - 0.017, y), ha="right", va="center",
                        fontsize=9.2, color=INK)
            ax.annotate(f"{hi_v:.2f}", xy=(hi_v + 0.017, y), ha="left", va="center",
                        fontsize=9.2, color=INK)
        ax.annotate(f"n={n}", xy=(1.055, y), ha="left", va="center", fontsize=8.2, color=MUT)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABEL[c] for c in ORDER], fontsize=9.8)
    ax.set_xlim(0.25, 1.13)
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel("accuracy (deterministic scorer, per question category)", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    style_ax(ax, grid_axis="x")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markeredgecolor=SURF, label="fair-flat@5"),
               Line2D([], [], marker="s", ls="", color=AMBER, markeredgecolor=SURF, label="TG-RAG (native)")]
    ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=9, handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_directionb.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig9_directionb.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig9_directionb.pdf/.png")



# ── fig0: the two bundled mechanisms, decomposed (schematic) ──────────────────
def fig0_mechanisms():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=9.4, bold=False, tc=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                    facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=2))
        ax.annotate(text, (x + w / 2, y + h / 2), ha="center", va="center", fontsize=fs,
                    color=tc or INK, fontweight="bold" if bold else "normal", zorder=3)

    def arrow(x0, y0, x1, y1, color=MUT):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.1, color=color, zorder=1))

    # one shared input box; both mechanisms consume both inputs
    box(2.9, 8.75, 4.2, 1.05, "versioned documents\n+ question with an asked date", "#f4f4f1", EDGE, fs=9.4, bold=True)

    # left column: temporal graph-RAG (amber)
    AX = 1.15; AW = 3.3
    ax.annotate("temporal graph-RAG (the bundle)", (AX + AW / 2, 7.45), ha="center",
                fontsize=9.8, color=AMBER, fontweight="bold", zorder=5,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=2.0))
    box(AX, 6.15, AW, 1.0, "LLM graph extraction\n(entities + timestamped edges)", "#fdf6ea", AMBER, fs=8.8)
    box(AX, 4.45, AW, 1.0, "date-filter edges,\nthen PPR traversal", "#fdf6ea", AMBER, fs=8.8)
    box(AX, 2.75, AW, 1.0, "native context + reader", "#fdf6ea", AMBER, fs=8.8)
    arrow(AX + AW / 2, 6.15, AX + AW / 2, 5.45 + 0.12)
    arrow(AX + AW / 2, 4.45, AX + AW / 2, 3.75 + 0.12)
    box(AX + 0.45, 0.9, AW - 0.9, 1.1, "ECT-QA 0.48\n= version-blind level", "#fdf6ea", AMBER, fs=9.4, bold=True)
    arrow(AX + AW / 2, 2.75, AX + AW / 2, 2.0 + 0.12)

    # right column: temporal scoping alone (teal)
    BX = 5.6; BW = 3.3
    ax.annotate("temporal scoping alone (no graph)", (BX + BW / 2, 7.45), ha="center",
                fontsize=9.8, color=TEAL, fontweight="bold", zorder=5,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=2.0))
    box(BX, 6.15, BW, 1.0, "date tag per document\n(parsed from its header)", "#edf7f2", TEAL, fs=8.8)
    box(BX, 4.45, BW, 1.0, "keep only text valid\nat the asked date", "#edf7f2", TEAL, fs=8.8)
    box(BX, 2.75, BW, 1.0, "flat top-k retrieval + reader", "#edf7f2", TEAL, fs=8.8)
    arrow(BX + BW / 2, 6.15, BX + BW / 2, 5.45 + 0.12)
    arrow(BX + BW / 2, 4.45, BX + BW / 2, 3.75 + 0.12)
    box(BX + 0.45, 0.9, BW - 0.9, 1.1, "ECT-QA 0.73\n(+0.240 over version-blind)", "#edf7f2", TEAL, fs=9.4, bold=True)
    arrow(BX + BW / 2, 2.75, BX + BW / 2, 2.0 + 0.12)

    # clean elbow split: trunk down, horizontal rail, one arrow per column
    ACX, BCX = AX + AW / 2, BX + BW / 2
    ax.plot([5.0, 5.0], [8.75, 8.45], color=MUT, lw=1.1, zorder=1)
    ax.plot([ACX, BCX], [8.45, 8.45], color=MUT, lw=1.1, zorder=1, solid_capstyle="round")
    arrow(ACX, 8.45, ACX, 7.62)
    arrow(BCX, 8.45, BCX, 7.62)

    ax.annotate("same reader, judge, and encoder on both sides — only the mechanism differs",
                (5.0, 0.18), ha="center", fontsize=8.8, color=MUT, style="italic")

    fig.tight_layout()
    fig.savefig(OUT / "fig0_mechanisms.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig0_mechanisms.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote fig0_mechanisms.pdf/.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig0_mechanisms(); fig1_timeline(); fig_settings(); fig_scale(); fig8_gradient(); fig9_directionb()
