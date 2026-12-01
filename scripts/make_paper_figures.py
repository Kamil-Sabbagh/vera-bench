#!/usr/bin/env python3
"""Generate all figures for PAPER_DRAFT.md from the committed artifacts (deterministic).
Writes PNGs to docs/figures/. Run: python scripts/make_paper_figures.py
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
FIG = REPO / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
NAIVE, BASE, STRUCT, GRAPH = "#c0392b", "#2e86de", "#27ae60", "#8e44ad"


def pct(cell):
    return None if cell is None else 100 * cell["acc"]


# ── Fig 1: versioned corpus — a clause's value over editions ──────────────────
def fig_timeline():
    from games_bench.v4h_gen import build_games, _corpus
    g = [x for x in build_games(family="a") if x["id"] == "ashvale"][0]
    c = _corpus(g)
    import re
    years = g["years"][:c.max_v + 1]
    vals = []
    for v in range(c.max_v + 1):
        t = c.at(v).render(f"{g['id']}-1.1.2")
        m = re.search(r"(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen)\s+points", t.lower())
        W = {w: i for i, w in enumerate(["zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen"])}
        vals.append(W.get(m.group(1)) if m else None)
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.step(years, vals, where="post", color=GRAPH, lw=2.2, marker="o")
    for x, y in zip(years, vals):
        ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)
    amts = {a["year"]: a["number"] for a in g["amendments"] if any(ch[1] == "1.1.2" for ch in a["changes"])}
    for yr, no in amts.items():
        ax.axvline(yr, color="#bbb", ls="--", lw=1)
        ax.annotate(f"Am.{no}", (yr, 0.5), color="#888", fontsize=8, rotation=90, va="bottom")
    ax.set_xlabel("edition year"); ax.set_ylabel("points (gold value of §1.1.2)")
    ax.set_title("Fig. 1  A versioned clause: §1.1.2 'kiln value' across editions (game Ashvale)")
    ax.set_ylim(0, 14)
    fig.tight_layout(); fig.savefig(FIG / "fig1_timeline.png"); plt.close(fig)


# ── Fig 2: the top-1-cap artifact (retrieval recall vs budget) ───────────────
def fig_topk():
    d = json.load(open(DATA / "sat_fair_rag.pergame.json")); L = d["L1"]
    cats = ["temporal_multi_hop", "cross_ref", "OVERALL"]
    sim1 = [pct(L["sim@1"][c]) for c in cats]
    sim5 = [pct(L["sim@5"][c]) for c in cats]
    gind = [pct(L["graph-induced@5"][c]) for c in cats]   # REALISTIC structured (edges from text)
    gora = [pct(L["graph-oracle@5"][c]) for c in cats]    # ceiling (curated edges)
    x = np.arange(len(cats)); w = 0.25
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x - w, sim1, w, label="flat-RAG @1 (the artifact)", color=NAIVE)
    ax.bar(x, sim5, w, label="flat-RAG @5 (fair budget)", color=BASE)
    ax.bar(x + w, gind, w, label="structured graph @5 (edges from text)", color=GRAPH)
    ax.plot(x + w, gora, "_", color="black", ms=16, mew=2, label="oracle edges (ceiling)")
    for i, vlist in enumerate([sim1, sim5, gind]):
        for xi, v in zip(x + (i - 1) * w, vlist):
            ax.annotate(f"{int(v)}", (xi, v + 1), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9); ax.set_ylabel("answer-in-context recall (%)"); ax.set_ylim(0, 112)
    ax.set_title("Fig. 2  At fair k=5 flat-RAG ties the realistic graph on multi-hop;\na residual remains on cross_ref")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "fig2_topk_artifact.png"); plt.close(fig)


# ── Fig 3: the routing artifact (pooled) ─────────────────────────────────────
def fig_routing():
    d = json.load(open(DATA / "sat_fair_rag.pool.json")); L = d["L1"]
    cats = ["temporal_multi_hop", "as_of_multi", "temporal_cross_ref", "stop_early", "cross_ref"]
    sim5 = [pct(L["sim@5"][c]) for c in cats]
    rts = [pct(L["route→sim@5"][c]) for c in cats]
    gind = [pct(L["graph-induced@5"][c]) for c in cats]   # realistic structured
    x = np.arange(len(cats)); w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.bar(x - w, sim5, w, label="flat-RAG @5 (no routing)", color=NAIVE)
    ax.bar(x, rts, w, label="route→retrieve @5 (fair baseline)", color=BASE)
    ax.bar(x + w, gind, w, label="structured graph @5 (edges from text)", color=GRAPH)
    # highlight the residual: cross_ref (last) where structure still leads
    ax.annotate("residual\nstructural\ngain", (x[-1] + w, gind[-1] + 2), ha="center", fontsize=8, color=GRAPH)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=9)
    ax.set_ylabel("answer-in-context recall (%)"); ax.set_ylim(0, 118)
    ax.set_title("Fig. 3  Under scale, routing closes the gap on most categories;\ncross_ref keeps a residual structural advantage (induced 97 vs route 75)")
    ax.legend(fontsize=8.5, ncol=3, loc="upper center")
    fig.tight_layout(); fig.savefig(FIG / "fig3_routing.png"); plt.close(fig)


# ── Fig 4: LLM resolves implicit cross-references ────────────────────────────
def fig_extraction():
    def load(model):
        p = DATA / f"sat_llm_extraction_{model}.json"
        if not p.exists():
            p = DATA / "sat_llm_extraction.json"   # fallback to last single-model run
        return json.load(open(p))["summary"]
    sg = load("gpt-4o"); sd = load("deepseek-chat")
    rows = [("held-out\nexplicit", "held-out|explicit"),
            ("held-out\nIMPLICIT", "held-out|implicit"),
            ("in-dist\nimplicit", "in-dist|implicit")]
    g = [100 * sg[k + "|llm"][1] / sg[k + "|llm"][0] for _l, k in rows]
    d = [100 * sd[k + "|llm"][1] / sd[k + "|llm"][0] for _l, k in rows]
    cue = [100 * sg[k + "|cue-linker"][1] / sg[k + "|cue-linker"][0] for _l, k in rows]
    x = np.arange(len(rows)); w = 0.27
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    bars = [ax.bar(x - w, g, w, label="gpt-4o", color=BASE),
            ax.bar(x, d, w, label="deepseek-chat", color="#16a085"),
            ax.bar(x + w, cue, w, label="heuristic cue-linker", color=NAIVE)]
    for bset in bars:
        for b in bset:
            ax.annotate(f"{int(b.get_height())}", (b.get_x() + b.get_width() / 2, b.get_height() + 1), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylabel("cross-reference resolution (%)"); ax.set_ylim(0, 114)
    ax.set_title("Fig. 4  Implicit-reference extraction is solved by frontier LLMs (two models, n=20 held-out)\n"
                 "where the heuristic cue-linker fails (document-local ~500-token tasks)")
    ax.legend(fontsize=9, loc="center right")
    fig.tight_layout(); fig.savefig(FIG / "fig4_extraction.png"); plt.close(fig)


# ── Fig 5: cross-document scoping — recall vs k ──────────────────────────────
def fig_crossdoc():
    a = json.load(open(DATA / "sat_crossdoc_agentic.json"))       # naive agent
    a2 = json.load(open(DATA / "sat_crossdoc_agentic2.json"))     # strong agent + induced struct (multi-seed)
    flat = 100 * a["flat"][1] / a["flat"][0]
    naive = 100 * a["agent"][1] / a["agent"][0]
    strong = float(np.mean(a2["per_seed"]["agent"]))
    induced = float(np.mean(a2["per_seed"]["induced"]))
    labels = ["single-shot\nflat-RAG", "naive ReAct\nagent", "STRONG ReAct\nagent (~3 calls/q)",
              "structured graph\n(induced, 0 calls/q)"]
    vals = [flat, naive, strong, induced]
    cols = [NAIVE, "#e67e22", BASE, STRUCT]
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    bars = ax.bar(range(4), vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.annotate(f"{int(round(v))}%", (b.get_x() + b.get_width() / 2, b.get_height() + 1.5), ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("answer accuracy (%)"); ax.set_ylim(0, 112)
    ax.set_title("Fig. 5  Cross-document scoping: a NAIVE agent fails (35%), but a COMPETENT agent\n"
                 "closes it (98%) — no capability gap; structure's edge is 0 query-time LLM calls")
    fig.tight_layout(); fig.savefig(FIG / "fig5_crossdoc.png"); plt.close(fig)


# ── Fig 6: the synthesis — no capability gap ─────────────────────────────────
def fig_synthesis():
    pg = json.load(open(DATA / "sat_fair_rag.pergame.json"))["L1"]
    po = json.load(open(DATA / "sat_fair_rag.pool.json"))["L1"]
    sg = json.load(open(DATA / ("sat_llm_extraction_gpt-4o.json" if (DATA / "sat_llm_extraction_gpt-4o.json").exists() else "sat_llm_extraction.json")))["summary"]
    ex_llm = 100 * sg["held-out|implicit|llm"][1] / sg["held-out|implicit|llm"][0]
    ex_cue = 100 * sg["held-out|implicit|cue-linker"][1] / sg["held-out|implicit|cue-linker"][0]
    a = json.load(open(DATA / "sat_crossdoc_agentic.json"))       # naive agent for the 'naive' bar
    a2 = json.load(open(DATA / "sat_crossdoc_agentic2.json"))     # STRONG agent = the fair baseline
    cd_naive = 100 * a["flat"][1] // a["flat"][0]                 # single-shot flat-RAG
    cd_best = round(float(np.mean(a2["per_seed"]["agent"])))      # strong agent (the fair baseline)
    cd_struct = round(float(np.mean(a2["per_seed"]["induced"])))  # induced structured
    settings = ["retrieval\n(multi-hop)", "scale\n(multi-hop)", "extraction\n(implicit)", "cross-document\nscoping"]
    naive = [pct(pg["sim@1"]["temporal_multi_hop"]), pct(po["sim@5"]["temporal_multi_hop"]), ex_cue, cd_naive]
    best = [pct(pg["sim@5"]["temporal_multi_hop"]), pct(po["route→sim@5"]["temporal_multi_hop"]), ex_llm, cd_best]
    struct = [pct(pg["graph-induced@5"]["temporal_multi_hop"]), pct(po["graph-induced@5"]["temporal_multi_hop"]), 100, cd_struct]
    naive = [round(v) for v in naive]; best = [round(v) for v in best]; struct = [round(v) for v in struct]
    x = np.arange(len(settings)); w = 0.27
    fig, ax = plt.subplots(figsize=(8.4, 4))
    ax.bar(x - w, naive, w, label="naive single-shot RAG / heuristic", color=NAIVE)
    ax.bar(x, best, w, label="strongest FAIR baseline", color=BASE)
    ax.bar(x + w, struct, w, label="structured graph (text-induced)", color=STRUCT)
    for i, vlist in enumerate([naive, best, struct]):
        for xi, v in zip(x + (i - 1) * w, vlist):
            ax.annotate(f"{v}", (xi, v + 1.5), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(settings); ax.set_ylabel("recall / accuracy (%)"); ax.set_ylim(0, 116)
    ax.set_title("Fig. 6  Across every setting, the strongest FAIR baseline ≈ the realistic structured graph.\n"
                 "Naive RAG/agents fail where the answer isn't a passage; a competent baseline closes every gap.")
    ax.legend(fontsize=9, ncol=3, loc="upper center")
    fig.tight_layout(); fig.savefig(FIG / "fig6_synthesis.png"); plt.close(fig)


def fig_headroom():
    d = json.load(open(DATA / "sat_headroom.json"))
    Ns = d["Ns"]
    s = [d["sum"][str(N)]["acc"] if str(N) in d["sum"] else d["sum"][N]["acc"] for N in Ns]
    c = [d["count"][str(N)]["acc"] if str(N) in d["count"] else d["count"][N]["acc"] for N in Ns]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(Ns, s, "o-", color=BASE, lw=2, label="LLM reader — exact SUM")
    ax.plot(Ns, c, "s--", color="#e67e22", lw=2, label="LLM reader — exact COUNT")
    ax.axhline(100, color=STRUCT, ls=":", lw=2, label="structured index (exact)")
    ax.set_xlabel("number of records aggregated (N)"); ax.set_ylabel("exact-match accuracy (%)")
    ax.set_ylim(-4, 108); ax.set_xticks(Ns)
    ax.set_title("Fig. 7  Headroom on demand: a fair LLM reader collapses on exact aggregation\n"
                 "at scale (100→0%) while a structured index stays exact")
    ax.legend(fontsize=9, loc="center left")
    fig.tight_layout(); fig.savefig(FIG / "fig7_headroom.png"); plt.close(fig)


# ── Fig 8: scale tiers — effective corpus size (accuracy & cost vs corpus size) ──
def fig_scale():
    p = DATA / "sat_scale_tiers.json"
    if not p.exists():
        print("  skip fig_scale (run scripts/sat_scale_tiers.py first)"); return
    d = json.load(open(p))
    tiers = d["tiers"]
    x = [d["tier_tokens"][t] for t in tiers]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4))

    # left: recall-in-context vs corpus size
    def line(sysname):
        return [(None if d["recall"][sysname].get(t) is None else 100 * d["recall"][sysname][t]) for t in tiers]
    axL.plot(x, line("structured"), "o-", color=STRUCT, lw=2.2, label="structured index (exact)")
    fk = [k for k in d["recall"] if k.startswith("flat@")][0]
    axL.plot(x, line(fk), "s-", color=BASE, lw=2.2, label=f"{fk} + reader (fixed budget)")
    fc = line("full-context")
    if any(v is not None for v in fc):
        xs = [xi for xi, v in zip(x, fc) if v is not None]; ys = [v for v in fc if v is not None]
        axL.plot(xs, ys, "^-", color=NAIVE, lw=2.2, label="full-context reader")
    else:
        axL.plot([], [], "^-", color=NAIVE, lw=2.2, label="full-context reader (pending LLM run)")
    axL.axhline(100 * d["tau"], color="#999", ls=":", lw=1.2, label=f"ECS floor τ={d['tau']}")
    axL.set_xscale("log"); axL.set_xlabel("corpus size (tokens)"); axL.set_ylabel("answer-in-context recall (%)")
    axL.set_ylim(0, 108); axL.set_title("(a) recall vs corpus size", fontsize=10)
    axL.legend(fontsize=8.5, loc="lower left")

    # right: query-time cost vs corpus size
    for sysname, col, mk in [("structured", STRUCT, "o"), (fk, BASE, "s"), ("full-context", NAIVE, "^")]:
        ys = [d["cost_tokens"][sysname].get(t) for t in tiers]
        ys = [max(y, 1) for y in ys]                      # log axis: 0 -> 1 for the structured line
        axR.plot(x, ys, mk + "-", color=col, lw=2.2, label=sysname)
    axR.set_xscale("log"); axR.set_yscale("log")
    axR.set_xlabel("corpus size (tokens)"); axR.set_ylabel("query-time input tokens")
    axR.set_title("(b) query-time cost vs corpus size", fontsize=10)
    axR.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Fig. 8  Scale tiers & effective corpus size: a larger context window is the measured axis,\n"
                 "not a free win — retrieval/structure are scale-invariant at bounded cost; full-context is not",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIG / "fig8_scale.png"); plt.close(fig)


if __name__ == "__main__":
    fns = [fig_timeline, fig_topk, fig_routing, fig_extraction, fig_crossdoc, fig_synthesis, fig_headroom, fig_scale]
    for fn in fns:
        fn(); print(f"  wrote {fn.__name__}")
    print(f"figures in {FIG.relative_to(REPO)}")
