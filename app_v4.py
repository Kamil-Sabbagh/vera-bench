#!/usr/bin/env python3
"""Paper-styled Streamlit app for the v4 temporal-legal versioned-rule QA benchmark.

Each tab is a self-contained 'paper section'. Includes a Graph Explorer that shows
the full versioned-rule graph per game: clauses, their dated/outdated versions,
amendments, repeal-and-re-enact lineage, and references. Honest framing throughout:
the benchmark is the contribution; the systems are reference baselines.

Run:  streamlit run app_v4.py
"""
from __future__ import annotations
import json
from pathlib import Path
import streamlit as st

from games_bench.v4_games import GAMES
from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus

REPO = Path(__file__).resolve().parent
DATA = REPO / "games_bench" / "data"

st.set_page_config(page_title="Temporal-Legal Versioned-Rule QA Benchmark",
                   layout="wide", initial_sidebar_state="collapsed")

# ── paper styling ────────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 1.2rem;}
h1, h2, h3, h4 {font-family: Georgia, 'Times New Roman', serif;}
.paper-title {text-align:center; font-family:Georgia,serif; font-size:2.0rem; font-weight:700;
              line-height:1.2; margin-bottom:.2rem;}
/* secondary text: a mid grey that stays readable on BOTH light and dark themes */
.paper-sub {text-align:center; color:#9aa0a6; font-size:1.02rem; margin-bottom:.1rem;}
.paper-meta {text-align:center; color:#9aa0a6; font-size:.86rem; margin-bottom:1.0rem;}
/* abstract card: light background, so force DARK text (don't inherit the theme's white) */
.abstract {background:#f7f7f9; color:#1a1a1a !important; border:1px solid #d8d8de; border-radius:8px;
           padding:1.0rem 1.3rem; font-family:Georgia,serif; font-size:.98rem; line-height:1.5;}
.abstract b, .abstract i {color:#111;}
.stTabs [data-baseweb="tab"] {font-family:Georgia,serif; font-size:0.98rem;}
.keynum {font-size:1.5rem; font-weight:700; font-family:Georgia,serif;}
.cap {color:#9aa0a6; font-size:.85rem; font-style:italic;}
/* don't pin blockquote text colour — let it follow the active theme */
blockquote {border-left:3px solid #888; padding-left:1rem;}
</style>
""", unsafe_allow_html=True)

# ── Day / Night theme toggle ─────────────────────────────────────────────────
# Streamlit's built-in theme is fixed at config level (base=light here); this gives
# a live in-page switch by injecting CSS. (Data tables follow the base theme and
# stay light in both modes — readable on either background.)
_sp, _theme_col = st.columns([5, 2])
_mode = _theme_col.radio("Theme", ["☀️ Day", "🌙 Night"], index=0, horizontal=True,
                         key="theme_mode", label_visibility="collapsed")
if str(_mode).endswith("Night"):
    st.markdown("""
<style>
.stApp { background-color:#0e1117; }
[data-testid="stHeader"] { background:rgba(14,17,23,0.92); }
.stApp, .stApp p, .stApp li, .stApp span, .stApp label,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"], .paper-title { color:#e6e6e6 !important; }
.abstract { background:#1b1f27 !important; color:#e8e8e8 !important; border-color:#2a2f3a !important; }
.abstract b, .abstract i { color:#ffffff !important; }
.paper-sub, .paper-meta, .cap { color:#9aa0a6 !important; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricDelta"] { color:#e6e6e6 !important; }
[data-testid="stExpander"] details { background:#1b1f27; border-color:#2a2f3a; }
a { color:#6fb0ff !important; }
blockquote { color:#cfd3da !important; }
</style>
""", unsafe_allow_html=True)


# ── data loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_json(name):
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def explorer_sets():
    """Every game selectable in the Graph Explorer, grouped by corpus set, plus an
    id→game lookup. The controlled 32 share one skeleton (4 amendments each, amended
    rule always at §3.1.1) — that uniformity is deliberate, it makes cross-game
    comparisons controlled. The generated families instead vary the structure on
    purpose: different numbers of amendments and the amended rule placed in many
    positions. Exposing all three here is what lets the explorer *show* that variety."""
    from games_bench.v4h_gen import build_games
    groups, reg = [], {}

    def _add(short, desc, games):
        items = []
        for g in games:
            reg[g["id"]] = g
            items.append({"id": g["id"], "title": g["title"], "n_amend": len(g["amendments"])})
        groups.append({"short": short, "desc": desc, "items": items})

    _add("Controlled · 32 (uniform skeleton)",
         "Controlled set — 32 hand-authored games that share one skeleton (exactly 4 "
         "amendments each, the amended rule always at §3.1.1). The uniformity is by "
         "design: it makes paired comparisons across games clean.",
         list(GAMES))
    _add("Generated A · contest / score (varied)",
         "Generated family A — contest/score rulebooks with deliberately varied "
         "structure: 4–6 amendments per game and the amended rule placed at many "
         "different positions (not a fixed §3.1.1).",
         build_games(family="a"))
    _add("Generated B · standards / fees (different shape)",
         "Generated family B — a structurally different ‘shape’ (standards/fees rather "
         "than contest/score), 3–5 amendments per game.",
         build_games(family="b"))
    return groups, reg


@st.cache_data
def game_ids():
    groups, _reg = explorer_sets()
    return [it["id"] for grp in groups for it in grp["items"]]


@st.cache_data
def game_struct(gid: str):
    """Serializable structure for the Graph Explorer."""
    _groups, reg = explorer_sets()
    g = reg[gid]
    corpus = Corpus(build_ops(g))
    years = g["years"]; max_v = corpus.max_v

    topic = {lbl: tp for (lbl, kind, parent, tp, txt) in g["tree"] if kind == "article"}
    parent = {lbl: pa for (lbl, kind, pa, tp, txt) in g["tree"]}
    # collect every article label across history (incl. INSERTed clauses)
    labels = set()
    for v in range(max_v + 1):
        for uid, n in corpus.at(v).nodes.items():
            if n["kind"] == "article":
                labels.add(n["label"]); topic.setdefault(n["label"], n.get("topic"))
                parent.setdefault(n["label"], n["label"].rsplit(".", 1)[0])
    labels = sorted(labels, key=lambda s: [int(p) for p in s.split(".")])

    hist = {}                       # label -> [{v, year, text|None}]
    status = {}                     # label -> {first_v, last_live_v, repealed_v, n_changes}
    for lbl in labels:
        rows, prev, changes, first_v, repealed_v = [], None, 0, None, None
        for v in range(max_v + 1):
            uid = f"{gid}-{lbl}"; s = corpus.at(v)
            t = s.render(uid) if uid in s.nodes else None
            rows.append({"v": v, "year": years[v], "text": t})
            if t is not None and first_v is None:
                first_v = v
            if t is not None and prev is not None and t != prev:
                changes += 1
            if t is None and prev is not None and repealed_v is None:
                repealed_v = v
            prev = t if t is not None else prev
        live_now = rows[-1]["text"] is not None
        hist[lbl] = rows
        status[lbl] = {"first_v": first_v, "repealed_v": repealed_v,
                       "n_changes": changes, "live_now": live_now}

    amends = [{"number": am["number"], "year": am["year"], "v": am["v"],
               "changes": [(ch[0], ch[1] if ch[0] != "INSERT" else ch[1][0]) for ch in am["changes"]]}
              for am in g["amendments"]]
    return {"id": gid, "title": g["title"], "years": years, "max_v": max_v,
            "topic": topic, "parent": parent, "labels": labels, "hist": hist,
            "status": status, "amends": amends,
            "refs": [list(r) for r in g.get("refs", [])],
            "lineage": [list(l) for l in g.get("lineage", [])]}


def pct(a):
    n, c = a[0], a[1]
    return f"{c}/{n} ({100*c//max(n,1)}%)" if n else "—"


# ── header ───────────────────────────────────────────────────────────────────
st.markdown('<div class="paper-title">A Contamination-Free Temporal-Legal Benchmark<br>'
            'for Versioned-Rule Question Answering</div>', unsafe_allow_html=True)
st.markdown('<div class="paper-sub">with reference baselines mapping <i>where structured representation matters</i></div>',
            unsafe_allow_html=True)
st.markdown('<div class="paper-meta">SAT-Graph-RAG project · deterministic gold · 32 invented rulebooks · '
            'no SOTA claim — the benchmark is the contribution</div>', unsafe_allow_html=True)


TABS = st.tabs(["① Overview", "② The Benchmark", "③ Explore",
                "④ What We Found", "⑤ Is It Trustworthy?", "⑥ Contribute",
                "⑦ 📊 Slide Visuals"])

method = load_json("v4_method_eval.json")
analytic = load_json("v4_analytic_eval.json")
leaderboard = load_json("v4_leaderboard.json")
validation = load_json("v4_validation.json")
probe = load_json("v4_probe_report.json")
anchor = load_json("anchor_cma1990.json")
anchor_sys = load_json("v4_anchor_eval.json")
hetero = load_json("v4h_eval.json")
hetero_manifest = load_json("v4h_manifest.json")
scorer_audit = load_json("v4_scorer_audit.json")
hardtier = load_json("v4_hardtier_eval.json")
retrieval = load_json("v4_retrieval_depth.json")
composition = load_json("v4_composition_probe.json")

# ════════════════════════════════════════════════════════════════════════════
# ① OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
with TABS[0]:
    st.markdown("### What we built — and why it matters")
    st.markdown(
        "**In one line:** a **new benchmark** that tests whether a question-answering system "
        "can handle **rules that change over time** — the way laws and regulations are amended, "
        "repealed, and re-enacted — graded with answers a **computer derives automatically**, so "
        "the scoring is exact and uncheatable. Alongside it we ship an **honest map** of *where* "
        "keeping the version structure actually helps.")
    st.info("**Why it's needed.** A retrieval system that ignores *which version was in force* "
            "answers with stale or wrong text. There was no clean, contamination-free benchmark "
            "to measure this — so we built one.")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="keynum">3</div>corpora — controlled · generated · real-law anchor',
                unsafe_allow_html=True)
    c2.markdown('<div class="keynum">8</div>question types', unsafe_allow_html=True)
    c3.markdown('<div class="keynum">0%</div>answerable from memory (closed-book)',
                unsafe_allow_html=True)
    c4.markdown('<div class="keynum">auto</div>gold answers — no human, no AI judge',
                unsafe_allow_html=True)
    st.markdown("#### What this contribution is — three parts")
    st.markdown(
        "1. **A benchmark.** Invented board-game rulebooks that evolve through dated editions and "
        "numbered amendments — a clean stand-in for amended law that no model has memorised.\n"
        "2. **A baseline map.** A panel of reference systems showing exactly where a *structured, "
        "version-aware* representation beats version-blind approaches.\n"
        "3. **An honest difficulty finding.** *Where* this is genuinely hard for today's best "
        "models — and where it isn't (see **What We Found**): not when you hand a model the whole "
        "rulebook, but when it must **retrieve the right version** from a deep history.")
    st.caption("No state-of-the-art claim. The dataset, the honest map, and the difficulty "
               "findings are the contribution.")

# ════════════════════════════════════════════════════════════════════════════
# ② THE BENCHMARK
# ════════════════════════════════════════════════════════════════════════════
with TABS[1]:
    st.markdown("### The Benchmark — made-up rulebooks that change over time")
    st.markdown(
        "**What it is.** A question-answering benchmark over **invented board-game rulebooks** "
        "that evolve through **dated editions** and **numbered amendments** — a clean analogue of "
        "temporal-legal corpora (statutes amended, repealed, and re-enacted over the years).")
    cba, cbb = st.columns(2)
    with cba:
        st.markdown("#### Why invented games?")
        st.markdown(
            "Because they are **contamination-free**: no model has seen them in training, so a "
            "system can't succeed by *remembering* — only by actually reading and reasoning over "
            "the versioned rules. We checked this: closed-book (no rulebook given), models answer "
            "**real** famous games well but **our** invented ones essentially **0%**.")
    with cbb:
        st.markdown("#### What “gold” means here")
        st.markdown(
            "The *gold answer* is the known-correct answer a system is graded against. In most "
            "benchmarks a person writes it, or an AI judges whether a response is right. Here we do "
            "**neither** — the gold is **computed**.")
    st.markdown("#### Why the gold is “computed, not written”")
    st.markdown(
        "Behind every rulebook we keep a complete, ordered record of **every change ever made** — "
        "each clause as it is added, amended, repealed, or re-enacted, with the date it took "
        "effect. Because that record is complete, the correct answer to *“which rule was in "
        "force in 2014?”* or *“what did Amendment 3 change?”* can be **recomputed by a "
        "fixed rule, directly from the record, at grading time**. So the answer is never "
        "hand-typed and never judged by an AI — it is a deterministic function of the data. "
        "(That rigor paid off — see **Is It Trustworthy?**, where it caught an AI grader that was "
        "wrong over a quarter of the time.)")
    st.markdown("#### The three corpora")
    st.markdown(
        "- **Controlled set** — 32 hand-authored games sharing one skeleton, so comparisons across "
        "them are clean and fair.\n"
        "- **Generated set** — two structurally different families with deliberately varied "
        "structure (different amendment counts and positions).\n"
        "- **Real-law anchor** — a slice of the actual **Computer Misuse Act 1990**, graded against "
        "its official point-in-time text, run through the same engine (external-validity check).")
    st.caption("Explore any game's full version history visually in the **Explore** tab.")

# ════════════════════════════════════════════════════════════════════════════
# ③ EXPLORE
# ════════════════════════════════════════════════════════════════════════════
with TABS[2]:
    st.markdown("### Graph Explorer — the versioned-rule graph")
    st.markdown("The **whole history of a game in one graph**: every clause expanded into all of its **versions over "
                "time**. The version in force in the year you choose is highlighted; older versions stay on the graph, "
                "inactive, each with a **“replaces”** arrow from the version that superseded it, and every amendment is "
                "wired to the exact version it created. Move the year slider to watch the highlight move along each "
                "clause's version chain.")
    _groups, _reg = explorer_sets()
    gc0, gc1, gc2 = st.columns([2, 2, 3])
    set_i = gc0.selectbox("Corpus set", list(range(len(_groups))),
                          format_func=lambda i: _groups[i]["short"], index=0, key="explorer_set")
    grp = _groups[set_i]
    _choices = grp["items"]
    _by_id = {it["id"]: it for it in _choices}
    gid = gc1.selectbox("Game", [it["id"] for it in _choices], index=0, key="explorer_game",
                        format_func=lambda g: f"{_by_id[g]['title']}  ·  {_by_id[g]['n_amend']} amend.")
    gs = game_struct(gid)
    yr = gc2.select_slider("As of year", options=gs["years"], value=gs["years"][-1])
    v_star = max(v for v, y in enumerate(gs["years"]) if y <= yr)
    st.caption(grp["desc"])
    st.caption(f"**{gs['title']}** — viewing the edition in force in **{yr}** (edition {v_star}); "
               f"this game has **{len(gs['amends'])} amendments**; corpus max edition = {gs['max_v']}")

    # ── INTERACTIVE TEMPORAL graph: every clause VERSION across all time ──
    # Each clause is expanded into its full version chain. The version in force in the
    # selected year is highlighted (green); older versions stay visible but inactive
    # (grey/dashed) with a "replaces" arrow from the newer version, and amendments are
    # wired to the exact version they created.
    import streamlit.components.v1 as components
    from pyvis.network import Network
    import json as _json

    oc1, oc2, oc3, oc4, oc5 = st.columns(5)
    show_containers = oc1.toggle("Chapters/sections", value=True, key="t_cont")
    show_versions = oc2.toggle("Outdated versions", value=True, key="t_ver")
    show_amends = oc3.toggle("Amendments", value=True, key="t_am")
    show_refs = oc4.toggle("References", value=True, key="t_ref")
    show_lineage = oc5.toggle("Lineage", value=True, key="t_lin")

    # full node set incl. container clauses (chapters/sections) for the tree + inspector
    containers = sorted({".".join(l.split(".")[:i]) for l in gs["labels"] for i in range(1, l.count(".") + 1)},
                        key=lambda s: [int(p) for p in s.split(".")])
    all_nodes = sorted(set(containers) | set(gs["labels"]), key=lambda s: [int(p) for p in s.split(".")])
    maxv = gs["max_v"]

    def clause_versions(lbl):
        """Distinct text-states of a clause over time → version records (oldest→newest).
        A repeal shows up as an end of the preceding version (fate='repealed')."""
        states, prev = [], "\0"
        for r in gs["hist"][lbl]:
            if r["text"] != prev:
                states.append({"v": r["v"], "year": r["year"], "text": r["text"]})
                prev = r["text"]
        vers = []
        for i, s in enumerate(states):
            if s["text"] is None:
                continue
            nxt = states[i + 1] if i + 1 < len(states) else None
            end_v = nxt["v"] if nxt else maxv + 1
            fate = "repealed" if (nxt and nxt["text"] is None) else ("amended" if nxt else "current")
            vers.append({"start_v": s["v"], "start_year": s["year"], "end_v": end_v,
                         "end_year": (nxt["year"] if nxt else None), "text": s["text"],
                         "fate": fate, "first": (i == 0)})
        return vers

    cvers = {l: clause_versions(l) for l in gs["labels"]}

    def cause_of(lbl, vr):
        """Plain-language reason this version came into force."""
        for am in gs["amends"]:
            if am["v"] == vr["start_v"]:
                for op, l in am["changes"]:
                    if l == lbl:
                        return f"{op.title()} by Amendment No. {am['number']} of {am['year']}"
        if vr["first"]:
            return f"introduced in {vr['start_year']}"
        if any(n == lbl for _o, n, _t in gs["lineage"]):
            return f"re-enacted in {vr['start_year']}"
        return f"revised in {vr['start_year']}"

    def node_at(lbl, v):
        """Version-node id of the clause in force at edition v (fallback: newest)."""
        vs = cvers.get(lbl, [])
        for vr in vs:
            if vr["start_v"] <= v < vr["end_v"]:
                return f"{lbl}#{vr['start_v']}"
        return f"{lbl}#{vs[-1]['start_v']}" if vs else None

    # graph canvas + structural colours follow the Day/Night toggle (status colours
    # below — green/amber/blue/grey — read on both backgrounds, so they're unchanged)
    _night = str(st.session_state.get("theme_mode", "")).endswith("Night")
    _GBG = "#11151c" if _night else "#ffffff"
    _GFONT = "#e8eaed" if _night else "#1a1a1a"
    _ROOT_BG, _ROOT_FONT = ("#243049", "#ffffff") if _night else ("#dde3ee", "#1a2540")
    _CONT_BG, _CONT_FONT = ("#33405a", "#cfd6e4") if _night else ("#e8edf6", "#26324a")
    _EDGE = "#46506a" if _night else "#aab2c0"

    net = Network(height="640px", width="100%", directed=True, bgcolor=_GBG,
                  font_color=_GFONT, cdn_resources="remote")
    if show_containers:
        net.add_node("ROOT", label=gs["title"].split("(")[0].strip(), level=0, shape="box",
                     color=_ROOT_BG, font={"color": _ROOT_FONT, "size": 14})
        for c in containers:
            net.add_node(c, label=f"§{c}", level=c.count(".") + 1, shape="box",
                         color=_CONT_BG, font={"color": _CONT_FONT})
            par = c.rsplit(".", 1)[0] if "." in c else "ROOT"
            net.add_edge(par, c, color=_EDGE, width=1)

    vlevel = {}   # (lbl, start_v) -> level, so amendment nodes can sit beside their version
    for lbl in gs["labels"]:
        vs = cvers[lbl]
        if not vs:
            continue
        desc = list(reversed(vs))                       # newest first
        if not show_versions:
            desc = desc[:1]                             # collapse to the newest version only
        topic = gs["topic"].get(lbl) or ""
        for rank, vr in enumerate(desc):
            nid = f"{lbl}#{vr['start_v']}"
            level = 3 + rank
            vlevel[(lbl, vr["start_v"])] = level
            inforce = vr["start_v"] <= v_star < vr["end_v"]
            future = vr["start_v"] > v_star
            span = f"{vr['start_year']}–" + ("present" if vr["fate"] == "current" else str(vr["end_year"]))
            if inforce:
                col, fcol, brd, dash, bw = "#2e9e4f", "#ffffff", "#7CFFA8", False, 2   # in force in selected year
            elif future:
                col, fcol, brd, dash, bw = "#33415b", "#9fb3d0", "#5a6068", True, 1     # not yet in force at Y
            else:
                col, fcol, brd, dash, bw = "#3f444b", "#aeb4bc", "#5a6068", True, 1     # superseded / repealed (inactive)
            tag = ("currently in force" if vr["fate"] == "current"
                   else f"repealed {vr['end_year']}" if vr["fate"] == "repealed"
                   else f"superseded {vr['end_year']}")
            head = f"§{lbl}" + (f"  {topic[:16]}" if rank == 0 else "")
            net.add_node(nid, label=f"{head}\n{span}", level=level, shape="box",
                         color={"background": col, "border": brd}, borderWidth=bw,
                         shapeProperties={"borderDashes": dash},
                         font={"color": fcol, "size": 12 if rank == 0 else 11},
                         title=f"§{lbl} — {topic}\nin force {span}  ({tag})\ncause: {cause_of(lbl, vr)}\n\n{vr['text']}")
            if rank == 0 and show_containers:
                net.add_edge(lbl.rsplit(".", 1)[0], nid, color=_EDGE, width=1)
            if rank > 0:                                 # newer --replaces--> this older version
                newer = f"{lbl}#{desc[rank - 1]['start_v']}"
                net.add_edge(newer, nid, color="#8a8f98", dashes=True, label="replaces",
                             title=f"{cause_of(lbl, desc[rank - 1])} — replaced the {vr['start_year']} version",
                             font={"size": 9, "color": "#aeb4bc"})

    if show_refs:
        for s, d, ph in gs["refs"]:
            sn, dn = node_at(s, v_star), node_at(d, v_star)
            if sn and dn:
                net.add_edge(sn, dn, color="#5aa0ff", title=f"references: {ph}", label="ref",
                             font={"size": 9, "color": "#5aa0ff"})
    if show_lineage:
        for o, n, t in gs["lineage"]:
            on, nn = node_at(o, v_star), node_at(n, v_star)
            if on and nn:
                net.add_edge(on, nn, color="#ff6b6b", dashes=True, title=f"re-enacts: {t}", label="re-enacts",
                             font={"size": 9, "color": "#ff6b6b"})
    if show_amends:
        for am in gs["amends"]:
            targets = []
            for op, l in am["changes"]:
                if op == "REPEAL":
                    tgt = next((f"{l}#{vr['start_v']}" for vr in cvers.get(l, []) if vr["end_v"] == am["v"]), None)
                elif (l, am["v"]) in vlevel:
                    tgt = f"{l}#{am['v']}"
                else:
                    tgt = None
                if tgt:
                    targets.append((op, l, tgt))
            if not targets:
                continue
            def _still(op, l):                            # is this amendment's change still in effect?
                vlist = cvers.get(l, [])
                if not vlist:
                    return False
                if op == "REPEAL":
                    return not any(vr["start_v"] >= am["v"] for vr in vlist)
                return vlist[-1]["start_v"] == am["v"] and vlist[-1]["fate"] == "current"
            still = any(_still(op, l) for op, l in am["changes"])
            gcol = "#caa024" if still else "#6e6326"      # dim gold = the amendment was later superseded
            lvl = min([vlevel.get((l, am["v"]), 4) for _op, l, _t in targets] or [4])
            anid = f"Am{am['number']}"
            net.add_node(anid, label=f"Amend.{am['number']}\n{am['year']}", level=lvl, shape="hexagon",
                         color={"background": gcol, "border": "#e0c040"},
                         font={"color": "#111" if still else "#cabf80", "size": 11},
                         title=f"Amendment No. {am['number']} of {am['year']} (took effect edition {am['v']})"
                               + ("" if still else " — its change was later superseded"))
            for op, l, tgt in targets:
                net.add_edge(anid, tgt, color=gcol, label=op.lower()[:6], title=op,
                             font={"size": 9, "color": gcol})
    net.set_options(_json.dumps({
        "layout": {"hierarchical": {"enabled": True, "direction": "UD", "sortMethod": "directed",
                   "levelSeparation": 140, "nodeSpacing": 150, "treeSpacing": 230,
                   "blockShifting": True, "edgeMinimization": True, "parentCentralization": True}},
        "physics": {"enabled": False},
        "interaction": {"hover": True, "navigationButtons": True, "tooltipDelay": 80, "keyboard": True},
        "edges": {"smooth": {"enabled": True, "type": "cubicBezier", "forceDirection": "vertical", "roundness": 0.45},
                  "arrows": {"to": {"enabled": True, "scaleFactor": 0.5}},
                  "font": {"size": 9, "color": "#9aa0a6", "strokeWidth": 0}},
        "nodes": {"borderWidth": 1},
    }))
    try:
        html = net.generate_html(notebook=False)
    except Exception:
        import tempfile
        tf = tempfile.NamedTemporaryFile(suffix=".html", delete=False)
        try:
            net.write_html(tf.name, notebook=False, open_browser=False)
        except TypeError:
            net.write_html(tf.name)
        html = Path(tf.name).read_text()
    components.html(html, height=665, scrolling=False)
    st.markdown('<span class="cap">Reading the graph &nbsp;·&nbsp; '
                '<b style="color:#2e9e4f">green</b> = the clause version <b>in force in the selected year</b>; &nbsp;'
                '<b style="color:#9aa0a6">grey &amp; dashed</b> = an older version, now <b>superseded or repealed</b> '
                '(still shown, inactive); &nbsp;<b style="color:#7fa0d0">faint blue</b> = a version <b>not yet in force</b> '
                'as of that year. &nbsp;A grey <b>“replaces”</b> arrow runs from each version back to the one it replaced. '
                '&nbsp;Gold hexagons are <b>amendments</b> (dimmed if the amendment’s change was itself later superseded), '
                'each wired to the version it created. &nbsp;Blue = references · red dashed = repeal→re-enact lineage. '
                '&nbsp;Drag to pan, scroll to zoom, <b>hover any version for its full text</b>; toggle the layers above '
                'to declutter, and scrub the year slider to watch the green highlight move along each version chain.</span>',
                unsafe_allow_html=True)

    # ── node inspector: pick a clause → its children + details (click-to-explore) ──
    st.markdown("#### Inspect a node — children & details")
    isel = st.selectbox("Node", all_nodes,
                        index=all_nodes.index("3.1.1") if "3.1.1" in all_nodes else 0, key="inspect_node")
    kids = [n for n in all_nodes if "." in n and n.rsplit(".", 1)[0] == isel and n != isel]
    ic1, ic2 = st.columns([3, 2])
    is_article = isel in gs["labels"]
    with ic1:
        st.markdown(f"**§{isel} — {gs['topic'].get(isel) or '(container clause)'}**")
        if is_article:
            cur = gs["hist"][isel][v_star]["text"]
            st.write(cur or "_(repealed / not in force as of this edition)_")
            amds = [a for a in gs["amends"] if any(l == isel for _op, l in a["changes"])]
            if amds:
                st.markdown("**Amendments touching this clause:** " + ", ".join(
                    f"No.{a['number']} of {a['year']} "
                    f"({[op for op, l in a['changes'] if l == isel][0].lower()})" for a in amds))
            rin = [s for s, d, _p in gs["refs"] if d == isel]
            rout = [d for s, d, _p in gs["refs"] if s == isel]
            if rin or rout:
                st.markdown("**References:** " +
                            (f"referenced by {', '.join('§' + x for x in rin)}. " if rin else "") +
                            (f"references {', '.join('§' + x for x in rout)}." if rout else ""))
        else:
            st.caption("Container clause (chapter/section) — expand its children below.")
    with ic2:
        st.markdown("**Children (sub-clauses):**")
        st.markdown(("  ·  ".join(f"§{k}" for k in kids)) if kids else "_leaf — no children_")
        if is_article:
            stt = gs["status"][isel]
            st.markdown(f"**History:** introduced edition {stt['first_v']} · changed "
                        f"{stt['n_changes']}× · " + ("repealed" if stt["repealed_v"] else "currently live"))

    # ── snapshot table as of the year ──
    st.markdown(f"#### Rules in force as of {yr}")
    snap = []
    for lbl in gs["labels"]:
        h = gs["hist"][lbl]; t = h[v_star]["text"]
        if t is None:
            continue
        amended_here = (v_star > 0 and h[v_star - 1]["text"] is not None and t != h[v_star - 1]["text"])
        new_here = gs["status"][lbl]["first_v"] == v_star and v_star > 0
        badge = "🟢 NEW" if new_here else ("🟠 AMENDED" if amended_here else "· unchanged")
        snap.append({"§": lbl, "topic": gs["topic"].get(lbl) or "", "status": badge, "text": t})
    st.dataframe(snap, use_container_width=True, hide_index=True,
                 column_config={"text": st.column_config.TextColumn(width="large")},
                 height=min(60 + 32 * len(snap), 420))
    repealed = [lbl for lbl in gs["labels"] if gs["hist"][lbl][v_star]["text"] is None
                and gs["status"][lbl]["first_v"] is not None and gs["status"][lbl]["first_v"] <= v_star]
    if repealed:
        st.markdown(f"**Repealed / outdated as of {yr}:** " +
                    ", ".join(f"§{l}" for l in repealed) + "  *(governed an earlier edition; no longer in force)*")

    # ── amendments + a per-clause version timeline ──
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("#### Amendments")
        st.dataframe([{"amendment": f"No. {a['number']} of {a['year']}", "takes effect": f"edition {a['v']} ({gs['years'][a['v']]})",
                       "changes": ", ".join(f"{op.lower()} §{l}" for op, l in a["changes"])} for a in gs["amends"]],
                     use_container_width=True, hide_index=True, height=200)
        if gs["lineage"]:
            st.markdown("**Lineage (repeal → re-enact):** " +
                        "; ".join(f"§{o} → §{n}" for o, n, _t in gs["lineage"]))
        if gs["refs"]:
            st.markdown("**References:** " + "; ".join(f"§{s} → §{d}" for s, d, _p in gs["refs"]))
    with cc2:
        st.markdown("#### Version timeline of a clause")
        multi = [l for l in gs["labels"] if gs["status"][l]["n_changes"] > 0 or gs["status"][l]["repealed_v"]]
        sel = st.selectbox("Clause", multi or gs["labels"],
                           index=(multi or gs["labels"]).index("3.1.1") if "3.1.1" in (multi or gs["labels"]) else 0)
        tl = []
        prev = None
        for r in gs["hist"][sel]:
            if r["text"] is None:
                state = "✖ repealed" if prev is not None else "— (not yet)"
            elif prev is None:
                state = "● introduced"
            elif r["text"] != prev:
                state = "✎ amended"
            else:
                state = "= (unchanged)"
            current = " ⟵ current" if r["v"] == gs["max_v"] and r["text"] is not None else \
                      (" (outdated)" if r["text"] is not None else "")
            tl.append({"edition": f"{r['year']} (v{r['v']})", "state": state + current,
                       "text": (r["text"] or "")[:130]})
            prev = r["text"] if r["text"] is not None else prev
        st.dataframe(tl, use_container_width=True, hide_index=True,
                     column_config={"text": st.column_config.TextColumn(width="large")}, height=230)
        st.markdown(f'<span class="cap">§{sel} changed '
                    f'{gs["status"][sel]["n_changes"]} time(s)' +
                    ('; repealed.' if gs["status"][sel]["repealed_v"] else '.') + '</span>',
                    unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# ④ WHAT WE FOUND
# ════════════════════════════════════════════════════════════════════════════
def _sum(d):
    t = [0, 0]
    for _c, v in d.items():
        t[0] += v[0]; t[1] += v[1]
    return t


with TABS[3]:
    st.markdown("### What we found — and where structure actually wins")
    st.markdown("An honest map of *where* keeping the version + relational structure earns its keep — "
                "and, just as honestly, where a frontier LLM already wins on its own.")

    # ── 1 · version-awareness is required ──
    st.markdown("#### 1 · You can't ignore versions")
    st.success("**Required, not optional.** A system that ignores *which version is in force* fails "
               "almost everything time-sensitive.")
    if method:
        db = _sum(method["cat_acc"]["B"]["dateblind"])
        st.markdown(f"- **Date-blind** (always answers from the *latest* text): **{pct(db)}** on "
                    "version-sensitive questions.")
    if leaderboard:
        nr = _sum(leaderboard["acc"]["naive_rag"])
        st.markdown(f"- **Naive RAG** (most-similar *current* clauses, then answer): **{pct(nr)}** — "
                    f"no version logic. (system: {leaderboard.get('model','—')})")

    st.divider()
    # ── 2 · single lookups are NOT where structure wins ──
    st.markdown("#### 2 · Single-clause look-ups are *not* where structure wins")
    st.warning("**Said plainly.** Hand a frontier model (gpt-4o) the **whole rulebook** and ask a "
               "single-fact question — *“what was rule X in 2008?”* — and it nails it at every "
               "difficulty we scaled: deeper reference chains, more amendments, even arithmetic "
               "across versions. When a model can read everything, look-ups are easy. So this is "
               "**not** where we claim structure helps — and we don't.")
    if hardtier:
        P = lambda x: f"{100*x[1]//max(x[0],1)}%"
        rows = [{"difficulty (hops × amendments)": f"{t['H']} × {t['A']}",
                 "gpt-4o (whole rulebook)": P(t["llm"]),
                 "1-hop shortcut": P(t["fair"]),
                 "date-blind": P(t["dateblind"])} for t in hardtier["tiers"]]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.markdown('<span class="cap">Chains 2→6 hops, amendments 4→12 — gpt-4o stays at ceiling. '
                    'Chain depth and version depth alone don\'t challenge a model that can read the '
                    'whole document.</span>', unsafe_allow_html=True)

    st.divider()
    # ── 3 · WHERE STRUCTURE WINS ① — relational / aggregate ──
    st.markdown("#### 3 · Where structure wins ① — relational & aggregate questions")
    st.success("**This is the real case.** When the answer lives in **no single clause** but must be "
               "**computed across the whole structure** — counting, ranking, joining versions × "
               "amendments × references — a frontier LLM that has read the entire corpus **still gets "
               "it wrong**, while a structured store answers exactly.")
    if analytic:
        a = analytic["acc"]; n = analytic["n"]
        st.dataframe([
            {"system": "graph (structured)", "aggregate queries": f"{a['ours']}/{n}"},
            {"system": "SQL / structured store", "aggregate queries": f"{a['sql']}/{n}"},
            {"system": "long-context LLM (whole corpus)", "aggregate queries": f"{a['lc']}/{n}"},
            {"system": "retrieval (RAG)", "aggregate queries": f"{a['retr']}/{n}"},
        ], use_container_width=True, hide_index=True)
        st.markdown('<span class="cap">Questions like “which rule was amended the most?” or “how '
                    'many rules were in force in 2015?”. The structured store computes them exactly; '
                    'the LLM — with the entire corpus in context — and plain retrieval do not. '
                    f'Small set (n={n}): a proof of concept, and the direction we are scaling.</span>',
                    unsafe_allow_html=True)

    st.divider()
    # ── 4 · WHERE STRUCTURE WINS ② — retrieval under version depth ──
    st.markdown("#### 4 · Where structure wins ② — retrieval under version depth")
    st.success("**And it grows with depth.** In the realistic setting the model must *fetch* the "
               "right version. Version-blind retrieval **collapses as the history deepens**, while "
               "version-aware (structured) retrieval **holds**.")
    if retrieval:
        P = lambda x: f"{100*x[1]//max(x[0],1)}%"
        rows = [{"amendments in history": c["A"],
                 "naive RAG (version-blind)": P(c["naive"]),
                 "version-aware (structure)": P(c["version_aware"]),
                 "date-blind": P(c["date_blind"])} for c in retrieval["cells"]]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.markdown(f'<span class="cap">gpt-4o answering from the top-{retrieval["topk"]} retrieved '
                    'excerpts. As the history grows (2→14 amendments), naive RAG falls off a cliff '
                    'while version-aware retrieval stays high.</span>', unsafe_allow_html=True)

    with st.expander("📐 Reference-system map — the honest detail on single look-ups"):
        if method:
            ca = method["cat_acc"]["B"]
            labelmap = {"as_of_multi": "point-in-time", "change_multi": "amendment change",
                        "cross_ref": "cross-reference", "temporal_cross_ref": "temporal cross-ref",
                        "temporal_multi_hop": "multi-hop"}
            rows = [{"question type": name,
                     "graph (structured)": pct(ca["ours"].get(c, [0, 0])),
                     "text-parser": pct(ca["iter"].get(c, [0, 0])),
                     "version-aware (1-hop)": pct(ca["fair"].get(c, [0, 0])),
                     "date-blind": pct(ca["dateblind"].get(c, [0, 0]))} for c, name in labelmap.items()]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        st.markdown("**Reading (a caveat we own):** date-blind fails everything version-sensitive — "
                    "but on these single look-ups the **graph ties the plain text-parser**. When a "
                    "reference is an explicit section number, structure adds nothing a regex doesn't. "
                    "That's exactly why the contribution lives in **relational/aggregate** questions "
                    "(③) and **retrieval under depth** (④), not here.")

    st.info("**The bottom line.** When a model can read the whole rulebook, single look-ups are easy "
            "— structure doesn't help there, and we say so. Structure's real value is in **computing "
            "over the relational/temporal structure** (aggregates a full-context LLM still gets "
            "wrong) and **retrieving the right version at scale**. The direction we're taking the "
            "project: make those relational-temporal questions the **core** of the benchmark, with a "
            "graph-RAG baseline (**SAT-Graph-RAG**) that navigates the structure to answer them.")

# ════════════════════════════════════════════════════════════════════════════
# ⑤ IS IT TRUSTWORTHY?  (part 1 — proof-points)
# ════════════════════════════════════════════════════════════════════════════
with TABS[4]:
    st.markdown("### Is it trustworthy? — how we know a synthetic benchmark is good")
    st.markdown("A fair question for any **machine-made** benchmark. Here are the proof-points, "
                "each one a check we actually ran. Open any for the detail.")

    with st.expander("✅ 1 · Contamination-free — the model can't have memorised it", expanded=True):
        c = (probe or {}).get("A3_contamination", {}) if probe else {}
        m = next(iter(c.values()), {}) if isinstance(c, dict) else {}
        real = m.get("real_game_closedbook"); ours = m.get("invented_closedbook")
        if real and ours:
            st.markdown(f"Closed-book (no rulebook shown), models answer **real** famous games "
                        f"**{round(100*real[2])}%** but **our** invented games **{round(100*ours[2])}%** "
                        f"({ours[0]}/{ours[1]} correct).")
        else:
            st.markdown("Closed-book (no rulebook shown), models answer **real** famous games "
                        "well but **our** invented games essentially **0%**.")
        st.caption("Success therefore can't come from memory — only from reading the versioned rules.")

    with st.expander("✅ 2 · The gold is computed, not judged — and it caught a bad AI grader"):
        st.markdown("Every answer is recomputed from the change-log by a fixed rule — no human "
                    "types it, no AI judges it. That rigor paid off:")
        ov = (validation or {}).get("A7_judge_false_positives", {}).get("overall") if validation else None
        if isinstance(ov, dict) and ov.get("fp_rate_of_judge_positives") is not None:
            rate = round(100 * ov["fp_rate_of_judge_positives"])
            st.markdown(f"- An LLM-as-judge wrongly accepted **{rate}%** of its *positive* verdicts "
                        f"({ov.get('false_positives','—')} wrong answers marked correct). The "
                        f"deterministic metric exposed it; we discarded the judge.")
        else:
            st.markdown("- An LLM-as-judge marked **over a quarter** of wrong reference answers as "
                        "*correct*. The deterministic metric exposed it; we discarded the judge.")

    with st.expander("✅ 3 · The auto-grader is audited"):
        sa = scorer_audit or {}
        if sa:
            st.markdown(
                f"- Gold passes its own check: **{sa.get('items',0)-sa.get('fn',0)}/{sa.get('items',0)}** "
                f"(false negatives: {sa.get('fn','—')}).\n"
                f"- Sibling/wrong clauses correctly rejected: only **{sa.get('sibling_fp','—')}** "
                f"false accepts out of **{sa.get('sibling_total','—')}** adversarial pairs.\n"
                f"- Number handling exact: **{sa.get('digit_pass','—')}/{sa.get('digit_total','—')}**; "
                f"paraphrases of the right answer are accepted, wrong values fail.")
        st.caption("Built so a right answer in different words passes, but the wrong version's "
                   "text never does.")

    with st.expander("✅ 4 · It needs the skill — shortcuts score near chance"):
        fl = (validation or {}).get("A1_floors", {}) if validation else {}
        st.markdown("- Ignore the date → ≈**0%** on time-sensitive questions.\n"
                    "- Remove the rulebook entirely → accuracy collapses to the **guessing floor**.")
        if fl.get("note"):
            st.caption(fl["note"])

    with st.expander("✅ 5 · Anchored to real law — external validity"):
        st.markdown("A slice of the real **Computer Misuse Act 1990** (official point-in-time "
                    "legislation, Open Government Licence) is graded against its **own official "
                    "text** and run through the **same engine** as the invented games.")
        if anchor_sys and anchor_sys.get("total"):
            lv = anchor_sys["total"].get("located_version")
            if lv:
                st.caption(f"Honest scope: on real statutory text, once the right section is "
                           f"located, resolving the in-force version clearly beats ignoring the "
                           f"date — and automatic structure extraction on real law is itself an "
                           f"open problem we report ({lv[1]}/23 located+resolved).")

    with st.expander("✅ 6 · Meets the field's standards · 🟡 human study in progress"):
        st.markdown("Each design choice maps to a published standard for trustworthy datasets "
                    "(see the table below). Two checks are **human-in-the-loop and underway**: a "
                    "two-rater agreement study on the gold and scorer, and an independently-written "
                    "held-out phrasing set. You can help run them in **Contribute**.")

    st.markdown("#### Honest limitations")
    st.markdown(
        "- **Synthetic domain.** Invented games, not real contracts — mitigated by the real-law "
        "anchor and the contamination proof, but a taste call for some venues.\n"
        "- **Difficulty is corpus-specific.** Frontier models solve the full-dump setting; the hard "
        "part is retrieval under depth and the open problems (implicit-reference detection, real-law "
        "structure induction), which we report rather than hide.\n"
        "- **Model coverage.** The leaderboard is a first pass; a broader multi-model sweep is "
        "future work.")

# ════════════════════════════════════════════════════════════════════════════
# ⑥ CONTRIBUTE — RATING TASK (IAA studies A & B) — one-click rating with saved progress
# ════════════════════════════════════════════════════════════════════════════
import csv as _csv

IAA_DIR = DATA / "iaa"


@st.cache_data
def _load_study(study):
    rows = []
    with open(IAA_DIR / f"study_{study}.csv", newline="") as f:
        for r in _csv.DictReader(f):
            rows.append(r)
    return rows


def _prog_path(rater, study):
    safe = "".join(c for c in rater.lower() if c.isalnum() or c in "-_")[:24]
    return IAA_DIR / f"ratings_{safe}_{study}.json"


def _load_prog(rater, study):
    p = _prog_path(rater, study)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_prog(rater, study, prog):
    _prog_path(rater, study).write_text(json.dumps(prog, indent=1))


def _export_csv(rater, study, items, prog):
    safe = "".join(c for c in rater.lower() if c.isalnum() or c in "-_")[:24]
    out = IAA_DIR / f"rater_{safe}_{study}.csv"
    with open(out, "w", newline="") as f:
        w = _csv.writer(f)
        hdr = list(items[0].keys())
        w.writerow(hdr)
        for it in items:
            row = dict(it)
            row["RATING (yes / no / unclear)"] = prog.get(it["item_id"], "")
            w.writerow([row.get(h, "") for h in hdr])
    return out


with TABS[5]:
    st.markdown("## ⭐ The Rating Task — help check the benchmark, one card at a time")
    st.markdown("""
**What is this?** A computer built this quiz benchmark — the questions *and* the official
answers were produced automatically from each game's rule history. Before we can publish it,
**real people** (that's you!) must confirm two things:

1. **Study A** — *"Is the official answer really an answer to the question?"* You read a
   question about an invented board game and the official answer, and judge whether the
   answer actually answers **that** question. No game knowledge needed — everything you need
   is on the card.
2. **Study B** — *"Did this AI get it right?"* Same idea, but now an AI's answer is shown
   too, and you judge whether **the AI's answer** says the same essential thing as the
   official answer. Different wording is fine — only the **meaning of the key fact** matters
   (e.g. the right number of points).

**How to do it** (it really is this simple):
- Type your name below — your progress is **saved automatically** after every click, so you
  can stop anytime and continue later from the same card.
- Read the card, click one of the three big buttons. That's it. Next card appears.
- **✅ YES** = the answer is right · **❌ NO** = it's wrong / answers something else ·
  **🤷 UNCLEAR** = you genuinely can't tell (e.g. the text is cut off — some AI answers are
  trimmed at ~150 characters and marked *TRUNCATED*).
- Made a mistake? Use **⬅ previous card** and click a different button.
- Two different people must each do both studies **without discussing the cards**. When both
  are done, press *Export my ratings* and tell the maintainer.

⏱ Study A ≈ 50 min · Study B ≈ 75 min. You can split it over as many sittings as you like.
""")
    st.info("🛈 **You never need to open a game, find a file, or look up a version.** Everything "
            "needed to judge a card is the text **on that card**. You are *not* fact-checking the "
            "rulebook — the official answer was computed automatically and is taken as correct. You "
            "only check whether it **responds to the question** (Study A), or whether the **AI's "
            "answer matches it** (Study B). Each card should take well under a minute.")
    with st.expander("👀  See a worked YES / NO example (30 seconds — makes the rest obvious)"):
        st.markdown("""
**Study A** — *does the official answer respond to the question?*
- **Q:** “In Inkfen, how many actions did an inkmaker take each round in 2013?”
  **Official answer:** “On each round an inkmaker takes exactly **three** actions …” → **✅ YES**
  *(it states the asked thing — the number of actions. You do **not** verify “three” against any game file.)*
- **Q:** “…what did Amendment No. 1 change the scoring to?”
  **Official answer:** “The contest is won by the player with the most coins.” → **❌ NO**
  *(that answers a different question — it never says what the amendment changed the scoring to.)*

**Study B** — *does the AI's answer convey the official answer's key fact?*
- **Official:** “…scored at **eight** points.” **AI:** “Each flask is worth **8** pts.” → **✅ YES** *(same fact, different words.)*
- **Official:** “…scored at **eight** points.” **AI:** “See the scoring rule in section 3.2.” → **❌ NO** *(points elsewhere, never states the fact.)*
- Either box **cut off** before the key fact (marked *TRUNCATED*) and you can't tell → **🤷 UNCLEAR**.
""")
    rc1, rc2 = st.columns([2, 2])
    rater = rc1.text_input("Your name (this keys your saved progress)", key="iaa_rater")
    study = rc2.radio("Which study?", ["A", "B"], horizontal=True, key="iaa_study")
    if rater.strip():
        items = _load_study(study)
        prog = _load_prog(rater, study)
        done = sum(1 for it in items if it["item_id"] in prog)
        st.progress(done / len(items), text=f"**{done} / {len(items)} cards rated** "
                    f"({'🎉 ALL DONE — export below!' if done == len(items) else 'keep going!'})")
        # current position: first unrated, or session override
        poskey = f"iaa_pos_{rater}_{study}"
        if poskey not in st.session_state:
            st.session_state[poskey] = next((i for i, it in enumerate(items)
                                             if it["item_id"] not in prog), len(items) - 1)
        i = max(0, min(st.session_state[poskey], len(items) - 1))
        it = items[i]
        prev = prog.get(it["item_id"])
        st.markdown(f"#### Card {i + 1} of {len(items)} — `{it['item_id']}`"
                    + (f" &nbsp; *(your current answer: **{prev.upper()}** — click to change)*" if prev else ""))
        st.caption("🛈 Judge from the boxes below only — no need to open any game or look up a version.")
        st.info(f"**QUESTION:**\n\n{it['question']}")
        st.success(f"**OFFICIAL ANSWER:**\n\n{it['gold_answer']}")
        if study == "B":
            trunc = it.get("answer_may_be_truncated", "")
            st.warning(f"**THE AI'S ANSWER{' (⚠ cut off at the end — judge what you can see)' if trunc else ''}:**"
                       f"\n\n{it['model_answer']}")
            st.caption("Judge ONLY this: does the AI's answer convey the **official answer's** key "
                       "fact? Different wording is fine — compare the two boxes. 'Go see section X' "
                       "without the actual content = NO. You don't need anything beyond these boxes.")
        else:
            st.caption("Judge ONLY this: does the official answer **respond to what the question "
                       "asks**? It was computed automatically and is taken as correct — you are **not** "
                       "fact-checking it against any game. YES = it states the asked thing (extra rule "
                       "text is fine); NO = it answers something else or is cut off before the asked "
                       "fact; UNCLEAR = you genuinely can't tell.")
        b1, b2, b3 = st.columns(3)

        def _rate(val, idx=i, item_id=it["item_id"]):
            prog[item_id] = val
            _save_prog(rater, study, prog)
            nxt = next((j for j in range(len(items)) if items[j]["item_id"] not in prog), idx)
            st.session_state[poskey] = nxt if nxt != idx or idx >= len(items) - 1 else idx + 1

        b1.button("✅  YES", key=f"y{i}{study}", use_container_width=True,
                  on_click=_rate, args=("yes",))
        b2.button("❌  NO", key=f"n{i}{study}", use_container_width=True,
                  on_click=_rate, args=("no",))
        b3.button("🤷  UNCLEAR", key=f"u{i}{study}", use_container_width=True,
                  on_click=_rate, args=("unclear",))
        nv1, nv2, nv3 = st.columns([1, 1, 2])
        nv1.button("⬅ previous card", key=f"pv{i}{study}", disabled=i == 0,
                   on_click=lambda: st.session_state.update({poskey: i - 1}))
        nv2.button("next card ➡", key=f"nx{i}{study}", disabled=i >= len(items) - 1,
                   on_click=lambda: st.session_state.update({poskey: i + 1}))
        if done == len(items):
            if nv3.button("📤 Export my ratings (give the file to the maintainer)",
                          key=f"exp{study}", use_container_width=True):
                out = _export_csv(rater, study, items, prog)
                st.success(f"Saved: `{out}` — done! Repeat for the other study if you haven't.")
    else:
        st.warning("⬆️ Type your name to start (or resume) — progress is saved per name.")

# ════════════════════════════════════════════════════════════════════════════
# ⑥ CONTRIBUTE — PHRASING TASK — independently-authored implicit-reference sentences
# ════════════════════════════════════════════════════════════════════════════
PHRASE_FILE = IAA_DIR / "heldout_phrasings_external.txt"

with TABS[5]:
    st.markdown("## ✍️ The Phrasing Task — write 10–20 sentences in YOUR own words")
    st.markdown("""
**What is this?** Rulebooks sometimes say *"whoever does X gets the standard punishment"*
**without** quoting a section number — the punishment is defined elsewhere in the book.
Our software tries to **detect** such hidden cross-references automatically. To test it
fairly, the test sentences must be written by someone **other than the person who built
the detector** — that's you.

**Your job:** write **10–20 single sentences**. Every sentence must do BOTH of these:
1. 🎲 **Name a misdeed** in a game or contest — invent anything: cheating, knocking over a
   rival's pieces, ignoring the referee, sneaking extra turns…
2. ⚖️ **Say the offender gets the punishment the rulebook defines elsewhere** — but
   **WITHOUT** writing a section number (no "section 3.2.1") and **WITHOUT** saying what
   the punishment actually is (no "loses 5 points").

Use `{offense}` for the misdeed and `{actor}` for the player if you like, or just write
concrete sentences. **Vary your wording as much as you can** — that variety is the whole
point of the test.

**Shape examples — do NOT copy these words, invent your own:**
- *"Anyone caught {offense} faces the same consequences the rules lay down for foul play."*
- *"{offense} costs the {actor} dearly: the rulebook's usual response to misconduct applies."*

🚫 **One rule for fairness:** don't look at the files `v4h_eval.py` or `v4h_gen.py` before
writing (they contain the detector's trigger words — peeking would spoil the test). And the
app deliberately shows **no feedback** about which sentences the detector catches.
""")
    existing = PHRASE_FILE.read_text().strip().splitlines() if PHRASE_FILE.exists() else []
    st.progress(min(1.0, len(existing) / 10),
                text=f"**{len(existing)} sentence(s) saved** — goal: at least 10, up to 20"
                + (" 🎉 goal reached, add more if you like!" if len(existing) >= 10 else ""))
    if existing:
        with st.expander(f"See / remove my {len(existing)} saved sentences"):
            for k, line in enumerate(existing):
                cc1, cc2 = st.columns([6, 1])
                cc1.markdown(f"{k + 1}. {line}")
                if cc2.button("🗑", key=f"del{k}"):
                    existing.pop(k)
                    PHRASE_FILE.write_text("\n".join(existing) + ("\n" if existing else ""))
                    st.rerun()
    new = st.text_area("Type ONE new sentence here:", key="phr_new",
                       placeholder="e.g.  A {actor} who is found {offense} answers for it the way the code answers every breach.")
    if st.button("➕ Save this sentence", use_container_width=True):
        s = " ".join(new.split())
        import re as _re
        if len(s) < 25:
            st.error("Too short — write a full sentence (≥ 25 characters).")
        elif _re.search(r"section\s+\d|§\s*\d|\d+\.\d+\.\d+", s, _re.I):
            st.error("No section numbers allowed! Refer to the punishment WITHOUT citing where it is.")
        elif s in existing:
            st.error("You already saved exactly this sentence — vary the wording!")
        elif len(existing) >= 20:
            st.warning("You have 20 — that's the maximum. Delete one if you want to swap.")
        else:
            IAA_DIR.mkdir(exist_ok=True)
            existing.append(s)
            PHRASE_FILE.write_text("\n".join(existing) + "\n")
            st.success("Saved! Write the next one — vary the wording.")
            st.rerun()
    if len(existing) >= 10:
        st.success(f"✅ {len(existing)} sentences saved to `{PHRASE_FILE.name}`. You're done — "
                   "tell the maintainer, and the detector will be measured on them as-is.")


# ════════════════════════════════════════════════════════════════════════════
# ⑤ IS IT TRUSTWORTHY?  (part 2 — literature standards, renders in the same tab)
# ════════════════════════════════════════════════════════════════════════════
with TABS[4]:
    st.markdown("---")
    st.markdown("#### 📚 Does it follow the field's rules for good benchmarks?")
    st.markdown("Rather than inventing our own quality bar, we adopted the standards the research "
                "community already accepts — and tied each to the paper that set it, so every "
                "claim is auditable against prior art.")
    _STD = [
        ("1 · Deterministic, computed answers", "answers recomputed from a change-log", "✅ met"),
        ("2 · Contamination-free", "invented games no model has seen", "✅ met"),
        ("3 · Needs the skill (shortcut floors)", "date-blind / no-rulebook ≈ chance", "✅ met"),
        ("4 · Calibrated difficulty", "harder with more amendments, hops, retrieval depth", "✅ met"),
        ("5 · Held-out generalisation", "fresh games + unseen phrasings", "🟡 in progress"),
        ("6 · Validate gold & scorer", "audit + two-rater human study", "🟡 in progress"),
        ("7 · One skill per category", "each category isolates one capability", "✅ met"),
        ("8 · Docs & licensing", "datasheet + Croissant + CC-BY-4.0", "✅ met"),
        ("9 · Anchored to real data", "real Computer Misuse Act 1990 slice", "🟡 in progress"),
        ("10 · Multiple models + statistics", "broader model sweep", "🟡 in progress"),
    ]
    st.table([{"literature standard": s, "how we follow it": idea, "status": status}
              for s, idea, status in _STD])
    st.markdown("**Six of ten are fully met; the other four are in progress and honestly scoped** — "
                "every gap is shown, not hidden.")
    with st.expander("Which papers these standards come from"):
        st.markdown(
            "Deterministic computed answers — **bAbI, RuleTaker, ProofWriter, ProntoQA, Test of "
            "Time**; contamination-free — **Test of Time, ProntoQA, RULER**; shortcut floors — "
            "**RuleTaker, HANS**; calibrated difficulty — **RuleTaker proof-depth, Test of Time "
            "hop-count**; held-out generalisation — **CLUTRR, SCAN/gSCAN**; gold-and-metric "
            "validation — **RuleTaker ParaRules, NeurIPS Datasets & Benchmarks**; one-skill-per-"
            "category — **bAbI's 20 tasks**; documentation & licensing — **Datasheets for Datasets, "
            "MLCommons Croissant**; real-data anchoring — **LegalBench, CUAD, TimeQA, VersionRAG**; "
            "multi-model with statistics — **BetterBench**.")
    rc1, rc2 = st.columns(2)
    rc1.success("**Where we stand** — contamination-free, deterministic gold, honest baseline map, "
                "and a measured difficulty story (retrieval under version depth).")
    rc2.info("**What's left** — finish the two human studies, broaden the model sweep, widen the "
             "real-law slice. Then it's submission-ready.")


# ════════════════════════════════════════════════════════════════════════════
# ⑦ SLIDE VISUALS — screenshot-ready figures for the presentation
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data
def _qa_examples():
    """One real (category, question, computed gold) example per category."""
    from games_bench.v4_games import GAMES as _G, derive_gold as _dg, _corpus as _gc
    want = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
            "temporal_multi_hop", "reenact_current", "reenact_history"]
    pretty = {"as_of_multi": "Point-in-time", "change_multi": "Amendment change",
              "cross_ref": "Cross-reference", "temporal_cross_ref": "Temporal cross-ref",
              "temporal_multi_hop": "Multi-hop (follow a chain)",
              "reenact_current": "Repeal & re-enact (current)",
              "reenact_history": "Repeal & re-enact (history)"}
    tests = {"as_of_multi": "the rule in force on a past date",
             "change_multi": "what a named amendment changed a rule to",
             "cross_ref": "follow a reference to another rule",
             "temporal_cross_ref": "follow a reference, as of a past date",
             "temporal_multi_hop": "a multi-step reference chain, as of a date",
             "reenact_current": "a rule repealed then re-enacted — its current form",
             "reenact_history": "whether a rule existed in a past edition"}
    out = {}
    for game in _G:
        corpus = _gc(game)
        for q in game["questions"]:
            c = q["category"]
            if c in want and c not in out:
                try:
                    _v, gold = _dg(game, corpus, q)
                except Exception:
                    continue
                out[c] = (pretty[c], tests[c], q["query"], gold)
        if len(out) >= len(want):
            break
    return [out[c] for c in want if c in out]


@st.cache_data
def _versioned_example():
    """A single clause shown across all its distinct versions over time."""
    for g in GAMES:
        gs = game_struct(g["id"])
        for lbl in sorted(gs["labels"], key=lambda l: -gs["status"][l]["n_changes"]):
            if gs["status"][lbl]["n_changes"] >= 2:
                rows, prev = [], None
                for r in gs["hist"][lbl]:
                    t = r["text"]
                    if t and t != prev:
                        rows.append({"in force from": r["year"], f"text of §{lbl}": t})
                        prev = t
                amds = [f"No. {a['number']} of {a['year']}" for a in gs["amends"]
                        if any(l == lbl for _op, l in a["changes"])]
                return gs["title"], lbl, rows, amds
    return None, None, [], []


with TABS[6]:
    st.markdown("## 📊 Slide Visuals — screenshot-ready")
    st.caption("Self-contained figures to drop into the talk. Toggle ☀️ / 🌙 at the top for a light "
               "or dark background, then screenshot any block below.")

    # ── key numbers ──
    st.markdown("### Key numbers")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Corpora", "3", "controlled · generated · real-law")
    k2.metric("Question types", "8")
    k3.metric("Closed-book on our games", "0%", "real games ≈94%")
    k4.metric("Gold answers", "computed", "no human · no AI judge")
    st.divider()

    # ── 1 · the gap ──
    st.markdown("### 1 · The gap in the literature")
    st.table([
        {"approach": "Vanilla RAG", "structure": "✗", "time / versions": "✗", "legal-style docs": "✗"},
        {"approach": "GraphRAG / RAPTOR", "structure": "✓", "time / versions": "✗", "legal-style docs": "✗"},
        {"approach": "Temporal QA (TimeQA…)", "structure": "✗", "time / versions": "partial", "legal-style docs": "✗"},
        {"approach": "The gap (ours)", "structure": "✓", "time / versions": "✓ versioning", "legal-style docs": "✓"},
    ])
    st.caption("Temporal + versioned + legal — the empty cell no prior method fills.")
    st.divider()

    # ── 2 · the three corpora ──
    st.markdown("### 2 · The three corpora")
    st.table([
        {"corpus": "Controlled", "what": "32 hand-authored games, one shared skeleton", "role": "clean paired comparisons"},
        {"corpus": "Generated", "what": "two families, varied structure", "role": "scale & diversity"},
        {"corpus": "Real-law anchor", "what": "slice of the Computer Misuse Act 1990", "role": "external validity"},
    ])
    st.divider()

    # ── 3 · question types with real examples ──
    st.markdown("### 3 · Question types — real examples (question → computed gold)")
    st.caption("Every gold answer is recomputed from the rulebook's change-log — never written or AI-judged.")
    for name, what, q, gold in _qa_examples():
        st.markdown(f"**{name}** — *{what}*")
        st.info(f"**Q:** {q}")
        st.success(f"**Gold:** {gold}")
    st.divider()

    # ── 4 · one rule, many versions ──
    st.markdown("### 4 · One rule, many versions (point-in-time)")
    _t, _lbl, _rows, _amds = _versioned_example()
    if _rows:
        st.caption(f"{_t} — §{_lbl} across editions. The **same rule**, different text in force at "
                   f"different times. Amendments to it: {', '.join(_amds) if _amds else '—'}.")
        st.table(_rows)
    st.divider()

    # ── 5 · contamination ──
    st.markdown("### 5 · Contamination-free (closed-book, no rulebook shown)")
    _c = (probe or {}).get("A3_contamination", {}) if probe else {}
    _m = next(iter(_c.values()), {}) if isinstance(_c, dict) else {}
    _real, _ours = _m.get("real_game_closedbook"), _m.get("invented_closedbook")
    cc1, cc2 = st.columns(2)
    cc1.metric("Real famous games", f"{round(100*_real[2])}%" if _real else "≈94%")
    cc2.metric("Our invented games", f"{round(100*_ours[2])}%" if _ours else "0%")
    st.caption("Models can answer real games from memory — but ours at zero. So success can only come "
               "from reading the corpus, not recalling it.")
    st.divider()

    # ── 6 · result: retrieval under depth ──
    st.markdown("### 6 · Result — structure wins under retrieval depth")
    if retrieval:
        P = lambda x: f"{100*x[1]//max(x[0],1)}%"
        st.table([{"amendments in history": c["A"],
                   "naive RAG (version-blind)": P(c["naive"]),
                   "version-aware (structure)": P(c["version_aware"]),
                   "date-blind": P(c["date_blind"])} for c in retrieval["cells"]])
        st.caption("As the version history deepens, version-blind retrieval collapses while structured "
                   "(version-aware) retrieval holds.")
    st.divider()

    # ── 7 · result: aggregate / relational ──
    st.markdown("### 7 · Result — relational & aggregate queries")
    if analytic:
        a = analytic["acc"]; n = analytic["n"]
        st.table([
            {"system": "graph (structured)", "aggregate queries": f"{a['ours']}/{n}"},
            {"system": "SQL / structured store", "aggregate queries": f"{a['sql']}/{n}"},
            {"system": "long-context LLM (whole corpus)", "aggregate queries": f"{a['lc']}/{n}"},
            {"system": "retrieval (RAG)", "aggregate queries": f"{a['retr']}/{n}"},
        ])
        st.caption(f"Answers that live in no single clause (e.g. “which rule was amended most?”). The "
                   f"structured store computes them exactly; a full-context LLM does not. Small set (n={n}).")
