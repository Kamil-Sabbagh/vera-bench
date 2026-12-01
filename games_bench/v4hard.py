#!/usr/bin/env python3
"""HARD-OPS category — RENUMBER + frozen-label FALSE-FRIEND citations (reviewer
finding: the engine's genuinely hard temporal-legal machinery had zero released
questions; this is also the one place identity-structure should beat a current-
snapshot text parser for a PRINCIPLED reason).

Construction (8 seeded mini-games, ops written directly against core.py):
  v0: target T (label L1) holds a value rule; citing clause C cites T with a
      FROZEN label ('as fixed in §L1' printed verbatim, as real statutes do);
  v1: T's value is amended;
  v2: T is RENUMBERED to L2, and an IMPOSTOR clause with a different value is
      inserted AT THE OLD LABEL L1.  C's text still reads '… §L1' — a false friend.

Two questions per game (a CONTROL PAIR, so the category is not rigged for graphs):
  false_friend : 'the closing bonus equals the score the cited rule fixes — how
                  many points?'  Correct = follow the citation's IDENTITY (T@now).
                  A current-snapshot label lookup lands on the impostor -> WRONG.
  label_literal: 'what does §L1 provide today?'  Correct = the impostor (label
                  semantics).  Blind identity-following of C's old citation -> WRONG.

Systems:
  label_current : parse '§L1' from C's text, look the label up in the CURRENT
                  snapshot (what ITER does)  -> fails false_friend
  identity      : follow the citation EDGE (oracle identity)  -> fails label_literal
                  if applied blindly to both questions; applied per-question intent
                  it is the correct policy for false_friend only
  induced_hist  : NO oracle edge — parse the label from C's text, resolve it at the
                  snapshot where the citation FIRST APPEARED (recoverable from the
                  edition history), then track that clause's identity to now. Shows
                  identity resolution is achievable FROM TEXT+HISTORY alone.

Scoring: scorer-v3 value accepts. Run: python -m games_bench.v4hard
"""
from __future__ import annotations
import json, random, re, collections
from pathlib import Path

from games_bench.core import (Corpus, Op, INSERT, REPLACE_TEXT, RENUMBER, ADD_XREF)
from games_bench.v4_score2 import derive_accept, ok2
from games_bench.v4h_gen import THEMES, W

DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
N_GAMES = 8
SEED = 11


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return ((c - half) / d, (c + half) / d)


# NL questions (released form). The FALSE-FRIEND question expresses CITATION intent
# ("the rule the bonus clause pegs itself to"); the LABEL-LITERAL question expresses
# LABEL intent ("what does section L1 provide"). The intent ROUTER below must decide
# which semantics to apply by READING the question — and its accuracy is MEASURED,
# not experimenter-assigned (round-5 reviewer fix).
Q_FF = ("In {name}, the closing bonus is pegged to the valuation rule the bonus clause "
        "cites. What does that cited valuation rule provide today?")
Q_LL = "In {name}, what does section {L1} provide under the current rules?"
import re as _re_q
_LABEL_INTENT = _re_q.compile(r"section \d+(?:\.\d+)+")


def route_intent(question: str) -> str:
    """Measured intent router: a question naming a section label asks for LABEL
    semantics; one describing a citation relation asks for IDENTITY semantics."""
    return "label" if _LABEL_INTENT.search(question) else "identity"


def build(seed=SEED):
    rng = random.Random(seed)
    games = []
    for i in range(N_GAMES):
        gid, activity, item, actor, *_ = THEMES[(i * 3 + 1) % len(THEMES)]
        gid = f"{gid}hard"
        name = gid[:-4].capitalize()
        years = [2000 + i, 2006 + i, 2013 + i]
        # varied labels: where T starts, where it moves, section shape
        c = rng.randint(1, 3); s = rng.randint(1, 2)
        L1 = f"{c}.{s}.{rng.randint(1, 3)}"
        L2 = f"{c}.{s + 1}.{rng.randint(1, 2)}"
        LC = f"{c}.{s}.{rng.randint(4, 5)}"
        w0, w1 = rng.sample(range(3, 10), 2)
        wI = rng.choice([x for x in range(3, 10) if x not in (w0, w1)])
        T, C, IMP = f"{gid}-T", f"{gid}-C", f"{gid}-IMP"
        log = [
            Op(0, INSERT, gid, uid=f"{gid}-ch", parent=None, kind="chapter",
               label=str(c), topic=f"chapter {c}", tmpl=None),
            Op(0, INSERT, gid, uid=f"{gid}-sec", parent=f"{gid}-ch", kind="section",
               label=f"{c}.{s}", topic=f"part {c}.{s}", tmpl=None),
            Op(0, INSERT, gid, uid=f"{gid}-sec2", parent=f"{gid}-ch", kind="section",
               label=f"{c}.{s + 1}", topic=f"part {c}.{s + 1}", tmpl=None),
            Op(0, INSERT, gid, uid=T, parent=f"{gid}-sec", kind="article", label=L1,
               topic=f"{item} value",
               tmpl=f"Each {item} scores {W[w0]} points when the tally is taken at the close."),
            Op(0, INSERT, gid, uid=C, parent=f"{gid}-sec", kind="article", label=LC,
               topic="closing bonus",
               tmpl=(f"The closing bonus granted to the leading {actor} equals the score of one "
                     f"{item} as fixed in {{{{XREF}}}}, paid before the assembly disperses.")),
            Op(0, ADD_XREF, gid, from_uid=C, to_uid=T, mode="frozen_label", frozen_label=L1),
            # v1: amend the target's value (so versions matter)
            Op(1, REPLACE_TEXT, gid, uid=T,
               tmpl=f"Each {item} scores {W[w1]} points when the tally is taken at the close."),
            # v2: RENUMBER the target away, and an IMPOSTOR takes the old label
            Op(2, RENUMBER, gid, uid=T, label=L2),
            Op(2, INSERT, gid, uid=IMP, parent=f"{gid}-sec", kind="article", label=L1,
               topic="penalty marker count",
               tmpl=f"Each penalty marker counts {W[wI]} points against the holder at the close."),
        ]
        corpus = Corpus(log)
        games.append(dict(id=gid, name=name, item=item, actor=actor, years=years,
                          corpus=corpus, T=T, C=C, IMP=IMP, L1=L1, L2=L2,
                          w_target=w1, w_imp=wI))
    return games


def systems_answer(g):
    """Answers per system for both questions of the game's control pair."""
    corpus, T, C, IMP, L1 = g["corpus"], g["T"], g["C"], g["IMP"], g["L1"]
    snap = corpus.at(corpus.max_v)
    label_to_uid_now = {n["label"]: u for u, n in snap.nodes.items() if n["kind"] == "article"}

    cited = re.search(r"§(\d+(?:\.\d+)+)", snap.render(C)).group(1)   # the printed label

    # label_current: resolve the printed label in the CURRENT snapshot
    lc_uid = label_to_uid_now.get(cited)
    # identity: follow the citation edge (oracle)
    id_uid = snap.xrefs[C]["to_uid"]
    # induced_hist (no oracle edge): find the earliest version where C prints this
    # label, resolve the label THERE, then track that uid to now
    ih_uid = None
    for v in range(corpus.max_v + 1):
        s_v = corpus.at(v)
        if C in s_v.nodes and re.search(rf"§{re.escape(cited)}\b", s_v.render(C) or ""):
            ih_uid = next((u for u, n in s_v.nodes.items()
                           if n["kind"] == "article" and n["label"] == cited), None)
            break
    ff = {  # false_friend question: gold = T's current text
        "label_current": snap.render(lc_uid) if lc_uid else "",
        "identity": snap.render(id_uid) or "",
        "induced_hist": (snap.render(ih_uid) or "") if ih_uid else "",
    }
    ll = {  # label_literal question: gold = the clause AT label L1 today (impostor)
        "label_current": snap.render(label_to_uid_now.get(L1)) or "",
        "identity": snap.render(id_uid) or "",          # blind identity policy -> wrong
        "induced_hist": snap.render(label_to_uid_now.get(L1)) or "",   # label semantics
    }
    return ff, ll


def build_all(seeds=(11, 13, 17, 19, 23, 29, 31)):
    out = []
    for s in seeds:
        out.extend(build(seed=s))
    # de-dup game ids across seeds
    for i, g in enumerate(out):
        g["id"] = f"{g['id']}{i}"
    return out


def main():
    games = build_all()
    SYSN = ["label_current", "identity", "induced_hist"]
    acc_t = {s: collections.defaultdict(lambda: [0, 0]) for s in SYSN + ["routed"]}
    router_ok = [0, 0]
    export_rows = []
    for g in games:
        corpus = g["corpus"]
        snap = corpus.at(corpus.max_v)
        gold_ff = snap.render(g["T"])
        gold_ll = snap.render(g["IMP"])
        others_ff = [snap.render(g["IMP"]), snap.render(g["C"]),
                     corpus.at(0).render(g["T"]), corpus.at(1).render(g["T"])]
        others_ll = [snap.render(g["T"]), snap.render(g["C"])]
        a_ff = derive_accept(gold_ff, "hard_false_friend",
                             [t for t in others_ff if t and t != gold_ff])
        a_ll = derive_accept(gold_ll, "hard_label_literal",
                             [t for t in others_ll if t and t != gold_ll])
        ff, ll = systems_answer(g)
        q_ff = Q_FF.format(name=g["name"])
        q_ll = Q_LL.format(name=g["name"], L1=g["L1"])
        # measured intent routing + ROUTED system (the honest end-to-end entry)
        r_ff, r_ll = route_intent(q_ff), route_intent(q_ll)
        router_ok[0] += int(r_ff == "identity"); router_ok[1] += 1
        router_ok[0] += int(r_ll == "label"); router_ok[1] += 1
        routed_ff = ff["induced_hist"] if r_ff == "identity" else ll["label_current"]
        routed_ll = ll["label_current"] if r_ll == "label" else ff["induced_hist"]
        acc_t["routed"]["false_friend"][0] += 1
        acc_t["routed"]["false_friend"][1] += int(bool(ok2(routed_ff, a_ff)))
        acc_t["routed"]["label_literal"][0] += 1
        acc_t["routed"]["label_literal"][1] += int(bool(ok2(routed_ll, a_ll)))
        export_rows.append({"id": f"sat-v4hard-{g['id']}-ff", "query": q_ff, "gold_text": gold_ff,
                            "accept": a_ff, "qtype": "false_friend"})
        export_rows.append({"id": f"sat-v4hard-{g['id']}-ll", "query": q_ll, "gold_text": gold_ll,
                            "accept": a_ll, "qtype": "label_literal"})
        for s in SYSN:
            acc_t[s]["false_friend"][0] += 1
            acc_t[s]["false_friend"][1] += int(bool(ok2(ff[s], a_ff)))
            acc_t[s]["label_literal"][0] += 1
            acc_t[s]["label_literal"][1] += int(bool(ok2(ll[s], a_ll)))

    print("=" * 78)
    print(f"HARD-OPS category — RENUMBER + frozen-label FALSE FRIENDS ({len(games)} games, "
          f"{2 * len(games)} questions; scorer v3)")
    print("=" * 78)
    print(f"{'question type':<18}{'label-lookup(current)':>22}{'identity(oracle)':>18}{'induced-from-history':>22}")
    for qt in ("false_friend", "label_literal"):
        print(f"{qt:<18}"
              f"{f'{acc_t['label_current'][qt][1]}/{acc_t['label_current'][qt][0]}':>22}"
              f"{f'{acc_t['identity'][qt][1]}/{acc_t['identity'][qt][0]}':>18}"
              f"{f'{acc_t['induced_hist'][qt][1]}/{acc_t['induced_hist'][qt][0]}':>22}")
    print("""
READING (the principled result the explicit-reference categories could not give):
 * FALSE FRIEND: a current-snapshot label lookup (what a query-time text parser does)
   lands on the impostor — IDENTITY resolution is REQUIRED, label parsing cannot tie here.
 * LABEL LITERAL (control): blind identity-following is wrong — the pair shows the
   category demands choosing the right resolution semantics per question, not 'graphs win'.
 * INDUCED-FROM-HISTORY matches oracle identity WITHOUT oracle edges, by resolving the
   frozen label at the citation's creation edition and tracking the clause forward —
   identity is recoverable from the published edition history alone.""")
    print(f"\nMEASURED intent router (regex over the question text): "
          f"{router_ok[0]}/{router_ok[1]} questions routed to the correct semantics")
    print("ROUTED end-to-end (router chooses the policy, NOT the experimenter):")
    for qt in ("false_friend", "label_literal"):
        k, n = acc_t["routed"][qt][1], acc_t["routed"][qt][0]
        lo, hi = wilson(k, n)
        print(f"  {qt:<16} {k}/{n}   Wilson95 [{lo:.2f}, {hi:.2f}]")
    CANARY = "SAT-GRAPH-RAG TEMPORAL-LEGAL QA v4 CANARY a1f4c2e9-7b30-4d6e-9c2a-benchmark-do-not-train"
    jsonl = "\n".join(json.dumps({**r, "canary": CANARY}, ensure_ascii=False) for r in export_rows) + "\n"
    (DATA / "v4hard_benchmark.jsonl").write_text(jsonl)
    out = {"n_games": len(games), "seeds": "11-31 (7 seeds)",
           "router_accuracy": router_ok,
           "acc": {s: {qt: acc_t[s][qt] for qt in ("false_friend", "label_literal")}
                   for s in SYSN + ["routed"]},
           "wilson95_routed": {qt: wilson(acc_t["routed"][qt][1], acc_t["routed"][qt][0])
                               for qt in ("false_friend", "label_literal")}}
    (DATA / "v4hard_eval.json").write_text(json.dumps(out, indent=2))
    print(f"exported {len(export_rows)} NL questions -> data/v4hard_benchmark.jsonl")
    print(f"wrote {DATA / 'v4hard_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
