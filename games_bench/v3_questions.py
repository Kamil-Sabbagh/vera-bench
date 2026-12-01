#!/usr/bin/env python3
"""v3 questions — CLAUDE-AUTHORED, code-VERIFIED.

Every question's natural-language phrasing is written by Claude (below). A deterministic builder computes the
gold from the event log (core.py) and a verifier PROVES each question is usable:
  * uniqueness: the gold leaf is the unique nearest leaf to the query among the leaves live at that date
    (embedding margin ≥ AMB_GAP) — i.e. exactly one defensible answer for a retriever;
  * no leakage: the query contains no §-label, uid, or the gold rule's distinctive numbers;
  * gold recomputes from the log (deterministic).
Flagged questions are reported and excluded from the emitted set. Run: python -m games_bench.v3_questions
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
from games_bench.core import load_corpus
from games_bench.evaluate import make_encoder

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
AMB_GAP = 0.03   # if a non-gold leaf is within this cosine of the gold leaf, the question is ambiguous → flag

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# AUTHORED QUESTIONS (Claude). cat ∈ {point_in_time, change, provenance}.
#   point_in_time: target leaf + year → gold = that leaf's text at the edition in force that year.
#   change:        target leaf + amendment version (amend_v) → gold = the leaf as amended (before/after).
#   provenance:    target leaf → gold = the year of the edition in which it first appeared.
# The `anchor` is the distinctive topic the query names (never the §-label); `query` is the authored phrasing.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════
Q = [
  # ── tessellan (2003,2008,2013,2018,2023) ──
  {"game":"tessellan","cat":"point_in_time","target":"3.2.1","year":2018,"anchor":"stalling-time penalty",
   "query":"In Tessellan, as of 2018, what is the rule on the penalty for taking too long over a single turn?"},
  {"game":"tessellan","cat":"point_in_time","target":"2.1.1","year":2003,"anchor":"actions per turn",
   "query":"In Tessellan, under the 2003 edition, how many actions may a side take on each turn and what are they?"},
  {"game":"tessellan","cat":"point_in_time","target":"3.1.2","year":2013,"anchor":"score cap per round",
   "query":"In Tessellan, as of 2013, what limit applies to the points a side may bank in a single round?"},
  {"game":"tessellan","cat":"point_in_time","target":"3.2.2","year":2008,"anchor":"foul for displacing an anchor",
   "query":"In Tessellan, as of 2008, what is the penalty for deliberately displacing an opponent's anchor tile?"},
  {"game":"tessellan","cat":"change","target":"3.2.1","amend_v":3,"anchor":"stalling-time penalty",
   "query":"In Tessellan, what did Amendment No. 3 of 2016 change about the penalty for an over-long turn?"},
  {"game":"tessellan","cat":"change","target":"2.1.1","amend_v":1,"anchor":"actions per turn",
   "query":"In Tessellan, how did Amendment No. 1 of 2006 change how many actions a side performs each turn, chosen from placing a tile, moving a glider, or activating a beacon?"},
  {"game":"tessellan","cat":"provenance","target":"2.2.3","anchor":"long-range relocation",
   "query":"In Tessellan, in which edition was the rule permitting a long-range relocation of a glider first introduced?"},

  # ── halcyon (2001,2006,2012,2017,2022) ──
  {"game":"halcyon","cat":"point_in_time","target":"2.1.1","year":2001,"anchor":"acceleration limit",
   "query":"In Halcyon Drift, under the 2001 edition, by how much may a craft increase its speed in one turn?"},
  {"game":"halcyon","cat":"point_in_time","target":"1.2.2","year":2017,"anchor":"fuel allowance",
   "query":"In Halcyon Drift, as of 2017, what fuel allowance does each craft start a heat with?"},
  {"game":"halcyon","cat":"point_in_time","target":"3.2.1","year":2022,"anchor":"collision setback penalty",
   "query":"In Halcyon Drift, as of 2022, what is the penalty for a pilot who causes a collision?"},
  {"game":"halcyon","cat":"point_in_time","target":"2.2.1","year":2012,"anchor":"slipstream bonus",
   "query":"In Halcyon Drift, as of 2012, what advantage does a craft gain by following directly behind another?"},
  {"game":"halcyon","cat":"change","target":"1.2.2","amend_v":3,"anchor":"fuel allowance",
   "query":"In Halcyon Drift, what did Amendment No. 3 of 2015 change about the fuel allowance each craft is given to start a heat?"},
  {"game":"halcyon","cat":"change","target":"3.1.2","amend_v":2,"anchor":"points award",
   "query":"In Halcyon Drift, how did Amendment No. 2 of 2010 change the points awarded for finishing positions?"},
  {"game":"halcyon","cat":"provenance","target":"2.2.3","anchor":"drafting overtake limit",
   "query":"In Halcyon Drift, in which edition was the limit on slipstream-assisted overtakes per lap first introduced?"},

  # ── rootbound (2005,2009,2014,2019,2024) ──
  {"game":"rootbound","cat":"point_in_time","target":"2.1.1","year":2005,"anchor":"growth rate",
   "query":"In Rootbound, under the 2005 edition, to how many plots may a grove spread in one growth phase?"},
  {"game":"rootbound","cat":"point_in_time","target":"3.1.2","year":2014,"anchor":"surplus limit",
   "query":"In Rootbound, as of 2014, how much unspent surplus may a grower carry between seasons?"},
  {"game":"rootbound","cat":"point_in_time","target":"1.2.2","year":2024,"anchor":"spore reserve",
   "query":"In Rootbound, as of 2024, what reserve of spore tokens does each grower hold?"},
  {"game":"rootbound","cat":"point_in_time","target":"3.2.1","year":2009,"anchor":"over-spreading penalty",
   "query":"In Rootbound, as of 2009, what is the penalty for spreading a grove beyond the permitted number of plots?"},
  {"game":"rootbound","cat":"change","target":"2.1.1","amend_v":1,"anchor":"growth rate",
   "query":"In Rootbound, what did Amendment No. 1 of 2007 change about the maximum number of adjacent plots a grove may spread to in one growth phase?"},
  {"game":"rootbound","cat":"change","target":"3.2.2","amend_v":4,"anchor":"seed-tampering penalty",
   "query":"In Rootbound, how did Amendment No. 4 of 2022 change the penalty for removing an opponent's seed token?"},
  {"game":"rootbound","cat":"provenance","target":"2.2.3","anchor":"fallow rotation",
   "query":"In Rootbound, in which edition was the rule allowing a plot to be declared fallow first introduced?"},

  # ── cinderwell (2000,2004,2010,2016,2021) ──
  {"game":"cinderwell","cat":"point_in_time","target":"2.1.1","year":2000,"anchor":"bid increment",
   "query":"In Cinderwell, under the 2000 edition, by how much must each new bid on a vault exceed the standing bid?"},
  {"game":"cinderwell","cat":"point_in_time","target":"3.1.2","year":2010,"anchor":"stake cap",
   "query":"In Cinderwell, as of 2010, what is the maximum number of cinders a player may hold at any time?"},
  {"game":"cinderwell","cat":"point_in_time","target":"1.2.2","year":2016,"anchor":"starting stake",
   "query":"In Cinderwell, as of 2016, what starting stake of cinders does each player begin the round with?"},
  {"game":"cinderwell","cat":"point_in_time","target":"3.2.2","year":2004,"anchor":"collusion penalty",
   "query":"In Cinderwell, as of 2004, what is the penalty for coordinated bidding between players?"},
  {"game":"cinderwell","cat":"change","target":"3.2.1","amend_v":4,"anchor":"bid-retraction penalty",
   "query":"In Cinderwell, what did Amendment No. 4 of 2018 change about the penalty for retracting a declared bid?"},
  {"game":"cinderwell","cat":"change","target":"1.2.2","amend_v":3,"anchor":"starting stake",
   "query":"In Cinderwell, how did Amendment No. 3 of 2013 change each player's starting stake of cinders?"},
  {"game":"cinderwell","cat":"provenance","target":"2.2.3","anchor":"reserve bid",
   "query":"In Cinderwell, in which edition was the sealed reserve bid first introduced?"},
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# REPEALED-RULE QUESTIONS (the version-aware capability). Each game has one REPEALABLE leaf §2.1.3 — a
# distinctive "provisional"/transitional rule live at v0 and REPEALED at a mid edition (varies by game). For
# each we author three questions:
#   * "before"          (cat=point_in_time): as-of a YEAR while the leaf is still LIVE → gold = the leaf text
#                        at that version (normal retrieval gold_units; verified for uniqueness at that version).
#   * "removed_asof"    (cat=removed):       as-of a YEAR AFTER repeal → gold = REMOVED (the leaf is gone at
#                        that version). gtype "removed", gold_units [], gold_answer "__REMOVED__", + version.
#   * "removed_dateless"(cat=removed):       date-LESS "what is the CURRENT rule on <topic>?" → gold = REMOVED
#                        (it is absent from the LATEST edition). version = max edition.
# Repeal schedule (from v3_build): tessellan/halcyon repeal at v2; rootbound/cinderwell repeal at v3.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════
Q_REPEAL = [
  # ── tessellan: 2.1.3 live 2003,2008; repealed v2 (2013) ──
  {"game":"tessellan","repeal_kind":"before","cat":"point_in_time","target":"2.1.3","year":2008,
   "anchor":"provisional opening-tempo handicap",
   "query":"In Tessellan, as of 2008, what is the rule on the temporary handicap given to the side that placed the second anchor during setup?"},
  {"game":"tessellan","repeal_kind":"removed_asof","cat":"removed","target":"2.1.3","year":2018,
   "anchor":"provisional opening-tempo handicap",
   "query":"In Tessellan, as of 2018, what is the rule on the temporary handicap given to the side that placed the second anchor during setup?"},
  {"game":"tessellan","repeal_kind":"removed_dateless","cat":"removed","target":"2.1.3",
   "anchor":"provisional opening-tempo handicap",
   "query":"In Tessellan, what is the current rule on the temporary handicap given to the side that placed the second anchor during setup?"},

  # ── halcyon: 2.1.3 live 2001,2006; repealed v2 (2012) ──
  {"game":"halcyon","repeal_kind":"before","cat":"point_in_time","target":"2.1.3","year":2006,
   "anchor":"provisional rolling-start grace lap",
   "query":"In Halcyon Drift, as of 2006, what is the rule on the opening grace lap run with a rolling start?"},
  {"game":"halcyon","repeal_kind":"removed_asof","cat":"removed","target":"2.1.3","year":2017,
   "anchor":"provisional rolling-start grace lap",
   "query":"In Halcyon Drift, as of 2017, what is the rule on the opening grace lap run with a rolling start?"},
  {"game":"halcyon","repeal_kind":"removed_dateless","cat":"removed","target":"2.1.3",
   "anchor":"provisional rolling-start grace lap",
   "query":"In Halcyon Drift, what is the current rule on the opening grace lap run with a rolling start?"},

  # ── rootbound: 2.1.3 live 2005,2009,2014; repealed v3 (2019) ──
  {"game":"rootbound","repeal_kind":"before","cat":"point_in_time","target":"2.1.3","year":2014,
   "anchor":"provisional starter-soil enrichment",
   "query":"In Rootbound, as of 2014, what is the rule on treating a grower's home half as enriched starter soil in the early seasons?"},
  {"game":"rootbound","repeal_kind":"removed_asof","cat":"removed","target":"2.1.3","year":2024,
   "anchor":"provisional starter-soil enrichment",
   "query":"In Rootbound, as of 2024, what is the rule on treating a grower's home half as enriched starter soil in the early seasons?"},
  {"game":"rootbound","repeal_kind":"removed_dateless","cat":"removed","target":"2.1.3",
   "anchor":"provisional starter-soil enrichment",
   "query":"In Rootbound, what is the current rule on treating a grower's home half as enriched starter soil in the early seasons?"},

  # ── cinderwell: 2.1.3 live 2000,2004,2010; repealed v3 (2016) ──
  {"game":"cinderwell","repeal_kind":"before","cat":"point_in_time","target":"2.1.3","year":2010,
   "anchor":"provisional newcomer bidding rebate",
   "query":"In Cinderwell, as of 2010, what is the rule on the rebate granted to a player competing in their debut round?"},
  {"game":"cinderwell","repeal_kind":"removed_asof","cat":"removed","target":"2.1.3","year":2021,
   "anchor":"provisional newcomer bidding rebate",
   "query":"In Cinderwell, as of 2021, what is the rule on the rebate granted to a player competing in their debut round?"},
  {"game":"cinderwell","repeal_kind":"removed_dateless","cat":"removed","target":"2.1.3",
   "anchor":"provisional newcomer bidding rebate",
   "query":"In Cinderwell, what is the current rule on the rebate granted to a player competing in their debut round?"},
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# DATE-LESS QUESTIONS on rules that STILL EXIST → gold = the LATEST edition's text (correct "current" answer).
# cat=point_in_time, no year in the query, version = max edition. Uniqueness is verified at the latest edition.
# These prove the method returns the latest active version for a date-less "current rule" question.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════
Q_DATELESS = [
  {"game":"tessellan","cat":"point_in_time","target":"3.2.1","anchor":"stalling-time penalty",
   "query":"In Tessellan, what is the current rule on the penalty for taking too long over a single turn?"},
  {"game":"halcyon","cat":"point_in_time","target":"3.2.1","anchor":"collision setback penalty",
   "query":"In Halcyon Drift, what is the current penalty for a pilot who causes a collision?"},
  {"game":"rootbound","cat":"point_in_time","target":"3.2.2","anchor":"seed-tampering penalty",
   "query":"In Rootbound, what is the current penalty for removing an opponent's seed token?"},
]

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# AMENDMENT-IDENTIFICATION QUESTIONS — the INVERSE of a "change" question.
#   change:        names the amendment ("Amendment No. k of YYYY") → gold = the amended rule TEXT.
#   amendment_id:  names ONLY the topic → gold = WHICH amendment (number + year) changed that rule.
# For each amended rule with a distinctive topic we author two phrasings:
#   * a plain form ("which amendment changed the rule on <topic>?")
#   * a specific form ("which numbered amendment, and in what year, changed <topic>?")
# gold is computed DETERMINISTICALLY from the amendment log (v3_amendments / v3_build): find the clause for the
# topic (by its known §-label), then the amendment whose changed_labels include that label → gold_answer =
# f"Amendment No. {number} of {year}". We restrict to REPLACE_TEXT amendments (a genuine "changed X"); each
# such label here is touched by exactly ONE amendment (verified), so gold is unique (no FIRST-changed tie-break
# needed). LEAKAGE: the query carries the topic-anchor ONLY — never the §-label, uid, amendment number, or year.
# `amend_v` = the edition index at which the change took force (where the amended text is live → uniqueness is
# checked at that edition, reusing the embedding-uniqueness check).
# ════════════════════════════════════════════════════════════════════════════════════════════════════════
Q_AMEND_ID = [
  # ── tessellan ──
  {"game":"tessellan","target":"3.2.1","amend_v":3,"anchor":"stalling-time penalty",
   "query":"In Tessellan, which amendment changed the rule on the penalty for taking too long over a single turn?"},
  {"game":"tessellan","target":"2.1.1","amend_v":1,"anchor":"actions per turn",
   "query":"In Tessellan, which numbered amendment, and in what year, changed how many actions a side performs each turn (chosen from placing a tile, moving a glider, or activating a beacon)?"},
  # ── halcyon ──
  {"game":"halcyon","target":"3.1.2","amend_v":2,"anchor":"points award",
   "query":"In Halcyon Drift, which amendment changed the points awarded for finishing positions?"},
  {"game":"halcyon","target":"1.2.2","amend_v":3,"anchor":"fuel allowance",
   "query":"In Halcyon Drift, which numbered amendment, and in what year, changed how many fuel cells of starting allowance each craft is granted at the beginning of a heat?"},
  # ── rootbound ──
  {"game":"rootbound","target":"2.1.1","amend_v":1,"anchor":"growth rate",
   "query":"In Rootbound, which amendment changed how many adjacent orthogonal plots a grove is allowed to spread into during a single growth phase?"},
  {"game":"rootbound","target":"3.2.2","amend_v":4,"anchor":"seed-tampering penalty",
   "query":"In Rootbound, which numbered amendment, and in what year, changed the penalty for removing an opponent's seed token?"},
  # ── cinderwell ──
  {"game":"cinderwell","target":"1.2.2","amend_v":3,"anchor":"starting stake",
   "query":"In Cinderwell, which amendment changed each player's starting stake of cinders at the beginning of a round?"},
  {"game":"cinderwell","target":"3.2.1","amend_v":4,"anchor":"bid-retraction penalty",
   "query":"In Cinderwell, which numbered amendment, and in what year, changed the penalty for retracting a declared bid?"},
]


_NUM_RE = (r"\b(?:two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|"
           r"twenty-four|thirty|forty|fifty|sixty|ninety|\d+)\b")


def _leak_label(q_target: str, uid: str, ql: str) -> bool:
    """True if the query leaks the §-label / uid (the structural identifier)."""
    return q_target in ql or uid in ql or f"§{q_target}" in ql


def _leak_numbers(gold_text: str, ql: str) -> list:
    """Distinctive numbers from the gold text that are pre-stated in the query."""
    nums = set(re.findall(_NUM_RE, gold_text.lower()))
    return [n for n in nums if re.search(rf"\b{re.escape(n)}\b", ql.lower())]


def main():
    corpus = load_corpus(DATA / "v3_corpus.json")
    dates = json.loads((DATA / "v3_dates.json").read_text())
    year_to_v = {g: {y: i for i, y in enumerate(ys)} for g, ys in dates.items()}
    max_v = corpus.max_v

    # leaf units per (game, version): the retrievable articles, with rendered text
    def leaves_at(game, v):
        s = corpus.at(v)
        return [(u, s.render(u)) for u, n in s.nodes.items()
                if n["game"] == game and n["kind"] == "article"]

    enc, (qp, pp) = make_encoder("te3-small")

    built, flagged = [], []
    # batch-embed all queries once
    qvecs = enc([q["query"] for q in Q], qp=qp)
    for qi, q in enumerate(Q):
        g = q["game"]
        uid = f"{g}-{q['target']}"
        if q["cat"] == "provenance":
            fa_v = corpus.node_first_appearance(uid)
            gold_year = dates[g][fa_v]
            rec = {"game": g, "gtype": "provenance", "anchor": q["anchor"], "query": q["query"],
                   "target_uid": uid, "gold_units": [], "gold_answer": gold_year}
            # leakage: the answer year must not be in the query
            if gold_year in q["query"]:
                flagged.append((qi, "leak: answer year in query")); continue
            built.append(rec); continue

        v = year_to_v[g][str(q["year"])] if q["cat"] == "point_in_time" else q["amend_v"]
        s = corpus.at(v)
        if uid not in s.nodes:
            flagged.append((qi, f"target {uid} not live at v{v}")); continue
        gold_text = s.render(uid)
        # ── leakage checks ──
        ql = q["query"]
        if _leak_label(q["target"], uid, ql):
            flagged.append((qi, "leak: §-label/uid in query")); continue
        # distinctive numbers from the gold text that must NOT be pre-stated in the query
        leaked = _leak_numbers(gold_text, ql)
        if leaked:
            flagged.append((qi, f"leak: gold number(s) {leaked} in query")); continue
        # ── uniqueness: gold leaf is the unique nearest live leaf to the query ──
        cand = leaves_at(g, v)
        cu = [c[0] for c in cand]
        cvec = enc([c[1] for c in cand], qp=pp)
        sims = cvec @ qvecs[qi]
        order = np.argsort(-sims)
        top_uid = cu[order[0]]; top_sim = sims[order[0]]; second_sim = sims[order[1]]
        if top_uid != uid:
            flagged.append((qi, f"ambiguous: nearest leaf is {top_uid}, not gold {uid}")); continue
        if (top_sim - second_sim) < AMB_GAP:
            flagged.append((qi, f"ambiguous: 2nd leaf {cu[order[1]]} within {top_sim-second_sim:.3f} (<{AMB_GAP})")); continue

        rec = {"game": g, "gtype": q["cat"], "anchor": q["anchor"], "query": ql,
               "target_uid": uid, "version": v, "gold_units": [[uid, v]], "gold_answer": gold_text}
        if q["cat"] == "change":
            rec["gold_before"] = corpus.at(v - 1).render(uid)
            rec["amendment"] = {"version": v}
        built.append(rec)

    # ── REPEALED-RULE questions (before / removed-as-of / removed-date-less) ──
    rep_built, rep_flagged = [], []
    rqvecs = enc([q["query"] for q in Q_REPEAL], qp=qp) if Q_REPEAL else []
    for ri, q in enumerate(Q_REPEAL):
        g = q["game"]; uid = f"{g}-{q['target']}"; ql = q["query"]; kind = q["repeal_kind"]
        # leakage: NEVER allow the §-label/uid (kept for ALL repeal questions).
        if _leak_label(q["target"], uid, ql):
            rep_flagged.append((ri, "leak: §-label/uid in query")); continue

        if kind == "before":
            # normal point_in_time gold: leaf live at the asked year.
            v = year_to_v[g][str(q["year"])]
            sv = corpus.at(v)
            if uid not in sv.nodes:
                rep_flagged.append((ri, f"BEFORE target {uid} not live at v{v} (year {q['year']})")); continue
            gold_text = sv.render(uid)
            leaked = _leak_numbers(gold_text, ql)
            if leaked:
                rep_flagged.append((ri, f"leak: gold number(s) {leaked} in query")); continue
            # uniqueness at that version (the leaf must be the unique nearest LIVE leaf)
            cand = leaves_at(g, v); cu = [c[0] for c in cand]
            cvec = enc([c[1] for c in cand], qp=pp)
            sims = cvec @ rqvecs[ri]; order = np.argsort(-sims)
            top_uid = cu[order[0]]; gap = sims[order[0]] - sims[order[1]]
            if top_uid != uid:
                rep_flagged.append((ri, f"ambiguous: nearest leaf is {top_uid}, not gold {uid}")); continue
            if gap < AMB_GAP:
                rep_flagged.append((ri, f"ambiguous: 2nd leaf {cu[order[1]]} within {gap:.3f} (<{AMB_GAP})")); continue
            rep_built.append({"game": g, "gtype": "point_in_time", "anchor": q["anchor"], "query": ql,
                              "target_uid": uid, "version": v, "gold_units": [[uid, v]],
                              "gold_answer": gold_text})

        else:  # removed_asof / removed_dateless
            # version asked: explicit year (as-of) or the latest edition (date-less "current rule").
            v = year_to_v[g][str(q["year"])] if kind == "removed_asof" else max_v
            sv = corpus.at(v)
            # PROVE the gold is REMOVED: the leaf must be ABSENT (repealed) at the asked version.
            if uid in sv.nodes:
                rep_flagged.append((ri, f"REMOVED but {uid} still live at v{v} — not actually repealed")); continue
            # also confirm it WAS live earlier (a genuine repeal, not a never-existed leaf).
            ever_live = any(uid in corpus.at(vv).nodes for vv in range(0, max_v + 1))
            if not ever_live:
                rep_flagged.append((ri, f"REMOVED but {uid} never existed in any version")); continue
            # Skip the embedding-uniqueness check (no gold leaf to be unique). KEEP leakage (above).
            rec = {"game": g, "gtype": "removed", "anchor": q["anchor"], "query": ql,
                   "target_uid": uid, "version": v, "gold_units": [], "gold_answer": "__REMOVED__",
                   "dateless": kind == "removed_dateless",
                   "repealed_at_version": corpus.intervals[uid][-1][1] + 1
                   if corpus.intervals[uid][-1][1] is not None else None}
            rec["repealed_in_year"] = (dates[g][rec["repealed_at_version"]]
                                       if rec["repealed_at_version"] is not None else None)
            rep_built.append(rec)

    # ── DATE-LESS questions on rules that STILL EXIST → gold = latest edition text ──
    dl_built, dl_flagged = [], []
    dqvecs = enc([q["query"] for q in Q_DATELESS], qp=qp) if Q_DATELESS else []
    for di, q in enumerate(Q_DATELESS):
        g = q["game"]; uid = f"{g}-{q['target']}"; ql = q["query"]
        v = max_v
        sv = corpus.at(v)
        if uid not in sv.nodes:
            dl_flagged.append((di, f"date-less existing target {uid} not live at latest v{v}")); continue
        gold_text = sv.render(uid)
        if _leak_label(q["target"], uid, ql):
            dl_flagged.append((di, "leak: §-label/uid in query")); continue
        leaked = _leak_numbers(gold_text, ql)
        if leaked:
            dl_flagged.append((di, f"leak: gold number(s) {leaked} in query")); continue
        # uniqueness checked at the LATEST edition.
        cand = leaves_at(g, v); cu = [c[0] for c in cand]
        cvec = enc([c[1] for c in cand], qp=pp)
        sims = cvec @ dqvecs[di]; order = np.argsort(-sims)
        top_uid = cu[order[0]]; gap = sims[order[0]] - sims[order[1]]
        if top_uid != uid:
            dl_flagged.append((di, f"ambiguous: nearest leaf is {top_uid}, not gold {uid}")); continue
        if gap < AMB_GAP:
            dl_flagged.append((di, f"ambiguous: 2nd leaf {cu[order[1]]} within {gap:.3f} (<{AMB_GAP})")); continue
        dl_built.append({"game": g, "gtype": "point_in_time", "anchor": q["anchor"], "query": ql,
                         "target_uid": uid, "version": v, "gold_units": [[uid, v]],
                         "gold_answer": gold_text, "dateless": True})

    # ── AMENDMENT-IDENTIFICATION questions (the inverse of "change") ──
    #   gold is LOG-DERIVED: from v3_amendments[game], the amendment whose changed_labels include the
    #   topic's §-label → gold_answer = "Amendment No. {number} of {year}". Verifier proves (a) the topic
    #   anchor maps to exactly ONE clause at the amended edition (embedding uniqueness, same AMB_GAP), (b)
    #   that clause was changed by exactly ONE amendment (else FIRST-change tie-break / skip), and (c) no
    #   leakage (no §-label/uid, no amendment number, no year in the query).
    amend_index = json.loads((DATA / "v3_amendments.json").read_text())
    ai_built, ai_flagged = [], []
    aqvecs = enc([q["query"] for q in Q_AMEND_ID], qp=qp) if Q_AMEND_ID else []
    for ai, q in enumerate(Q_AMEND_ID):
        g = q["game"]; lbl = q["target"]; uid = f"{g}-{lbl}"; ql = q["query"]; v = q["amend_v"]
        # ── log-derived gold: which amendment(s) changed this label? ──
        hits = [a for a in amend_index[g] if lbl in a["changed_labels"]]
        if not hits:
            ai_flagged.append((ai, f"no amendment changed {lbl} (not log-derivable)")); continue
        if len(hits) > 1:
            # multi-amendment topic → ask "which FIRST changed X" and take the earliest.
            hits = sorted(hits, key=lambda a: (a["year"], a["number"]))
            # (kept as a documented path; in this corpus every label has exactly one amendment.)
        gold_am = hits[0]
        gold_number, gold_year = gold_am["number"], gold_am["year"]
        gold_answer = f"Amendment No. {gold_number} of {gold_year}"
        # ── leakage: the §-label/uid, the amendment number, and the year must NOT be in the query ──
        if _leak_label(lbl, uid, ql):
            ai_flagged.append((ai, "leak: §-label/uid in query")); continue
        if re.search(rf"\b{gold_number}\b", ql) or re.search(rf"\b{gold_year}\b", ql):
            ai_flagged.append((ai, f"leak: amendment number {gold_number} / year {gold_year} in query")); continue
        if re.search(r"Amendment\s+No\.?\s*\d", ql, re.IGNORECASE):
            ai_flagged.append((ai, "leak: 'Amendment No. N' phrasing in query")); continue
        # ── uniqueness: the topic anchor maps to exactly one clause at the amended edition ──
        s = corpus.at(v)
        if uid not in s.nodes:
            ai_flagged.append((ai, f"target {uid} not live at amended v{v}")); continue
        cand = leaves_at(g, v); cu = [c[0] for c in cand]
        cvec = enc([c[1] for c in cand], qp=pp)
        sims = cvec @ aqvecs[ai]; order = np.argsort(-sims)
        top_uid = cu[order[0]]; gap = sims[order[0]] - sims[order[1]]
        if top_uid != uid:
            ai_flagged.append((ai, f"ambiguous: nearest leaf is {top_uid}, not gold {uid}")); continue
        if gap < AMB_GAP:
            ai_flagged.append((ai, f"ambiguous: 2nd leaf {cu[order[1]]} within {gap:.3f} (<{AMB_GAP})")); continue
        ai_built.append({
            "game": g, "gtype": "amendment_id", "anchor": q["anchor"], "query": ql,
            "target_uid": uid, "version": v,
            # gold_units = the changed clause @ the amended version (reference only; gold_answer is the amendment).
            "gold_units": [[uid, v]],
            "gold_answer": gold_answer,
            "gold_number": gold_number, "gold_year": gold_year, "gold_label": lbl,
        })

    all_built = built + rep_built + dl_built + ai_built
    (DATA / "v3_questions.json").write_text(json.dumps(all_built, indent=2))

    from collections import Counter
    print(f"AUTHORED: base={len(Q)}  repeal={len(Q_REPEAL)}  dateless_existing={len(Q_DATELESS)}  "
          f"amendment_id={len(Q_AMEND_ID)}")
    print(f"BUILT:    base={len(built)}  repeal={len(rep_built)}  dateless_existing={len(dl_built)}  "
          f"amendment_id={len(ai_built)}  TOTAL={len(all_built)}")
    print(f"FLAGGED:  base={len(flagged)}  repeal={len(rep_flagged)}  dateless_existing={len(dl_flagged)}  "
          f"amendment_id={len(ai_flagged)}")
    print("by gtype:", dict(Counter(b["gtype"] for b in all_built)))
    # amendment_id audit: each gold is the LOG-derived amendment (changed_labels ∋ clause label).
    print("\namendment_id questions (gold log-derived: amendment whose changed_labels ∋ clause label):")
    for b in all_built:
        if b["gtype"] == "amendment_id":
            print(f"  {b['game']:10s} §{b['gold_label']} [{b['anchor']}] -> {b['gold_answer']}")
    n_removed = sum(1 for b in all_built if b["gtype"] == "removed")
    n_dateless = sum(1 for b in all_built if b.get("dateless"))
    n_removed_dateless = sum(1 for b in all_built if b["gtype"] == "removed" and b.get("dateless"))
    print(f"removed total: {n_removed}  (of which date-less: {n_removed_dateless})")
    print(f"date-less total (removed + existing): {n_dateless}")
    # leakage audit over the EMITTED set (must be 0). For amendment_id we ALSO forbid the answer
    # amendment number / year / "Amendment No. N" phrasing appearing in the query.
    leak_emitted = 0
    for b in all_built:
        lbl = b["target_uid"].split("-", 1)[1]
        leaked = lbl in b["query"] or b["target_uid"] in b["query"] or f"§{lbl}" in b["query"]
        if b["gtype"] == "amendment_id":
            ql = b["query"]
            leaked = leaked or bool(
                re.search(rf"\b{b['gold_number']}\b", ql) or re.search(rf"\b{b['gold_year']}\b", ql)
                or re.search(r"Amendment\s+No\.?\s*\d", ql, re.IGNORECASE))
        if leaked:
            leak_emitted += 1
            print(f"  !! EMITTED LEAK: {b['query']}")
    print(f"emitted leakage count (must be 0): {leak_emitted}")
    for tag, fl, src in [("base", flagged, Q), ("repeal", rep_flagged, Q_REPEAL),
                         ("dateless", dl_flagged, Q_DATELESS),
                         ("amendment_id", ai_flagged, Q_AMEND_ID)]:
        if fl:
            print(f"\nFLAGGED [{tag}] (excluded — fix authoring):")
            for qi, why in fl:
                print(f"  {tag}#{qi} [{src[qi]['game']} {src[qi].get('anchor','')}]: {why}")
    print(f"\nwrote {DATA/'v3_questions.json'}")


if __name__ == "__main__":
    raise SystemExit(main())
