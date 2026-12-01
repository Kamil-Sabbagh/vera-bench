#!/usr/bin/env python3
"""v4 HARD pilot — ONE Claude-authored game that targets the two validated
de-saturation levers (see memory: benchmark-hardening-levers) plus lineage:

  * MULTI-AMENDMENT clauses  — a clause amended 2–3× so the active text is NOT the
    answer to "what did Amendment K change" nor to an intermediate as-of-date query.
    (v3 had ZERO of these → version resolution was trivial → method tied.)
  * CROSS-REFERENCE / MULTI-HOP — a POINTER clause references a SUBSTANCE clause; the
    answer lives in the substance clause, which a flat dense retriever cannot reach
    (probe: flat 0/3). A graph that follows the reference edge can.
  * REPEAL-and-RE-ENACT lineage — §X repealed, a new §Y re-enacts the topic under a
    new label; "current rule on <topic>" must land on §Y, and the lineage X→Y is the
    graph's strength.

Deterministic gold is a pure function of the core.py Op log (same engine as v3).
Stage A (this file's main) runs a FLAT te3-large eval to PROVE the corpus is now hard
(flat/fair drops below 100% on the hard categories) plus an ORACLE upper bound showing
the headroom a graph method can capture. Run: python -m games_bench.v4_pilot
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
from games_bench.core import Corpus, Op, INSERT, REPLACE_TEXT, REPEAL

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

# ════════════════════════════════════════════════════════════════════════════
# AUTHORED CONTENT (Claude). One game, narrow/deep tree, 5 dated editions.
# Extra metadata vs v3:
#   "refs":    [(src_label, dst_label, relation_phrase)]  cross-reference edges
#   "lineage": [(old_label, new_label, topic)]            repeal→re-enact links
# ════════════════════════════════════════════════════════════════════════════
GAME = {
    "id": "veridian", "title": "Official Rules of Veridian (trick-taking with territory)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Components and Setup", None),
        ("1.1", "section", "1", "The Deck and Board", None),
        ("1.1.1", "article", "1.1", "deck composition",
         "The Veridian deck holds fifty-four cards: four suits of thirteen ranks, plus "
         "two wardens that belong to no suit. The wardens are never dealt and are used "
         "only to mark the trump region on the board."),
        ("1.1.2", "article", "1.1", "the territory board",
         "Play is tracked on a board of sixteen regions arranged in a four-by-four grid. "
         "A region is claimed by the player who wins a trick led from that region."),
        ("1.2", "section", "1", "Opening Position", None),
        ("1.2.1", "article", "1.2", "the deal",
         "Each of the four players is dealt thirteen cards, one card at a time, beginning "
         "to the dealer's left. The final card dealt is turned face up to set the opening "
         "trump suit for the first hand."),
        ("1.2.2", "article", "1.2", "starting influence",
         "Each player begins a match with an influence reserve of eight markers. Influence "
         "is spent to contest a claimed region and is recovered only by winning a hand "
         "outright."),
        ("2", "chapter", None, "Play of the Hand", None),
        ("2.1", "section", "2", "Tricks", None),
        ("2.1.1", "article", "2.1", "following suit",
         "A player must follow the suit led if able. A player unable to follow may play any "
         "card, including a trump. The highest trump, or the highest card of the led suit if "
         "no trump is played, wins the trick."),
        ("2.1.2", "article", "2.1", "leading a region",
         "The winner of a trick leads the next, and names the region from which it is led. A "
         "region already claimed in the current hand may not be led from again."),
        ("2.1.3", "article", "2.1", "provisional novice-lead protection",
         "As a provisional measure during a player's first sanctioned match, that player may "
         "retract one led card per hand without penalty before the second card is played. This "
         "transitional protection cushions inexperience and lapses at the end of the debut match. "
         "A retracted lead may not be a trump, and the protection may never be used to undo a "
         "card that has already won a region."),
        ("2.2", "section", "2", "Trumps and Wardens", None),
        ("2.2.1", "article", "2.2", "rotating the trump region",
         "After every fourth trick the trump region rotates one step clockwise around the board, "
         "and the suit of the card last turned in that region becomes the new trump. A warden "
         "placed on a region freezes its trump for the remainder of the hand."),
        ("2.2.2", "article", "2.2", "warden placement",
         "A player who wins a trick with the rank of one may place a warden on any unclaimed "
         "region. A region bearing a warden cannot be contested and scores double at the end of "
         "the hand."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "region value",
         "Each claimed region scores three points at the end of a hand, and a region bearing a "
         "warden scores twice its value. Regions that were never led from score nothing."),
        ("3.1.2", "article", "3.1", "the hand bonus",
         "A player who claims a majority of the sixteen regions in a single hand earns a hand "
         "bonus of five points. The bonus is awarded once per hand and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two players are level on points at the end of a match, the tie is broken in favour "
         "of the player whose claimed regions carry the greater total value, each region valued as "
         "defined in section 3.1.1. A player holding more wardens wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "reneging penalty",
         "Failing to follow suit when able is a renege, penalised by the loss of the offending "
         "player's two highest-scoring claimed regions for that hand. A renege discovered after "
         "the hand is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "improper contest sanction",
         "Contesting a region without spending the required influence is an improper contest, "
         "sanctioned as for a renege under section 3.2.1, applied to the hand in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Signalling card content between players is collusion, sanctioned as for a renege under "
         "section 3.2.1 and, in addition, the forfeiture of the colluding players' influence "
         "reserve for the remainder of the match."),
    ],
    # amendments: v = edition index where the change takes effect; (number, year) label it.
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            # § 3.1.1 region value: FIRST of three amendments (3 -> 4)
            ("REPLACE_TEXT", "3.1.1",
             "Each claimed region scores four points at the end of a hand, and a region bearing "
             "a warden scores twice its value. Regions that were never led from score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            # § 3.1.1 region value: SECOND amendment (4 -> 6, adds contested clause)
            ("REPLACE_TEXT", "3.1.1",
             "Each claimed region scores six points at the end of a hand, and a region bearing a "
             "warden scores twice its value. A region that was contested and held scores one "
             "additional point."),
            # repeal the provisional novice-lead protection
            ("REPEAL", "2.1.3"),
            # § 2.2.1 trump rotation: FIRST amendment (fourth -> third trick)
            ("REPLACE_TEXT", "2.2.1",
             "After every third trick the trump region rotates one step clockwise around the "
             "board, and the suit of the card last turned in that region becomes the new trump. "
             "A warden placed on a region freezes its trump for the remainder of the hand.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            # § 3.1.1 region value: THIRD amendment (6 -> 5, removes the contested bonus)
            ("REPLACE_TEXT", "3.1.1",
             "Each claimed region scores five points at the end of a hand, and a region bearing "
             "a warden scores twice its value. Regions that were never led from score nothing."),
            # RE-ENACT a lead-protection rule under a NEW label (lineage 2.1.3 -> 2.1.4)
            ("INSERT", ("2.1.4", "article", "2.1", "misplay correction",
             "A player may correct a single misplayed lead in a hand before the following card "
             "is played, provided the corrected lead is not a trump and has not already won a "
             "region. Unlike the former novice protection, this correction is available to every "
             "player, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            # § 1.2.2 starting influence: amended (8 -> 10)
            ("REPLACE_TEXT", "1.2.2",
             "Each player begins a match with an influence reserve of ten markers. Influence is "
             "spent to contest a claimed region and is recovered only by winning a hand outright."),
            # § 2.2.1 trump rotation: SECOND amendment (third -> fifth trick)
            ("REPLACE_TEXT", "2.2.1",
             "After every fifth trick the trump region rotates one step clockwise around the "
             "board, and the suit of the card last turned in that region becomes the new trump. "
             "A warden placed on a region freezes its trump for the remainder of the hand.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a renege under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a renege under section 3.2.1"),
        # FLAGSHIP: pointer into a MULTI-AMENDED clause (§3.1.1: 3->4->6->5) → temporal cross-ref
        ("3.1.3", "3.1.1", "each region valued as defined in section 3.1.1"),
    ],
    "lineage": [
        ("2.1.3", "2.1.4", "lead correction / protection"),
    ],
}


# ── assembler: authored content -> core.py op log ────────────────────────────
def build_ops(game: dict) -> list[Op]:
    g = game["id"]
    ops: list[Op] = []
    for label, kind, parent, topic, text in game["tree"]:
        uid = f"{g}-{label}"
        parent_uid = f"{g}-{parent}" if parent else None
        tmpl = text if text is not None else f"{game['title']} — {topic}."
        ops.append(Op(0, INSERT, g, uid=uid, parent=parent_uid, kind=kind, label=label,
                      tmpl=tmpl, topic=topic))
    for am in game["amendments"]:
        v = am["v"]
        for ch in am["changes"]:
            if ch[0] == "REPLACE_TEXT":
                _, label, text = ch
                ops.append(Op(v, REPLACE_TEXT, g, uid=f"{g}-{label}", tmpl=text))
            elif ch[0] == "REPEAL":
                ops.append(Op(v, REPEAL, g, uid=f"{g}-{ch[1]}"))
            elif ch[0] == "INSERT":
                _, (label, kind, parent, topic, text) = ch
                ops.append(Op(v, INSERT, g, uid=f"{g}-{label}", parent=f"{g}-{parent}",
                              kind=kind, label=label, tmpl=text, topic=topic))
    return ops


# ── question authoring (Claude) with LOG-DERIVED gold ────────────────────────
# Each question: query (no leaked §label), category, and the deterministic gold
# derived from the corpus log at build time (so gold is verifiable, not asserted).
def amendment_year_to_v(game, number):
    for am in game["amendments"]:
        if am["number"] == number:
            return am["v"]
    return None


def build_questions(game, corpus: Corpus):
    g = game["id"]
    years = game["years"]

    def text_at(label, v):
        uid = f"{g}-{label}"
        s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    def active_text(label):
        for v in range(corpus.max_v, -1, -1):
            t = text_at(label, v)
            if t is not None:
                return t, v
        return None, None

    Q = []

    # ── CATEGORY 1: as-of intermediate date on a MULTI-amended clause ─────────
    # §3.1.1 region value: 3(v0) 4(v1,2005) 6(v2,2010) 5(v3,2015) 5(v4). Ask the
    # value in force in 2013 → edition v2 (2012) text "six points" (NOT active "five").
    Q.append({
        "category": "as_of_multi",
        "query": "In Veridian, how many points did each claimed region score under the rules in force in 2013?",
        "target_label": "3.1.1",
        "as_of_year": 2013,
        "gold_v": 2,
        "gold_text": text_at("3.1.1", 2),
        "active_text": active_text("3.1.1")[0],
        "note": "answer is the 2012-edition text (six); active text is five → date-blind/active fails",
    })
    # §2.2.1 trump rotation: fourth(v0) third(v2,2010) fifth(v4,2020). Ask 2014 → v2/v3 'third'.
    Q.append({
        "category": "as_of_multi",
        "query": "In Veridian, after how many tricks did the trump region rotate under the rules in force in 2014?",
        "target_label": "2.2.1",
        "as_of_year": 2014,
        "gold_v": 2,
        "gold_text": text_at("2.2.1", 2),
        "active_text": active_text("2.2.1")[0],
        "note": "answer is 'third' (in force 2012-2020); active is 'fifth' → active/date-blind fails",
    })

    # ── CATEGORY 2: what did Amendment K change, on a clause amended again later ─
    # Amendment No.2 of 2010 changed §3.1.1 to 'six (+contested)'. Active is 'five'.
    Q.append({
        "category": "change_multi",
        "query": "In Veridian, what did Amendment No. 2 of 2010 change the scoring of a claimed region to?",
        "target_label": "3.1.1",
        "amendment_number": 2,
        "gold_v": amendment_year_to_v(game, 2),
        "gold_text": text_at("3.1.1", amendment_year_to_v(game, 2)),
        "active_text": active_text("3.1.1")[0],
        "note": "post-Amendment-2 text (six); a baseline using active text answers five → wrong",
    })
    # Amendment No.2 of 2010 changed §2.2.1 to 'third'. Active is 'fifth'.
    Q.append({
        "category": "change_multi",
        "query": "In Veridian, what did Amendment No. 2 of 2010 change the trump-region rotation to?",
        "target_label": "2.2.1",
        "amendment_number": 2,
        "gold_v": amendment_year_to_v(game, 2),
        "gold_text": text_at("2.2.1", amendment_year_to_v(game, 2)),
        "active_text": active_text("2.2.1")[0],
        "note": "post-Amendment-2 text (third); active is fifth → wrong",
    })

    # ── CATEGORY 3: cross-reference / multi-hop (answer in the SUBSTANCE clause) ─
    # §3.2.2 improper contest -> §3.2.1 renege penalty. Gold = §3.2.1 text (active).
    sub1, sv1 = active_text("3.2.1")
    Q.append({
        "category": "cross_ref",
        "query": "In Veridian, what is the penalty for contesting a region without spending the required influence (an improper contest)?",
        "pointer_label": "3.2.2",
        "target_label": "3.2.1",
        "gold_v": sv1,
        "gold_text": sub1,
        "note": "answer lives in §3.2.1 (renege penalty); query matches the pointer §3.2.2 → flat dense returns the pointer, which has no penalty",
    })
    # §3.2.3 collusion -> §3.2.1 renege penalty (plus its own extra). Gold = §3.2.1 text.
    Q.append({
        "category": "cross_ref",
        "query": "In Veridian, the collusion rule says it is sanctioned as for a renege — what is that renege sanction?",
        "pointer_label": "3.2.3",
        "target_label": "3.2.1",
        "gold_v": sv1,
        "gold_text": sub1,
        "note": "the renege sanction is in §3.2.1; the collusion clause §3.2.3 only references it",
    })

    # ── FLAGSHIP CATEGORY: TEMPORAL CROSS-REFERENCE ──────────────────────────
    # §3.1.3 (tie-break) references §3.1.1 (region value, MULTI-amended 3→4→6→5).
    # Answer requires: hop §3.1.3→§3.1.1 AND resolve §3.1.1 at the query date.
    #   date-blind: locates the pointer §3.1.3 (no value) → fails.
    #   version-aware FLAT: same — the answer clause isn't a lexical match.
    #   ref-augmented-at-INGEST: pointer chunk carries §3.1.1's LATEST text ('five') →
    #       wrong version for an as-of-2013 query.
    #   OURS (graph): follow the ref edge + resolve §3.1.1 at 2013 → 'six'. ONLY win.
    Q.append({
        "category": "temporal_cross_ref",
        "query": "In Veridian, under the rules in force in 2013, when a match ends level on points, what point value is used for each claimed region to break the tie?",
        "pointer_label": "3.1.3",
        "target_label": "3.1.1",
        "as_of_year": 2013,
        "gold_v": 2,
        "gold_text": text_at("3.1.1", 2),
        "active_text": active_text("3.1.1")[0],
        "note": "hop 3.1.3->3.1.1 + resolve at 2013 = 'six'; ingest-augmented baseline carries latest 'five' → wrong version",
    })
    Q.append({
        "category": "temporal_cross_ref",
        "query": "In Veridian, under the current rules, when a match ends level on points, what point value is used for each claimed region to break the tie?",
        "pointer_label": "3.1.3",
        "target_label": "3.1.1",
        "as_of_year": None,
        "gold_v": corpus.max_v,
        "gold_text": active_text("3.1.1")[0],
        "active_text": active_text("3.1.1")[0],
        "note": "current: hop 3.1.3->3.1.1 active = 'five'; flat locates the pointer (no value) → cross-ref win even without temporality",
    })

    # ── CATEGORY 4: repeal-and-re-enact lineage (current rule on the topic) ────
    # §2.1.3 (novice protection) repealed v2; §2.1.4 (misplay correction) inserted v3.
    cur, cv = active_text("2.1.4")
    Q.append({
        "category": "reenact_current",
        "query": "In Veridian, what is the current rule allowing a player to correct or take back a misplayed lead?",
        "old_label": "2.1.3",
        "target_label": "2.1.4",
        "gold_v": cv,
        "gold_text": cur,
        "note": "the old novice protection §2.1.3 was repealed; the current rule is the re-enacted §2.1.4",
    })
    # also a date-aware check: in 2008 the novice protection §2.1.3 WAS in force.
    Q.append({
        "category": "reenact_history",
        "query": "In Veridian, was there any rule letting a player retract a led card in the edition in force in 2008, and what was it?",
        "target_label": "2.1.3",
        "as_of_year": 2008,
        "gold_v": 1,
        "gold_text": text_at("2.1.3", 1),
        "note": "§2.1.3 was live in 2007-2010; answer = the novice-protection text",
    })

    return Q


# ── Stage-A evaluation: FLAT te3-large (the fair/date-blind retrieval proxy) ──
def _units_at_history(corpus: Corpus, g: str):
    """Every (label, version, text) over the full history — what a full-history
    flat dense index sees. Returns list of dicts + a label->latest-text map."""
    units = []
    for v in range(corpus.max_v + 1):
        s = corpus.at(v)
        for uid, n in s.nodes.items():
            if n["kind"] != "article":
                continue
            units.append({"label": n["label"], "version": v,
                          "text": f"[§{n['label']}] {s.render(uid)}"})
    return units


def main():
    g = GAME["id"]
    ops = build_ops(GAME)
    corpus = Corpus(ops)
    errs = corpus.check_invariants()
    print(f"v4 pilot '{g}': ops={len(ops)} max_v={corpus.max_v} hash={corpus.content_hash()}")
    print(f"invariants: {'OK' if not errs else errs[:5]}")
    if errs:
        raise SystemExit("INVARIANT VIOLATION")

    Q = build_questions(GAME, corpus)
    # sanity: every gold_text resolved
    bad = [q for q in Q if not q.get("gold_text")]
    if bad:
        raise SystemExit(f"gold_text unresolved for {[b['category'] for b in bad]}")

    # FLAT te3-large over full history (active-version subset for date-blind;
    # full history for the fair version-aware retrieval). We score RETRIEVAL: does
    # the flat top-1 land on the ANSWER clause's gold (label, version)?
    from games_bench.evaluate import make_encoder
    enc, (qp, pp) = make_encoder("te3-large")
    units = _units_at_history(corpus, g)
    U = enc([u["text"] for u in units], qp=pp)
    QV = enc([q["query"] for q in Q], qp=qp)

    active_v = corpus.max_v
    # flat index restricted to the latest text of each label = "active-only" (date-blind)
    latest_idx = {}
    for i, u in enumerate(units):
        latest_idx[u["label"]] = i if (u["label"] not in latest_idx or
                                        u["version"] > units[latest_idx[u["label"]]]["version"]) else latest_idx[u["label"]]

    def top1_full(qi):
        sims = U @ QV[qi]
        j = int(np.argmax(sims))
        return units[j]["label"], units[j]["version"], corpus.at(units[j]["version"]).render(f"{g}-{units[j]['label']}")

    def top1_active(qi):
        idxs = list(latest_idx.values())
        sims = np.array([U[j] @ QV[qi] for j in idxs])
        j = idxs[int(np.argmax(sims))]
        return units[j]["label"], units[j]["version"], corpus.at(units[j]["version"]).render(f"{g}-{units[j]['label']}")

    # honest TEXT-match metric (version-agnostic): did the retrieved clause's TEXT
    # equal the in-force gold text? + a separate label-hit flag (did it even find
    # the right clause — the cross_ref discriminator).
    cats = {}
    print("\n" + "=" * 104)
    print(f"{'category':<17}{'query':<42}{'gold§':>7}{'flatFULL§':>10}{'txt':>4}{'lbl':>4}{'flatACT txt':>12}")
    print("=" * 104)
    for qi, q in enumerate(Q):
        fl, fv, ftext = top1_full(qi)
        al, av, atext = top1_active(qi)
        ok_full = (ftext == q["gold_text"])          # right clause AND right version-text
        ok_label = (fl == q["target_label"])          # found the right clause at all
        ok_act = (atext == q["gold_text"])            # date-blind correctness
        c = cats.setdefault(q["category"], {"n": 0, "full": 0, "label": 0, "act": 0})
        c["n"] += 1; c["full"] += int(ok_full); c["label"] += int(ok_label); c["act"] += int(ok_act)
        print(f"{q['category']:<17}{q['query'][:40]:<42}{q['target_label']:>7}{fl:>10}"
              f"{'Y' if ok_full else 'n':>4}{'Y' if ok_label else 'n':>4}{'Y' if ok_act else 'n':>12}")
    print("=" * 100)
    print(f"{'CATEGORY':<17}{'n':>4}{'flatFULL txt-ok':>17}{'flatFULL lbl-hit':>18}{'flatACT ok':>13}")
    tn = tf = tl = ta = 0
    for c, s in cats.items():
        tn += s["n"]; tf += s["full"]; tl += s["label"]; ta += s["act"]
        fcol = f"{s['full']}/{s['n']}"
        lcol = f"{s['label']}/{s['n']}"
        acol = f"{s['act']}/{s['n']}"
        print(f"{c:<17}{s['n']:>4}{fcol:>17}{lcol:>18}{acol:>13}")
    print("-" * 104)
    o_f = f"{tf}/{tn}={100*tf/tn:.0f}%"
    o_l = f"{tl}/{tn}={100*tl/tn:.0f}%"
    o_a = f"{ta}/{tn}={100*ta/tn:.0f}%"
    print(f"{'OVERALL':<17}{tn:>4}{o_f:>17}{o_l:>18}{o_a:>13}")
    print("\nINTERPRETATION:")
    print(f"  flat-FULL = the FAIR baseline's retrieval (te3-large over full history). If this is < 100%,")
    print(f"  the corpus is NO LONGER SATURATED — the answer clause is not the top lexical match.")
    print(f"  flat-ACTIVE = date-blind. cross_ref/as_of/change_multi should fail it heavily.")
    print(f"  The headroom (100% − flat-FULL) is what a GRAPH method (ref-hop + version resolve) can capture.")

    # persist the pilot corpus + questions for Stage B (graph eval)
    out = {"game": g, "hash": corpus.content_hash(), "years": years_of(),
           "questions": [{k: v for k, v in q.items()} for q in Q]}
    (DATA / "v4_pilot.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {DATA / 'v4_pilot.json'} ({len(Q)} questions)")


def years_of():
    return GAME["years"]


# ════════════════════════════════════════════════════════════════════════════
# STAGE B — method-win eval (in-memory graph; no Neo4j needed for one pilot game)
#   date-blind : flat dense over ACTIVE text, no version, no hop.
#   FAIR       : version-aware (resolve query date → edition) + INGEST-TIME
#                reference augmentation (pointer chunk carries the referenced
#                clause's LATEST text). The strongest honest baseline. NO
#                query-time version-resolved hop.
#   OURS       : graph — dense locate → follow REFERENCES at query time AND
#                resolve the target at the query date; lineage fallback.
# Reader = Qwen (v3_rag.qwen_reader); judge = voted (v3_rag.judge_voted).
# ════════════════════════════════════════════════════════════════════════════
def _parse_v(query: str, years: list, max_v: int) -> int:
    yrs = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", query)]
    if yrs:
        qy = max(yrs)
        inforce = [v for v, y in enumerate(years) if y <= qy]
        return inforce[-1] if inforce else 0
    return max_v        # "current" / no date → active edition


def eval_methods():
    import numpy as np
    from games_bench.evaluate import make_encoder
    import games_bench.v3_rag as RAG

    g = GAME["id"]; years = GAME["years"]
    ops = build_ops(GAME); corpus = Corpus(ops)
    if corpus.check_invariants():
        raise SystemExit("INVARIANT VIOLATION")
    Q = build_questions(GAME, corpus)
    max_v = corpus.max_v
    refs = {}                       # src_label -> [dst_label]
    for s, d, _ph in GAME.get("refs", []):
        refs.setdefault(s, []).append(d)
    lineage_fwd = {o: n for (o, n, _t) in GAME.get("lineage", [])}   # old -> new
    lineage_bwd = {n: o for (o, n, _t) in GAME.get("lineage", [])}   # new -> old
    # amendment number -> the EDITION index where its text takes effect (NOT the
    # amendment calendar year). Both OURS and FAIR use this for change questions;
    # a router parses "Amendment No. K" from the query and maps via the amendment
    # record both systems hold (not gold).
    am_v_map = {am["number"]: am["v"] for am in GAME["amendments"]}

    labels = [lbl for (lbl, kind, *_ ) in GAME["tree"] if kind == "article"]
    # include re-enacted INSERT labels (e.g. 2.1.4)
    for am in GAME["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    labels = sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])

    def text_at(label, v):
        uid = f"{g}-{label}"; s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    def active_v(label):
        for v in range(max_v, -1, -1):
            if text_at(label, v) is not None:
                return v
        return None

    def resolve(label, v):
        """Text of `label` in force at edition v, with lineage fallback (OURS)."""
        t = text_at(label, v)
        if t is not None:
            return label, v, t
        for alt in (lineage_fwd.get(label), lineage_bwd.get(label)):
            if alt:
                t2 = text_at(alt, v)
                if t2 is not None:
                    return alt, v, t2
        return None

    enc, (qp, pp) = make_encoder("te3-large")
    # per-label representative texts for LOCATE
    act_text = {l: (text_at(l, active_v(l)) if active_v(l) is not None else None) for l in labels}
    # augmented (FAIR ingest-time): own active text + referenced clause's active text
    def aug_text(l):
        base = act_text[l] or ""
        extra = " ".join(act_text[d] or "" for d in refs.get(l, []))
        return (base + " " + extra).strip()
    live_labels = [l for l in labels if act_text[l]]
    A = enc([f"[§{l}] {act_text[l]}" for l in live_labels], qp=pp)          # active index
    AUG = enc([f"[§{l}] {aug_text(l)}" for l in live_labels], qp=pp)        # augmented index
    QV = enc([q["query"] for q in Q], qp=qp)

    def rank(idx_mat, qi):
        sims = idx_mat @ QV[qi]
        return [live_labels[j] for j in np.argsort(-sims)]

    def cand(label, v):
        r = resolve(label, v)
        if not r:
            return {"label": label, "year": None,
                    "text": "This rule has been REMOVED / repealed; no such rule is in force."}
        lbl, vv, txt = r
        return {"label": lbl, "year": years[vv], "text": txt}

    CATS, rows = [], []
    rec_cats = {}
    n_judge = 0
    for qi, q in enumerate(Q):
        v = _parse_v(q["query"], years, max_v)
        # change questions resolve to the amendment's EFFECT edition, parsed from
        # "Amendment No. K" in the query (version-aware behaviour both methods get).
        mnum = re.search(r"Amendment No\.\s*(\d+)", q["query"])
        if q["category"] == "change_multi" and mnum and int(mnum.group(1)) in am_v_map:
            v = am_v_map[int(mnum.group(1))]
        gold_nl = q["gold_text"]

        # ---- date-blind: flat active locate, no version, no hop ----
        db_top = rank(A, qi)[:3]
        db_cands = [{"label": l, "year": years[active_v(l)], "text": act_text[l]} for l in db_top]
        db_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], db_cands[:3]))

        # ---- FAIR: version-aware + ingest-ref-augmentation (latest target text) ----
        f_top = rank(AUG, qi)[:3]
        f_cands = []
        for l in f_top:
            c = cand(l, v)                          # located clause resolved at date
            # ingest-augmentation: append the referenced clause's LATEST (active) text
            # (same phrasing OURS uses, but the WRONG version for an as-of-past query)
            aug = " ".join(f"(Referenced §{d}: {act_text[d]})" for d in refs.get(l, []) if act_text[d])
            if aug:
                c = {**c, "text": c["text"] + " " + aug}
            f_cands.append(c)
        f_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], f_cands[:3]))

        # ---- OURS: graph — locate + query-time ref-hop resolved AT THE DATE ----
        # If the best-located clause is a pointer, INLINE the referenced clause
        # resolved at the query edition (the graph's reference resolution), so the
        # answer's value is the version in force THEN. Put the resolved target first.
        o_top = rank(A, qi)[:3]
        o_cands = []
        seen = set()
        top_l = o_top[0]
        top_refs = refs.get(top_l, [])
        if top_refs:
            pc = cand(top_l, v)
            inl = " ".join(f"(Referenced §{d}, as in force at the queried time: {cand(d, v)['text']})"
                           for d in top_refs)
            o_cands.append({"label": top_l, "year": pc["year"], "text": pc["text"] + " " + inl})
            seen.add(pc["text"])
            for d in top_refs:                       # standalone resolved target too
                cd = cand(d, v)
                if cd["text"] not in seen:
                    o_cands.append(cd); seen.add(cd["text"])
        for l in o_top:
            c = cand(l, v)
            if c["text"] not in seen:
                o_cands.append(c); seen.add(c["text"])
        o_ans = RAG.strip_scaffold(RAG.qwen_reader(q["query"], o_cands[:4]))

        oj = RAG.judge_voted(q["query"], gold_nl, o_ans, runs=3)
        fj = RAG.judge_voted(q["query"], gold_nl, f_ans, runs=3)
        dj = RAG.judge_voted(q["query"], gold_nl, db_ans, runs=3)
        n_judge += oj["n"] + fj["n"] + dj["n"]
        cat = q["category"]
        s = rec_cats.setdefault(cat, {"n": 0, "o": 0, "f": 0, "d": 0})
        s["n"] += 1; s["o"] += int(oj["verdict"]); s["f"] += int(fj["verdict"]); s["d"] += int(dj["verdict"])
        rows.append((cat, q["query"][:38], oj["verdict"], fj["verdict"], dj["verdict"],
                     o_ans[:60], f_ans[:60]))
        print(f"  [{qi+1:>2}/{len(Q)}] {cat:<18} OURS={'Y' if oj['verdict'] else 'n'} "
              f"FAIR={'Y' if fj['verdict'] else 'n'} dateblind={'Y' if dj['verdict'] else 'n'}", flush=True)

    print("\n" + "=" * 96)
    print("v4 PILOT — METHOD-WIN EVAL (Qwen reader + voted judge ×3, 2 model families)")
    print("=" * 96)
    print(f"{'category':<20}{'n':>3}{'OURS':>10}{'FAIR(va+aug)':>16}{'date-blind':>14}")
    to = tf = td = tn = 0
    for c, s in rec_cats.items():
        tn += s["n"]; to += s["o"]; tf += s["f"]; td += s["d"]
        ocol = f"{s['o']}/{s['n']}"; fcol = f"{s['f']}/{s['n']}"; dcol = f"{s['d']}/{s['n']}"
        print(f"{c:<20}{s['n']:>3}{ocol:>10}{fcol:>16}{dcol:>14}")
    print("-" * 96)
    ot = f"{to}/{tn}={100*to/tn:.0f}%"; ft = f"{tf}/{tn}={100*tf/tn:.0f}%"; dt = f"{td}/{tn}={100*td/tn:.0f}%"
    print(f"{'OVERALL':<20}{tn:>3}{ot:>10}{ft:>16}{dt:>14}")
    print(f"\njudge calls: {n_judge}  (voted ×3 across deepseek-chat + gpt-4o-mini)")
    print("READ: OURS should beat date-blind broadly; vs FAIR(va+aug) the WIN is the reference-")
    print("traversal categories — esp. temporal_cross_ref (as-of-past target), where ingest-time")
    print("augmentation carries the WRONG version and only a query-time resolved hop is correct.")
    # persist eval rows for inspection
    (DATA / "v4_pilot_eval.json").write_text(json.dumps(
        {"game": g, "n_judge": n_judge,
         "by_category": rec_cats,
         "rows": [{"category": r[0], "query": r[1], "ours": r[2], "fair": r[3],
                   "dateblind": r[4], "ours_ans": r[5], "fair_ans": r[6]} for r in rows]},
        indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    if "--eval" in sys.argv:
        raise SystemExit(eval_methods())
    raise SystemExit(main())
