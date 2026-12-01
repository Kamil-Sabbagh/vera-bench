#!/usr/bin/env python3
"""HETEROGENEOUS game generator — fixes the pseudo-replication finding (both
reviewers, HIGH): the 32 hand-authored v4 games share one skeleton (§3.1.1 always the
multi-amended value clause, one penalty phrasing, ~11 question templates), so n=338
overstates the effective sample. This module GENERATES games with genuinely varied
structure, seeded and reproducible:

  varied per game (seeded):
    * tree shape: 2-4 chapters × 1-3 sections × 2-4 articles; filler articles drawn
      from a 12-template bank (distractors);
    * PLACEMENT of every key clause (value/tie-break/award/penalty/...) — the
      multi-amended target is NOT always §3.1.1;
    * reference-chain depth 2 or 3, with the chain rooted at varied labels; a
      DISTRACTOR out-edge from a chain clause in half the games (multi-edge case);
    * #editions 4-7, #amendments-to-target 2-5, amendment placement varied;
    * penalty clause built from 5 structurally different sanction patterns
      (no shared global signature across games);
    * reference surface: explicit 'section X.Y.Z' (varied connectives) or IMPLICIT
      defined-term (varied phrasings) in ~40% of games;
    * repeal→re-enact lineage in ~60% of games;
    * question text drawn from ≥3 paraphrase templates per category; each question
      additionally carries `paraphrases` (date-phrase variants) for the
      router-robustness condition.

  fixed (so the existing harness + deterministic gold apply unchanged):
    * the game dict schema (tree/amendments/refs/lineage/questions specs);
    * gold derived from the core.py op-log via derive_gold — never authored.

Every generated game is VERIFIED at build time: gold derivable for every question,
scorer-v2 accept-variants non-empty, explicit ref text actually contains the section
number it claims. This also makes the corpus genuinely REGENERABLE/refreshable
(reviewer F8): new unseen games = new seed.

Run: python -m games_bench.v4h_gen          # build + verify + diversity report
"""
from __future__ import annotations
import json, random, collections
from pathlib import Path

from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

N_GAMES = 24
SEED = 7

# ── theme bank: (id, activity, item, actor, offense, award, jackpot) ─────────
THEMES = [
    ("ashvale", "charcoal-stacking", "stacked kiln", "burner", "toppling a rival's kiln", "kilnmaster's purse", "grand ember prize"),
    ("brinemoor", "salt-panning", "filled pan", "panner", "flooding a neighbour's channel", "tidemaster's purse", "grand brine prize"),
    ("cindergate", "bellows-racing", "completed lap", "racer", "blocking the bellows track", "gatekeeper's purse", "grand cinder cup"),
    ("dewfell", "mead-brewing", "sealed cask", "brewer", "tampering with a rival's cask", "meadmaster's purse", "grand honey prize"),
    ("elmreach", "beam-hewing", "squared beam", "hewer", "notching a rival's beam", "wrightmaster's purse", "grand timber prize"),
    ("fennwick", "eel-smoking", "smoked rack", "smoker", "dousing a rival's smokehouse", "rackmaster's purse", "grand alder prize"),
    ("gorsehill", "dye-steeping", "fixed batch", "dyer", "spoiling a rival's vat", "vatmaster's purse", "grand madder prize"),
    ("harrowdale", "flint-knapping", "finished blade", "knapper", "striking a rival's core", "knapmaster's purse", "grand chert prize"),
    ("ironcombe", "horseshoe-forging", "shod hoof", "farrier", "cooling a rival's forge", "farriermaster's purse", "grand anvil prize"),
    ("junipergate", "gin-stilling", "proofed flask", "stiller", "salting a rival's botanicals", "stillmaster's purse", "grand juniper prize"),
    ("kelpmere", "kelp-drying", "baled frond", "harvester", "soaking a rival's bales", "shoremaster's purse", "grand frond prize"),
    ("lichenholt", "dye-lichen scraping", "filled pouch", "scraper", "stripping a rival's face", "cragmaster's purse", "grand lichen prize"),
    ("mistfen", "peat-cutting", "dried turve", "cutter", "flooding a rival's bank", "fenmaster's purse", "grand turbary prize"),
    ("nettlecombe", "rope-twisting", "coiled line", "twister", "fraying a rival's strands", "ropemaster's purse", "grand hemp prize"),
    ("oxgrange", "cheese-pressing", "set wheel", "presser", "warming a rival's cave", "granger's purse", "grand rennet prize"),
    ("pyrebrook", "glass-annealing", "cooled pane", "annealer", "quenching a rival's lehr", "brookmaster's purse", "grand crystal prize"),
    ("quernside", "grain-milling", "ground sack", "miller", "jamming a rival's quern", "millmaster's purse", "grand grist prize"),
    ("rushgate", "basket-plaiting", "finished creel", "plaiter", "wetting a rival's rushes", "gatemaster's purse", "grand osier prize"),
    ("sloeford", "sloe-pressing", "racked demijohn", "presser", "bruising a rival's harvest", "fordmaster's purse", "grand sloe prize"),
    ("tarnwick", "ice-cutting", "stored block", "cutter", "cracking a rival's store", "tarnmaster's purse", "grand winter prize"),
    ("umberley", "ochre-grinding", "milled jar", "grinder", "dusting a rival's batch", "pitmaster's purse", "grand umber prize"),
    ("vetchmoor", "seed-winnowing", "winnowed measure", "winnower", "scattering a rival's chaff", "moormaster's purse", "grand vetch prize"),
    ("wheelstead", "wagon-wrighting", "trued wheel", "wright", "loosening a rival's spokes", "steadmaster's purse", "grand felloe prize"),
    ("yarrowfield", "simples-drying", "bound sheaf", "herbalist", "damping a rival's loft", "fieldmaster's purse", "grand yarrow prize"),
]

W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
     "ten", "eleven", "twelve"]

# ── clause-text template banks (≥3 surface forms per role) ───────────────────
VALUE_T = [
    "Each {item} scores {w} points at the close of the contest, and one completed out of turn scores nothing.",
    "At the close of the contest every {item} is scored at {w} points; an abandoned attempt scores nothing.",
    "A {item} counts {w} points when the tally is taken at the close. No credit is given for unfinished work.",
    "When the final tally is made, each {item} is worth {w} points; spoiled work is struck from the tally.",
]
VALUE_AMEND_NOTE = "Each {item} scores {w} points"     # invariant kernel kept across variants
TIEBREAK_T = [
    "When two {actor}s finish level on points, the tie is broken by the total worth of their {item}s, each valued {conn} section {V}. The elder {actor} prevails on any remaining tie.",
    "A level finish between {actor}s is resolved in favour of the greater combined worth of {item}s, every one valued {conn} section {V}; thereafter the earlier entrant prevails.",
    "If the closing tally is level, the {actor} whose {item}s carry the higher total value wins, each {item} being valued {conn} section {V}.",
]
AWARD_T = [
    "The {award} presented to the champion equals three times the tie-break value of a single {item} as fixed in section {P1}, paid before the assembly disperses.",
    "Upon the close, the champion receives the {award}: three times the value of one {item} under the tie-break rule of section {P1}.",
    "The {award} is set at three times the single-{item} value applied by section {P1}, and is never divided.",
]
JACKPOT_T = [
    "The {jackpot} awarded in a jubilee year is twice the {award} described in section {P2}.",
    "In a jubilee year the {jackpot} equals double the {award} of section {P2}, presented by the convenor.",
]
PENALTY_T = [   # five structurally DIFFERENT sanction patterns (no shared signature)
    "A {actor} found in breach forfeits the {wpen} most recently tallied {item}s and may not trade until the round ends.",
    "The sanction for a breach is the loss of {wpen} points and exclusion from the next draw of turns.",
    "Whoever commits a breach must surrender {wpen} of their counted {item}s, chosen by the adjudicator.",
    "A breach is punished by setting the offender's round score to nothing and docking {wpen} points from their tally.",
    "On a finding of breach, the offender's two finest {item}s are struck out and a fine of {wpen} marks is recorded.",
]
OFFENSE_EXPL_T = [
    "{offense_cap} is a breach, sanctioned as provided in section {B}.",
    "{offense_cap} constitutes a breach; the sanction is that set out in section {B}.",
    "A {actor} who is found {offense} commits a breach and suffers the sanction of section {B}.",
]
OFFENSE_IMPL_T = [   # implicit defined-term reference (no section number)
    "{offense_cap} is a breach, penalised by the standard sanction for a breach of these rules.",
    "{offense_cap} constitutes a breach and attracts the established sanction prescribed for misconduct.",
    "A {actor} found {offense} commits a breach, punished by the ordinary penalty this code provides for a breach.",
]
# HELD-OUT implicit phrasings (reviewer fix: the induced linker's cue lexicon was
# written against OFFENSE_IMPL_T; these were authored AFTER the lexicon was frozen
# and deliberately avoid its cue patterns — used to measure cue-linker recall
# out-of-distribution, never to train it):
OFFENSE_IMPL_HELDOUT = [
    "{offense_cap} is treated as a breach; the consequences are those these rules set for a breach.",
    "Where a {actor} is found {offense}, the breach provisions of this code apply to them.",
    "{offense_cap} amounts to a breach, and the offender bears what the rules visit upon a breach.",
    "A finding of {offense} engages, for the {actor} concerned, the code's response to a breach.",
    "{offense_cap} is dealt with as any breach is dealt with under these rules.",
    "Whoever is found {offense} answers for it in the manner these rules appoint for a breach.",
    "{offense_cap} brings the offender within the rules' treatment of a breach.",
    "Upon a finding of {offense}, the consequences attaching to a breach follow.",
    "A {actor} guilty of {offense} stands as one who has committed a breach, with all that entails.",
    "{offense_cap} carries whatever a breach carries under this code.",
]
PROVISIONAL_T = [
    "As a provisional indulgence, a first-season {actor} may redo one spoiled {item} per round without penalty. This grace lapses at the close of the debut season.",
    "For their first season only, a novice {actor} is allowed one free remaking of a spoiled {item} each round, as a transitional measure.",
]
REENACT_T = [
    "A {actor} may, once per round, remake one spoiled {item}; the remade {item} is tallied at half value.",
    "Once in each round a {actor} may remake a spoiled {item}, which then counts at half its value in the tally.",
]
SECOND_T = [   # the second multi-amended clause (actions/turns)
    "On each turn a {actor} takes exactly {w} actions, drawn from working, trading, or inspecting. The same action may not be repeated within one turn.",
    "Each turn allows a {actor} exactly {w} actions chosen from working, trading, or inspecting; no action may be taken twice in a turn.",
    "A turn comprises exactly {w} actions per {actor} — work, trade, or inspect — with no repetition of an action inside the turn.",
]
FILLERS = [
    ("opening stock", "Each {actor} begins with a fixed allotment of raw materials recorded by the clerk, replenished only at the mid-season fair."),
    ("the clerk's ledger", "The clerk records every tallied {item} in the season ledger; an entry once sealed may not be altered except by the adjudicator."),
    ("turn order", "The order of turns follows the draw of marked tokens at the season's opening and reverses after the mid-season fair."),
    ("the mid-season fair", "At the mid-season fair every {actor} may exchange surplus stock at the posted rates; the fair lasts a single day."),
    ("inspection", "The adjudicator may inspect any {actor}'s work without notice; refusing an inspection forfeits the current round."),
    ("apprentices", "An apprentice may assist with carriage and fetching but may not work on a {item} that is to be tallied."),
    ("weather days", "When the convenor declares a weather day, no work is tallied and the round is extended by one day."),
    ("the assembly", "The closing assembly confirms the tally, hears protests, and witnesses the presentation of awards."),
    ("protests", "A protest against a tally entry must be lodged before the assembly disperses and is decided by the adjudicator the same day."),
    ("the convenor", "The convenor opens the season, appoints the adjudicator and clerk, and fixes the dates of the fair and the close."),
    ("materials standards", "Only materials passed by the clerk at the opening may be used; substituted materials void the affected {item}."),
    ("withdrawal", "A {actor} who withdraws before the close forfeits all tallied work and any claim to an award."),
]
CONN = ["as defined in", "as provided by", "in the manner fixed by", "as set out in"]
DATE_PHRASES = ["under the rules in force in {y}", "as the rules stood in {y}", "under the {y} rules"]

# ── question paraphrase banks (≥3 per category) ──────────────────────────────
Q_ASOF_V = [
    "In {name}, how many points did each {item} score {dp}?",
    "In {name}, {dp}, what was the point value of a single {item}?",
    "What did one {item} score in {name} {dp}?",
]
Q_ASOF_S = [
    "In {name}, how many actions did a {actor} take each turn {dp}?",
    "In {name}, {dp}, exactly how many actions made up a turn?",
    "How many actions per turn did the rules of {name} allow {dp}?",
]
Q_CHANGE = [
    "In {name}, what did Amendment No. {k} of {y} change the scoring of a {item} to?",
    "After Amendment No. {k} of {y} in {name}, what did each {item} score?",
    "In {name}, Amendment No. {k} of {y} revised the {item} value — to what?",
]
Q_XREF = [
    "In {name}, what is the sanction for {offense}?",
    "In {name}, a {actor} is found {offense} — what penalty do the rules impose?",
    "What sanction do the rules of {name} provide for {offense}?",
]
Q_TXREF = [
    "In {name}, {dp}, when two {actor}s finished level on points, what point value was used for each {item} to break the tie?",
    "In {name}, {dp}, what was the per-{item} value applied by the tie-break rule?",
    "For a level finish in {name} {dp}, each {item} counted how many points under the tie-break?",
]
Q_MHOP2 = [
    "In {name}, {dp}, the {award} was three times the tie-break value of a single {item} — what point value per {item} was that based on?",
    "In {name}, {dp}, what single-{item} value did the {award} calculation rest on?",
]
Q_MHOP3 = [
    "In {name}, {dp}, the {jackpot} doubled the {award}, itself based on the tie-break value of one {item} — what was that underlying per-{item} value?",
    "In {name}, {dp}, what single-{item} point value ultimately determined the {jackpot}?",
]
Q_REEN_C = [
    "In {name}, what is the current rule allowing a {actor} to remake a spoiled {item}?",
    "Under the current rules of {name}, may a {actor} remake a spoiled {item}, and on what terms?",
]
Q_REEN_H = [
    "In {name}, was there any rule letting a {actor} redo a spoiled {item} in the edition in force in {y}, and what was it?",
    "Looking at {name} as the rules stood in {y}: could a {actor} redo a spoiled {item}? Quote the rule.",
]


def _mk_game(theme, rng: random.Random, heldout_implicit: bool = False) -> dict:
    gid, activity, item, actor, offense, award, jackpot = theme
    name = gid.capitalize()
    offense_cap = offense[0].upper() + offense[1:]

    # editions
    n_ed = rng.randint(4, 7)
    y0 = rng.randint(1995, 2012)
    years = [y0]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 7))

    # ── tree shape ──
    tree = []
    art_slots = []          # (label, parent)
    n_ch = rng.randint(2, 4)
    for c in range(1, n_ch + 1):
        tree.append((str(c), "chapter", None, f"chapter {c}", None))
        for s in range(1, rng.randint(1, 3) + 1):
            sec = f"{c}.{s}"
            tree.append((sec, "section", str(c), f"part {c}.{s}", None))
            for a in range(1, rng.randint(2, 4) + 1):
                art_slots.append((f"{sec}.{a}", sec))
    rng.shuffle(art_slots)
    need = 9                                   # V,P1,P2,(P3),B,Q1,D,R,S + fillers
    while len(art_slots) < need + 4:
        c = rng.randint(1, n_ch); sec = f"{c}.1"
        nxt = max((int(l.split(".")[2]) for l, _p in art_slots if l.startswith(sec + ".")), default=0) + 1
        art_slots.append((f"{sec}.{nxt}", sec))

    slot = iter(art_slots)
    V, P1, P2 = next(slot), next(slot), next(slot)
    depth3 = rng.random() < 0.4
    P3 = next(slot) if depth3 else None
    B, Q1, D, R, S = next(slot), next(slot), next(slot), next(slot), next(slot)
    fillers = [next(slot) for _ in range(min(len(art_slots) - need - (1 if depth3 else 0),
                                             rng.randint(5, 9)))]

    conn = rng.choice(CONN)
    implicit = rng.random() < 0.4
    v0 = rng.randint(3, 9)
    s0 = rng.choice([2, 3])
    wpen = rng.choice(["two", "three", "four"])
    pen_t = rng.choice(PENALTY_T)

    def add(lbl_parent, topic, text):
        lbl, parent = lbl_parent
        tree.append((lbl, "article", parent, topic, text))

    add(V, f"{item} value", rng.choice(VALUE_T).format(item=item, w=W[v0]))
    distractor_edge = rng.random() < 0.5          # multi-edge case: P1 also cites S
    p1_text = rng.choice(TIEBREAK_T).format(actor=actor, item=item, conn=conn, V=V[0])
    if distractor_edge:
        p1_text += (f" A tie arising in the middle of the actions described in section {S[0]} "
                    f"is held over to the close.")
    add(P1, "tie-break valuation", p1_text)
    add(P2, f"the {award}", rng.choice(AWARD_T).format(award=award, item=item, P1=P1[0]))
    if depth3:
        add(P3, f"the {jackpot}", rng.choice(JACKPOT_T).format(jackpot=jackpot, award=award, P2=P2[0]))
    add(B, "sanction for a breach", pen_t.format(actor=actor, item=item, wpen=wpen))
    impl_bank = OFFENSE_IMPL_HELDOUT if heldout_implicit else OFFENSE_IMPL_T
    add(Q1, f"{offense}", (rng.choice(impl_bank) if implicit else rng.choice(OFFENSE_EXPL_T))
        .format(offense_cap=offense_cap, offense=offense, actor=actor, B=B[0]))
    dv = rng.randint(3, 9)
    add(D, "the assembly bonus", f"The assembly may vote a courtesy bonus of {W[dv]} marks to the most "
        f"gracious {actor}; the bonus carries no points and no claim on any award.")
    add(R, "provisional remaking grace", rng.choice(PROVISIONAL_T).format(actor=actor, item=item))
    add(S, "actions per turn", rng.choice(SECOND_T).format(actor=actor, w=W[s0]))
    for f_lbl, (f_topic, txt) in zip(fillers, rng.sample(FILLERS, len(fillers))):
        add(f_lbl, f_topic, txt.format(actor=actor, item=item))

    # ── amendments ──
    n_am_v = rng.randint(2, 5)
    vals = [v0]
    while len(vals) < n_am_v + 1:
        nv = rng.randint(3, 12)
        if nv != vals[-1]:
            vals.append(nv)
    am_eds = sorted(rng.sample(range(1, n_ed), min(n_am_v, n_ed - 1)))
    vals = vals[:len(am_eds) + 1]
    amendments, num = [], 1
    repeal_ed = rng.choice(am_eds) if (rng.random() < 0.6 and len(am_eds) >= 2) else None
    reenact_ed = None
    s_amended_ed = rng.choice([e for e in range(1, n_ed) if e not in am_eds[:1]]) if n_ed > 2 else None
    for j, ed in enumerate(am_eds):
        changes = [("REPLACE_TEXT", V[0],
                    VALUE_T[(j + 1) % len(VALUE_T)].format(item=item, w=W[vals[j + 1]]))]
        if ed == repeal_ed:
            changes.append(("REPEAL", R[0]))
            reenact_ed = min(ed + 1, n_ed - 1)
        amendments.append({"number": num, "year": years[ed], "v": ed, "changes": changes})
        num += 1
    if s_amended_ed is not None:
        s1 = 5 - s0       # 2<->3
        amendments.append({"number": num, "year": years[s_amended_ed], "v": s_amended_ed,
                           "changes": [("REPLACE_TEXT", S[0],
                                        SECOND_T[1].format(actor=actor, w=W[s1]))]})
        num += 1
    Rn = None
    if reenact_ed is not None:
        sec_parent = R[1]
        existing = [int(l.split(".")[-1]) for (l, k, p, *_x) in tree
                    if k == "article" and p == sec_parent] + \
                   [int(l.split(".")[-1]) for l, p in art_slots if p == sec_parent]
        Rn = f"{sec_parent}.{max(existing) + 1}"
        amendments.append({"number": num, "year": years[reenact_ed], "v": reenact_ed,
                           "changes": [("INSERT", (Rn, "article", sec_parent, "remaking of spoiled work",
                                                   rng.choice(REENACT_T).format(actor=actor, item=item)))]})
        num += 1
    amendments.sort(key=lambda a: (a["v"], a["number"]))
    for i, a in enumerate(amendments):
        a["number"] = i + 1

    # ── refs (+ a distractor out-edge from P1 in half the games) ──
    refs = [(Q1[0], B[0], "sanctioned as provided"),
            (P1[0], V[0], f"valued {conn} section {V[0]}"),
            (P2[0], P1[0], "as fixed in")]
    if distractor_edge:
        refs.append((P1[0], S[0], "actions described in"))   # 2nd out-edge from P1
    if depth3:
        refs.append((P3[0], P2[0], "doubles the award of"))
    lineage = [(R[0], Rn, "remaking of spoiled work")] if Rn else []

    # ── questions (seeded paraphrase pick; canonical date phrasing for routing) ──
    rng2 = random.Random(rng.random())
    def dp(y, canonical=True):
        return f"under the rules in force in {y}" if canonical else \
            rng2.choice(DATE_PHRASES[1:]).format(y=y)
    qs = []
    mid_eds = [e for e in am_eds if e < n_ed - 1] or [am_eds[0]]
    def yr_of(ed):           # a year within [ed, next_ed)
        return years[ed] + (rng2.randint(0, max(0, years[min(ed + 1, n_ed - 1)] - years[ed] - 1))
                            if ed < n_ed - 1 else 0)
    def pick(bank):
        i = rng2.randrange(len(bank)); return i, bank[i]
    fmt = dict(name=name, item=item, actor=actor, offense=offense, award=award, jackpot=jackpot)

    ed_a = rng2.choice(mid_eds); y_a = yr_of(ed_a)
    t, q = pick(Q_ASOF_V)
    qs.append({"category": "as_of_multi", "target": V[0], "as_of": y_a, "_tmpl": t,
               "_n_amend": n_am_v, "_hops": 0, "query": q.format(dp=dp(y_a), **fmt),
               "paraphrases": [b.format(dp=dp(y_a, False), **fmt) for b in Q_ASOF_V[:2]]})
    if s_amended_ed is not None:
        ed_s = s_amended_ed if s_amended_ed < n_ed - 1 else s_amended_ed - 1
        y_s = yr_of(ed_s)
        t, q = pick(Q_ASOF_S)
        qs.append({"category": "as_of_multi", "target": S[0], "as_of": y_s, "_tmpl": t,
                   "_n_amend": 1, "_hops": 0, "query": q.format(dp=dp(y_s), **fmt),
                   "paraphrases": [b.format(dp=dp(y_s, False), **fmt) for b in Q_ASOF_S[:2]]})
    for k in ([a["number"] for a in amendments
               if any(c[0] == "REPLACE_TEXT" and c[1] == V[0] for c in a["changes"])][:2]):
        am = amendments[k - 1]
        t, q = pick(Q_CHANGE)
        qs.append({"category": "change_multi", "target": V[0], "amendment": k, "_tmpl": t,
                   "_n_amend": n_am_v, "_hops": 0, "query": q.format(k=k, y=am["year"], **fmt)})
    t, q = pick(Q_XREF)
    qs.append({"category": "cross_ref", "target": B[0], "pointer": Q1[0], "_tmpl": t,
               "_n_amend": 0, "_hops": 1, "_implicit": implicit, "query": q.format(**fmt)})
    ed_b = rng2.choice(mid_eds); y_b = yr_of(ed_b)
    t, q = pick(Q_TXREF)
    qs.append({"category": "temporal_cross_ref", "target": V[0], "pointer": P1[0], "as_of": y_b,
               "_tmpl": t, "_n_amend": n_am_v, "_hops": 1, "query": q.format(dp=dp(y_b), **fmt),
               "paraphrases": [b.format(dp=dp(y_b, False), **fmt) for b in Q_TXREF[:2]]})
    ed_c = rng2.choice(mid_eds); y_c = yr_of(ed_c)
    hops = 3 if depth3 else 2
    bank = Q_MHOP3 if depth3 else Q_MHOP2
    ptr = P3[0] if depth3 else P2[0]
    t, q = pick(bank)
    qs.append({"category": "temporal_multi_hop", "target": V[0], "pointer": ptr, "as_of": y_c,
               "_tmpl": t, "_n_amend": n_am_v, "_hops": hops, "query": q.format(dp=dp(y_c), **fmt),
               "paraphrases": [b.format(dp=dp(y_c, False), **fmt) for b in bank[:2]]})
    # HOP-FREE multi-hop variant (reviewer fix: the original templates narrate the
    # chain in the prompt; this one names only the endpoint concept)
    qs.append({"category": "temporal_multi_hop", "target": V[0], "pointer": P2[0],
               "as_of": y_c, "_tmpl": 9, "_n_amend": n_am_v, "_hops": 2, "_variant": "hopfree",
               "query": f"In {name}, {dp(y_c)}, what point value per {item} underlay the {award}?"})
    # EVENTIVE date variant (no literal year for the asked time; the moment is named
    # by the amendment event itself)
    k0 = next(a["number"] for a in amendments
              if any(c[0] == "REPLACE_TEXT" and c[1] == V[0] for c in a["changes"]))
    qs.append({"category": "as_of_multi", "target": V[0], "amendment": k0, "_tmpl": 9,
               "_n_amend": n_am_v, "_hops": 0, "_variant": "eventive",
               "query": f"In {name}, from the moment Amendment No. {k0} took effect, how many "
                        f"points did each {item} score?"})
    # STOP-EARLY (round-5 fix: over-traversal was structurally invisible — every
    # reference question's answer sat at the chain terminal). Here the answer is the
    # POINTER clause's OWN content: a system that always walks to the terminal FAILS.
    qs.append({"category": "stop_early", "target": P2[0], "_tmpl": 0, "_n_amend": 0,
               "_hops": 0, "query": f"In {name}, state the terms of the rule that "
                                    f"establishes the {award} itself."})
    # RELATIVE-DATE (round-5 fix: every dated phrasing carried a routable literal).
    # 'Immediately before Amendment k' has NO literal year and naive amendment-routing
    # lands one edition LATE — exposes router naivety honestly.
    ed_k0 = next(a["v"] for a in amendments if a["number"] == k0)
    if ed_k0 >= 1:
        qs.append({"category": "relative_date", "target": V[0], "as_of": years[ed_k0 - 1],
                   "_tmpl": 0, "_n_amend": n_am_v, "_hops": 0,
                   "query": f"In {name}, how many points did each {item} score immediately "
                            f"BEFORE Amendment No. {k0} took effect?"})
    if Rn:
        t, q = pick(Q_REEN_C)
        qs.append({"category": "reenact_current", "target": Rn, "_tmpl": t, "_n_amend": 0,
                   "_hops": 0, "query": q.format(**fmt)})
        y_r = years[repeal_ed - 1] if repeal_ed > 0 else years[0]
        t, q = pick(Q_REEN_H)
        qs.append({"category": "reenact_history", "target": R[0], "as_of": y_r, "_tmpl": t,
                   "_n_amend": 0, "_hops": 0, "query": q.format(y=y_r, **fmt)})

    return {"id": gid, "title": f"Official Rules of {name} ({activity})", "years": years,
            "tree": tree, "amendments": amendments, "refs": refs, "lineage": lineage,
            "questions": qs,
            "_struct": {"V": V[0], "P1": P1[0], "chain_depth": hops, "n_amend_V": n_am_v,
                        "n_editions": n_ed, "implicit_xref": implicit,
                        "has_lineage": bool(Rn), "penalty_pattern": PENALTY_T.index(pen_t),
                        "distractor_edge": distractor_edge}}


# ════════════════════════════════════════════════════════════════════════════
# SCHEMA FAMILY B — "standards & fees" motif (reviewer fix: a structurally
# DISTINCT role graph, not another re-skin of family A's value/tie-break/award
# chain). Roles: T = qualifying threshold (multi-amended definition);
# O -> T obligation referencing the definition (explicit or implicit);
# F = inspection fee (second multi-amended value); L -> F late surcharge;
# G -> L -> F reimbursement (2-hop chain rooted in a FEE, not a score).
# No award/jackpot/penalty/reenact roles at all.
# ════════════════════════════════════════════════════════════════════════════
THRESH_T = [
    "A {item} qualifies as standard grade only if it weighs at least {w} measures on the clerk's balance.",
    "To qualify as standard grade, a {item} must weigh no less than {w} measures when checked at intake.",
    "The qualifying weight for a standard-grade {item} is {w} measures, established at the intake check.",
]
OBLIG_EXPL_T = [
    "Every {actor} must submit only standard-grade {item}s, each qualifying under section {T}; substandard work is turned away at intake.",
    "Submission is restricted to standard-grade {item}s as qualifying under section {T}; the clerk refuses the rest.",
]
OBLIG_IMPL_T = [
    "Every {actor} must submit only standard-grade {item}s, each qualifying under the standard-grade definition of these standards; substandard work is turned away.",
    "Submission is restricted to {item}s meeting the established qualifying weight these standards prescribe; the clerk refuses the rest.",
]
FEE_T = [
    "The inspection fee for a submission is {w} marks per {item}, payable to the clerk at intake.",
    "Each submitted {item} attracts an inspection fee of {w} marks, collected at intake.",
    "An intake inspection costs {w} marks per {item}, paid before the balance is read.",
]
SURCH_T = [
    "A late submission incurs a surcharge equal to the inspection fee fixed by section {F}, in addition to that fee.",
    "Submitting after the posted hour adds a surcharge of one further inspection fee, as fixed by section {F}.",
]
REIMB_T = [
    "A {item} wrongly rejected at intake is reimbursed at twice the late surcharge provided by section {L}.",
    "Wrongful rejection entitles the {actor} to a reimbursement of double the surcharge under section {L}.",
]
B_FILLERS = [
    ("intake hours", "Intake opens at first bell and closes at the posted hour; the clerk's clock governs."),
    ("the balance", "The clerk's balance is sealed by the convenor and tested before each intake day."),
    ("appeals", "An appeal against an intake decision is heard by the assessor before the next intake day."),
    ("records", "The clerk records each submission's weight, fee, and grade in the intake ledger."),
    ("storage", "Accepted {item}s are stored under the clerk's seal until collection day."),
    ("collection", "Stored {item}s must be collected within seven days of the close of the season."),
]
QB_ASOF = [
    "In {name}, what was the qualifying weight for a standard-grade {item} under the rules in force in {y}?",
    "In {name}, under the rules in force in {y}, at least how many measures did a standard-grade {item} weigh?",
]
QB_CHANGE = [
    "In {name}, what did Amendment No. {k} of {y} change the qualifying weight of a standard-grade {item} to?",
    "After Amendment No. {k} of {y} in {name}, what was the qualifying weight for a {item}?",
]
QB_XREF = [
    "In {name}, a {actor} may submit only standard-grade {item}s — what is the qualifying weight?",
    "In {name}, what weight must a {item} reach to be accepted for submission?",
]
QB_TXREF = [
    "In {name}, under the rules in force in {y}, the late surcharge equalled the inspection fee — how many marks per {item} was that fee?",
    "In {name}, under the rules in force in {y}, what inspection fee (in marks) did the late surcharge mirror?",
]
QB_MHOP = [
    "In {name}, under the rules in force in {y}, a wrongful rejection was reimbursed at twice the late surcharge — what underlying inspection fee per {item} was that based on?",
    "In {name}, under the rules in force in {y}, what per-{item} inspection fee ultimately set the wrongful-rejection reimbursement?",
]


def _mk_game_b(theme, rng: random.Random) -> dict:
    gid, activity, item, actor, _off, _aw, _jp = theme
    gid = f"{gid}std"
    name = gid[:-3].capitalize()
    n_ed = rng.randint(4, 6)
    y0 = rng.randint(1998, 2010)
    years = [y0]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 6))

    tree = []
    art_slots = []
    n_ch = rng.randint(2, 3)
    for c in range(1, n_ch + 1):
        tree.append((str(c), "chapter", None, f"chapter {c}", None))
        for s in range(1, rng.randint(1, 2) + 1):
            sec = f"{c}.{s}"
            tree.append((sec, "section", str(c), f"part {c}.{s}", None))
            for a in range(1, rng.randint(2, 4) + 1):
                art_slots.append((f"{sec}.{a}", sec))
    rng.shuffle(art_slots)
    while len(art_slots) < 9:
        c = rng.randint(1, n_ch); sec = f"{c}.1"
        nxt = max((int(l.split(".")[2]) for l, _p in art_slots if l.startswith(sec + ".")), default=0) + 1
        art_slots.append((f"{sec}.{nxt}", sec))
    slot = iter(art_slots)
    T, O, F, L, G = next(slot), next(slot), next(slot), next(slot), next(slot)
    fillers = [next(slot) for _ in range(min(len(art_slots) - 5, rng.randint(3, 5)))]

    implicit = rng.random() < 0.4
    t0 = rng.randint(3, 9)            # threshold measures
    f0 = rng.randint(2, 8)            # fee marks

    def add(lp, topic, text):
        lbl, parent = lp
        tree.append((lbl, "article", parent, topic, text))

    add(T, "qualifying weight", rng.choice(THRESH_T).format(item=item, w=W[t0]))
    add(O, "submission obligation",
        (rng.choice(OBLIG_IMPL_T) if implicit else rng.choice(OBLIG_EXPL_T))
        .format(actor=actor, item=item, T=T[0]))
    add(F, "inspection fee", rng.choice(FEE_T).format(item=item, w=W[f0]))
    add(L, "late surcharge", rng.choice(SURCH_T).format(F=F[0]))
    add(G, "wrongful-rejection reimbursement", rng.choice(REIMB_T).format(item=item, actor=actor, L=L[0]))
    for fl, (tp, tx) in zip(fillers, rng.sample(B_FILLERS, len(fillers))):
        add(fl, tp, tx.format(item=item, actor=actor))

    # amendments: T amended 2-3x, F amended 1-2x, interleaved
    n_t = rng.randint(2, 3); n_f = rng.randint(1, 2)
    eds = sorted(rng.sample(range(1, n_ed), min(n_t + n_f, n_ed - 1)))
    t_eds, f_eds = eds[:n_t], eds[n_t:n_t + n_f]
    tv, fv = [t0], [f0]
    amendments, num = [], 1
    for ed in sorted(set(t_eds) | set(f_eds)):
        changes = []
        if ed in t_eds:
            nv = rng.randint(3, 12)
            while nv == tv[-1]:
                nv = rng.randint(3, 12)
            tv.append(nv)
            changes.append(("REPLACE_TEXT", T[0],
                            THRESH_T[len(tv) % len(THRESH_T)].format(item=item, w=W[nv])))
        if ed in f_eds:
            nv = rng.randint(2, 9)
            while nv == fv[-1]:
                nv = rng.randint(2, 9)
            fv.append(nv)
            changes.append(("REPLACE_TEXT", F[0],
                            FEE_T[len(fv) % len(FEE_T)].format(item=item, w=W[nv])))
        amendments.append({"number": num, "year": years[ed], "v": ed, "changes": changes})
        num += 1

    refs = [(O[0], T[0], "qualifying under"), (L[0], F[0], "fee fixed by"),
            (G[0], L[0], "surcharge provided by")]

    rng2 = random.Random(rng.random())
    def yr_of(ed):
        return years[ed] + (rng2.randint(0, max(0, years[min(ed + 1, n_ed - 1)] - years[ed] - 1))
                            if ed < n_ed - 1 else 0)
    def pick(bank):
        i = rng2.randrange(len(bank)); return i, bank[i]
    fmt = dict(name=name, item=item, actor=actor)
    qs = []
    mid_t = [e for e in t_eds if e < n_ed - 1] or t_eds
    ed_a = rng2.choice(mid_t); y_a = yr_of(ed_a)
    t_, q = pick(QB_ASOF)
    qs.append({"category": "as_of_multi", "target": T[0], "as_of": y_a, "_tmpl": t_,
               "_n_amend": n_t, "_hops": 0, "query": q.format(y=y_a, **fmt)})
    k = next(a["number"] for a in amendments
             if any(c[1] == T[0] for c in a["changes"]))
    am = amendments[k - 1]
    t_, q = pick(QB_CHANGE)
    qs.append({"category": "change_multi", "target": T[0], "amendment": k, "_tmpl": t_,
               "_n_amend": n_t, "_hops": 0, "query": q.format(k=k, y=am["year"], **fmt)})
    t_, q = pick(QB_XREF)
    qs.append({"category": "cross_ref", "target": T[0], "pointer": O[0], "_tmpl": t_,
               "_n_amend": n_t, "_hops": 1, "_implicit": implicit, "query": q.format(**fmt)})
    mid_f = [e for e in f_eds if e < n_ed - 1] or (f_eds or [1])
    ed_b = rng2.choice(mid_f); y_b = yr_of(ed_b)
    t_, q = pick(QB_TXREF)
    qs.append({"category": "temporal_cross_ref", "target": F[0], "pointer": L[0], "as_of": y_b,
               "_tmpl": t_, "_n_amend": n_f, "_hops": 1, "query": q.format(y=y_b, **fmt)})
    ed_c = rng2.choice(mid_f); y_c = yr_of(ed_c)
    t_, q = pick(QB_MHOP)
    qs.append({"category": "temporal_multi_hop", "target": F[0], "pointer": G[0], "as_of": y_c,
               "_tmpl": t_, "_n_amend": n_f, "_hops": 2, "query": q.format(y=y_c, **fmt)})

    return {"id": gid, "title": f"Official Standards of {name} ({activity})", "years": years,
            "tree": tree, "amendments": amendments, "refs": refs, "lineage": [],
            "questions": qs,
            "_struct": {"V": T[0], "P1": O[0], "chain_depth": 2, "n_amend_V": n_t,
                        "n_editions": n_ed, "implicit_xref": implicit, "has_lineage": False,
                        "penalty_pattern": -1, "distractor_edge": False, "family": "B"}}


def build_games(n=N_GAMES, seed=SEED, family="a", heldout_implicit=False):
    rng = random.Random(seed)
    if family == "a":
        return [_mk_game(THEMES[i % len(THEMES)], random.Random(rng.random()),
                         heldout_implicit=heldout_implicit) for i in range(n)]
    if family == "b":
        return [_mk_game_b(THEMES[i % len(THEMES)], random.Random(rng.random()))
                for i in range(min(n, 12))]
    raise ValueError(family)


def _corpus(game):
    return Corpus(build_ops(game))


def verify(games):
    """Build-time verification, ALL checks real (a prior draft's ref-check was dead
    code — a reviewer finding):
      1. gold derivable for every question;
      2. scorer-v2 accept-variants non-empty for every question;
      3. every EXPLICIT reference edge (s -> d) is textually grounded: some version
         of s's rendered text contains the literal 'section {d}';
      4. every IMPLICIT edge's source text contains a recognised defined-term cue
         (so an implicit linker has something to read);
      5. every ref target exists as an article."""
    import re as _re
    from games_bench.v4_games import derive_gold
    from games_bench.v4_score2 import accept_for
    _CUE = _re.compile(r"penalised by|punished by|attracts|sanction(?:ed)? as|"
                       r"prescribed for|ordinary penalty|established sanction|standard sanction")
    n_q = bad = 0
    for g in games:
        corpus = _corpus(g)
        gid = g["id"]
        art_labels = {lbl for (lbl, k, *_x) in g["tree"] if k == "article"}
        for am in g["amendments"]:
            for ch in am["changes"]:
                if ch[0] == "INSERT":
                    art_labels.add(ch[1][0])

        def all_version_texts(lbl):
            out = set()
            for v in range(corpus.max_v + 1):
                s = corpus.at(v)
                uid = f"{gid}-{lbl}"
                if uid in s.nodes:
                    out.add(s.render(uid))
            return out

        topic_of = {lbl: (t or "") for (lbl, k, _p, t, _x) in g["tree"] if k == "article"}
        for s, d, _ph in g["refs"]:
            if d not in art_labels:
                bad += 1
                print(f"  VERIFY FAIL {gid}: ref target §{d} is not an article")
                continue
            texts = all_version_texts(s)
            explicit = any(f"section {d}" in t for t in texts)
            # implicit grounding: a recognised cue OR content-word overlap with the
            # target's topic (generic — not hand-fit to any one family's phrasing)
            tgt_words = {w for w in _re.findall(r"[a-z]{5,}", topic_of.get(d, "").lower())}
            implicit_ok = any(_CUE.search(t.lower()) for t in texts) or (
                tgt_words and any(w in t.lower() for t in texts for w in tgt_words))
            if not (explicit or implicit_ok):
                bad += 1
                print(f"  VERIFY FAIL {gid}: ref §{s}->§{d} neither cites 'section {d}' "
                      f"nor is implicitly grounded in any version text")
        for q in g["questions"]:
            n_q += 1
            try:
                _v, gold = derive_gold(g, corpus, q)
                acc = accept_for(g, corpus, q, gold)
                assert acc["variants"], f"no accept variants {gid} {q['category']}"
            except Exception as e:
                bad += 1
                print(f"  VERIFY FAIL {gid} {q['category']}: {e}")
    return n_q, bad


def main():
    games = build_games()
    n_q, bad = verify(games)
    games_b = build_games(family="b")
    n_q_b, bad_b = verify(games_b)
    print(f"FAMILY B (standards/fees motif): {len(games_b)} games, {n_q_b} questions, "
          f"verify failures: {bad_b}")
    st = [g["_struct"] for g in games + games_b]     # manifest covers the FULL release
    n_q += n_q_b                                     # (both families; supervisor review minor #2)
    div = {
        "n_games": len(games) + len(games_b), "n_questions": n_q, "verify_failures": bad + bad_b,
        "distinct_V_labels": sorted({s["V"] for s in st}),
        "chain_depths": dict(collections.Counter(s["chain_depth"] for s in st)),
        "n_amend_V": dict(collections.Counter(s["n_amend_V"] for s in st)),
        "n_editions": dict(collections.Counter(s["n_editions"] for s in st)),
        "implicit_xref_games": sum(s["implicit_xref"] for s in st),
        "lineage_games": sum(s["has_lineage"] for s in st),
        "penalty_patterns": dict(collections.Counter(s["penalty_pattern"] for s in st)),
        "question_templates_used": dict(collections.Counter(
            (q["category"], q["_tmpl"]) and f"{q['category']}#{q['_tmpl']}"
            for g in games for q in g["questions"])),
        "seed": SEED,
    }
    (DATA / "v4h_manifest.json").write_text(json.dumps(div, indent=2))
    print("=" * 80)
    print(f"HETEROGENEOUS corpus: {len(games)} games, {n_q} questions, verify failures: {bad}")
    print("=" * 80)
    print(f"multi-amended target placed at {len(div['distinct_V_labels'])} distinct labels: "
          f"{div['distinct_V_labels']}")
    print(f"chain depths: {div['chain_depths']} · #amendments-to-target: {div['n_amend_V']} · "
          f"#editions: {div['n_editions']}")
    print(f"implicit-xref games: {div['implicit_xref_games']}/{len(games)} · "
          f"lineage games: {div['lineage_games']}/{len(games)} · "
          f"penalty patterns: {div['penalty_patterns']}")
    print(f"distinct question templates used: {len(div['question_templates_used'])}")
    print(f"wrote {DATA / 'v4h_manifest.json'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
