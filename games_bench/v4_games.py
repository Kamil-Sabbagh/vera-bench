#!/usr/bin/env python3
"""v4 HARD benchmark — multi-game scale module (Claude hand-authored).

Each game is a self-contained dict (tree / amendments / refs / lineage) PLUS a list
of QUESTION SPECS. A spec only names the category, the query, the ANSWER clause
(`target`), an optional `pointer` (cross-ref), and a version selector (`as_of` year
or `amendment` number). The GOLD TEXT is DERIVED from the core.py Op log — never
hand-typed — so gold stays a deterministic function of the corpus.

Hardening levers (validated on the pilot, see memory benchmark-hardening-levers):
  multi-amendment (version axis) · cross-reference / multi-hop (retrieval axis,
  the irreducible win) · repeal-and-re-enact lineage. NOT near-duplicates.

Run:  python -m games_bench.v4_games            # build + verify + Stage-A de-sat report
      python -m games_bench.v4_games --eval      # method-win eval (OURS/FAIR/date-blind) + clustered CI
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
from games_bench.core import Corpus
from games_bench.v4_pilot import GAME as VERIDIAN, build_ops

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

# ── question specs for veridian (the pilot game; gold derived from its log) ──
VERIDIAN["questions"] = [
    {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
     "query": "In Veridian, how many points did each claimed region score under the rules in force in 2013?"},
    {"category": "as_of_multi", "target": "2.2.1", "as_of": 2014,
     "query": "In Veridian, after how many tricks did the trump region rotate under the rules in force in 2014?"},
    {"category": "change_multi", "target": "3.1.1", "amendment": 2,
     "query": "In Veridian, what did Amendment No. 2 of 2010 change the scoring of a claimed region to?"},
    {"category": "change_multi", "target": "2.2.1", "amendment": 2,
     "query": "In Veridian, what did Amendment No. 2 of 2010 change the trump-region rotation to?"},
    {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
     "query": "In Veridian, what is the penalty for contesting a region without spending the required influence (an improper contest)?"},
    {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
     "query": "In Veridian, the collusion rule says it is sanctioned as for a renege — what is that renege sanction?"},
    {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
     "query": "In Veridian, under the rules in force in 2013, when a match ends level on points, what point value is used for each claimed region to break the tie?"},
    {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": None,
     "query": "In Veridian, under the current rules, when a match ends level on points, what point value is used for each claimed region to break the tie?"},
    {"category": "reenact_current", "target": "2.1.4",
     "query": "In Veridian, what is the current rule allowing a player to correct or take back a misplayed lead?"},
    {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
     "query": "In Veridian, was there any rule letting a player retract a led card in the edition in force in 2008, and what was it?"},
]

# ════════════════════════════════════════════════════════════════════════════
# GAME 2 — Emberwright (forge-crafting competition). Distinct vocabulary; hard
# structures: §3.1.1 commission value amended 3× (5→7→9→8); §2.1.1 actions amended
# 2× (two→three→two-with-rider); cross-ref §3.2.2→§3.2.1 and §3.2.3→§3.2.1;
# temporal cross-ref §3.1.3 (tie-break) → multi-amended §3.1.1; repeal+re-enact
# §2.1.3 (provisional) → §2.1.4.
# ════════════════════════════════════════════════════════════════════════════
EMBERWRIGHT = {
    "id": "emberwright", "title": "Official Rules of Emberwright (forge-crafting competition)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Forge and Stock", None),
        ("1.1", "section", "1", "The Forge", None),
        ("1.1.1", "article", "1.1", "forge layout",
         "Each smith works a forge of five stations arranged in a row: the bellows, the "
         "anvil, the quench, the grinding wheel, and the display rack. Only one station "
         "may be operated per action."),
        ("1.1.2", "article", "1.1", "heat track",
         "Forge heat is tracked from one to ten on the bellows dial. Heat rises by two "
         "when the bellows are worked and falls by one at the end of every round. A craft "
         "begun above heat seven gains a temper bonus."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening materials",
         "Each smith begins with six bars of iron, two of silver, and one of gold. Bars "
         "are consumed when a commission is struck and are not replenished except by "
         "completing a masterwork."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each smith holds a reserve of four apprentice tokens. An apprentice token is "
         "spent to take a second action in a round and is recovered only by winning a "
         "commission outright."),
        ("2", "chapter", None, "Working the Forge", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a smith takes exactly two actions, drawn from working a station, "
         "claiming a commission, or trading at the market. The same station may not be "
         "worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A smith may trade at the market once per round, exchanging two bars of any one "
         "metal for one bar of any other. The market is closed during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice forge-grace",
         "As a provisional measure during a smith's first sanctioned competition, that smith "
         "may reheat the forge once per round without spending an action. This transitional "
         "grace offsets inexperience and lapses at the end of the debut competition. The grace "
         "may not raise heat above seven and may never be used in the final round."),
        ("2.2", "section", "2", "Crafting", None),
        ("2.2.1", "article", "2.2", "striking a commission",
         "Striking a commission requires the forge to be at or above heat five and consumes "
         "the bars listed on the commission card. A struck commission is placed on the display "
         "rack and may not be unmade."),
        ("2.2.2", "article", "2.2", "masterwork bonus",
         "A smith who strikes three commissions of the same metal in one competition completes "
         "a masterwork, replenishing all spent bars of that metal and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "commission value",
         "Each struck commission scores five points at the close of the competition, and a "
         "commission struck above heat seven scores twice its value. Unstruck commissions "
         "score nothing."),
        ("3.1.2", "article", "3.1", "the masterwork award",
         "A smith who completes a masterwork earns a masterwork award of six points. The award "
         "is granted once per competition and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two smiths are level on points at the close of the competition, the tie is broken "
         "in favour of the smith whose struck commissions carry the greater total value, each "
         "commission valued as defined in section 3.1.1. A smith holding more gold bars wins any "
         "remaining tie."),
        ("3.1.4", "article", "3.1", "the grand commission award",
         "The grand commission award presented to the champion at a competition's close is three "
         "times the tie-break value of a single commission as fixed in section 3.1.3, paid in guild "
         "marks. The award is presented once and may not be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "false-strike penalty",
         "Striking a commission without the required heat or bars is a false strike, penalised by "
         "the loss of the smith's two highest-scoring struck commissions. A false strike discovered "
         "after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "sabotage sanction",
         "Cooling a rival's forge or removing a rival's bars is sabotage, sanctioned as for a false "
         "strike under section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between smiths is collusion, sanctioned as for a false strike "
         "under section 3.2.1 and, in addition, the forfeiture of the colluding smiths' apprentice "
         "tokens for the remainder of the competition."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each struck commission scores seven points at the close of the competition, and a "
             "commission struck above heat seven scores twice its value. Unstruck commissions "
             "score nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each struck commission scores nine points at the close of the competition, and a "
             "commission struck above heat seven scores twice its value. A commission struck during "
             "the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a smith takes exactly three actions, drawn from working a station, "
             "claiming a commission, or trading at the market. No more than two of the three actions "
             "may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each struck commission scores eight points at the close of the competition, and a "
             "commission struck above heat seven scores twice its value. Unstruck commissions "
             "score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "reheat correction",
             "A smith may correct a single misjudged reheat in a round before the next action is "
             "taken, provided it does not raise heat above seven. Unlike the former novice grace, "
             "this correction is available to every smith, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each smith holds a reserve of six apprentice tokens. An apprentice token is spent to "
             "take a second action in a round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a smith takes exactly two actions, drawn from working a station, claiming "
             "a commission, or trading at the market, and may not work the same station twice; a smith "
             "at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a false strike under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a false strike under section 3.2.1"),
        ("3.1.3", "3.1.1", "each commission valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single commission as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "reheat correction / novice grace")],
    "questions": [
        # MULTI-HOP: §3.1.4 -> §3.1.3 -> §3.1.1 (terminal, multi-amended); answer = §3.1.1 @ date.
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2012,
         "query": "In Emberwright, under the rules in force in 2012, the grand commission award to the champion is set at three times what per-commission point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Emberwright, how many points did each struck commission score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Emberwright, how many actions did a smith take each round under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Emberwright, what did Amendment No. 2 of 2009 change the score of a struck commission to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Emberwright, what did Amendment No. 2 of 2009 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Emberwright, what is the penalty for cooling a rival's forge or removing a rival's bars (sabotage)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Emberwright, what penalty does agreeing to fix commissions between smiths incur, beyond losing apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Emberwright, under the rules in force in 2012, when two smiths finish level on points, what point value is used for each struck commission to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Emberwright, under the rules in force in 2007, when two smiths finish level on points, what point value is used for each struck commission to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Emberwright, what is the current rule letting a smith correct a misjudged reheat?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Emberwright, was there any rule letting a smith reheat the forge without spending an action in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 3 — Tideglass (tidal pearl-diving race). §3.1.1 pearl value 3→5→7→6 (×3);
# §2.1.1 descent rate two→three→two+rider (×2); §1.2.2 ballast 8→10; repeal+re-enact
# §2.1.3→§2.1.4; temporal cross-ref §3.1.3→§3.1.1; cross-ref §3.2.2/§3.2.3→§3.2.1.
# ════════════════════════════════════════════════════════════════════════════
TIDEGLASS = {
    "id": "tideglass", "title": "Official Rules of Tideglass (tidal pearl-diving)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Reef and Diver", None),
        ("1.1", "section", "1", "The Reef", None),
        ("1.1.1", "article", "1.1", "reef layout",
         "The reef is charted as a fan of nine beds descending in three depth bands. The "
         "deepest band may be entered only when the tide stands at slack or low."),
        ("1.1.2", "article", "1.1", "tide track",
         "The tide advances along a track of six steps from high to low and back. Each step "
         "shifts every diver one band of permitted depth, and a bed left open at high tide is "
         "swept clear of loose pearls."),
        ("1.2", "section", "1", "The Diver", None),
        ("1.2.1", "article", "1.2", "air allowance",
         "Each diver begins a descent with an air allowance of twelve breaths. One breath is "
         "spent for each band descended and for each bed worked, and a diver out of air must "
         "surface immediately, forfeiting any pearls not yet secured."),
        ("1.2.2", "article", "1.2", "ballast reserve",
         "Each diver carries a ballast reserve of eight weights. A weight is spent to hold "
         "position on a contested bed and is recovered only by surfacing with a full catch."),
        ("2", "chapter", None, "The Dive", None),
        ("2.1", "section", "2", "Descent", None),
        ("2.1.1", "article", "2.1", "descent actions",
         "On each dive a diver takes exactly two actions, chosen from descending a band, "
         "working a bed, or setting ballast. The same action may not be taken twice in one dive."),
        ("2.1.2", "article", "2.1", "surfacing",
         "A diver may surface from any band as a free action, banking all secured pearls. A "
         "diver who surfaces may not descend again until the tide has advanced one step."),
        ("2.1.3", "article", "2.1", "provisional novice air-grace",
         "As a provisional measure during a diver's first sanctioned regatta, that diver is "
         "granted two extra breaths of air on each descent. This transitional grace eases the "
         "newcomer's lungs and lapses at the close of the debut regatta. The extra breaths may "
         "not be carried between descents and may never be used to enter the deepest band."),
        ("2.2", "section", "2", "Harvest", None),
        ("2.2.1", "article", "2.2", "working a bed",
         "Working a bed yields one pearl for each full breath spent on it, to a maximum of "
         "three pearls. A bed worked to exhaustion is closed for the remainder of the regatta."),
        ("2.2.2", "article", "2.2", "contested beds",
         "A bed worked by two divers on the same tide step is contested and yields to neither "
         "until one diver sets a ballast weight to hold it. An unheld contested bed is swept at "
         "the next high tide."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "pearl value",
         "Each secured pearl scores three points at the close of the regatta, and a pearl taken "
         "from the deepest band scores twice its value. Pearls lost to a forced surfacing score "
         "nothing."),
        ("3.1.2", "article", "3.1", "depth bonus",
         "A diver who secures a pearl from every depth band in a single descent earns a depth "
         "bonus of four points. The bonus is granted once per regatta and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two divers are level on points at the close of the regatta, the tie is broken in "
         "favour of the diver whose secured pearls carry the greater total value, each pearl valued "
         "as defined in section 3.1.1. A diver holding more ballast weights wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the regatta grand prize",
         "The regatta grand prize awarded to the champion is three times the tie-break value of a "
         "single pearl as fixed in section 3.1.3, paid from the regatta purse. The prize is awarded "
         "once and may not be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "fouling penalty",
         "Working a bed already closed, or descending past the tide-permitted band, is a fouling "
         "violation, penalised by the loss of the diver's two highest-scoring secured pearls. A foul "
         "discovered after the regatta is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tangle sanction",
         "Cutting a rival's air-line or fouling a rival's ballast is a tangle, sanctioned as for a "
         "fouling violation under section 3.2.1, applied to the descent in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing beds by prior arrangement between divers is collusion, sanctioned as for a fouling "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding divers' "
         "ballast reserve for the remainder of the regatta."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each secured pearl scores five points at the close of the regatta, and a pearl taken "
             "from the deepest band scores twice its value. Pearls lost to a forced surfacing score "
             "nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each secured pearl scores seven points at the close of the regatta, and a pearl taken "
             "from the deepest band scores twice its value. A pearl secured on a falling tide scores "
             "one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each dive a diver takes exactly three actions, chosen from descending a band, working "
             "a bed, or setting ballast. No more than two of the three actions may be spent working beds.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each secured pearl scores six points at the close of the regatta, and a pearl taken from "
             "the deepest band scores twice its value. Pearls lost to a forced surfacing score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "ascent correction",
             "A diver may correct a single mistimed surfacing in a dive before the tide next advances, "
             "provided it does not re-enter the deepest band. Unlike the former novice grace, this "
             "correction is available to every diver, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each diver carries a ballast reserve of ten weights. A weight is spent to hold position on "
             "a contested bed and is recovered only by surfacing with a full catch."),
            ("REPLACE_TEXT", "2.1.1",
             "On each dive a diver takes exactly two actions, chosen from descending a band, working a bed, "
             "or setting ballast, and may not repeat an action; a diver at zero air forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a fouling violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a fouling violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each pearl valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single pearl as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "ascent correction / novice air-grace")],
    "questions": [
        # MULTI-HOP: §3.1.4 -> §3.1.3 -> §3.1.1 (terminal, multi-amended).
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2013,
         "query": "In Tideglass, under the rules in force in 2013, the regatta grand prize to the champion is set at three times what per-pearl point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Tideglass, how many points did each secured pearl score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Tideglass, how many actions did a diver take on each dive under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Tideglass, what did Amendment No. 2 of 2010 change the score of a secured pearl to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Tideglass, what did Amendment No. 2 of 2010 change the number of actions per dive to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Tideglass, what is the penalty for cutting a rival's air-line or fouling a rival's ballast (a tangle)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Tideglass, what penalty does dividing beds by prior arrangement incur, beyond losing the ballast reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Tideglass, under the rules in force in 2013, when two divers finish level on points, what point value is used for each secured pearl to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Tideglass, under the rules in force in 2008, when two divers finish level on points, what point value is used for each secured pearl to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Tideglass, what is the current rule letting a diver correct a mistimed surfacing?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Tideglass, was there any rule granting a diver extra breaths of air on a descent in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 4 — Quillmark (manuscript illumination). §3.1.1 page value 4→6→8→7 (×3);
# §2.1.1 actions two→three→two+rider (×2); §1.2.2 gilt 8→12; repeal+re-enact
# §2.1.3→§2.1.4; temporal cross-ref §3.1.3→§3.1.1; cross-ref §3.2.2/§3.2.3→§3.2.1.
# ════════════════════════════════════════════════════════════════════════════
QUILLMARK = {
    "id": "quillmark", "title": "Official Rules of Quillmark (manuscript illumination)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Materials and Setup", None),
        ("1.1", "section", "1", "The Scriptorium", None),
        ("1.1.1", "article", "1.1", "desk layout",
         "Each scribe works a desk of four stations: the inkwell, the rule-board, the gilding tray, "
         "and the drying rack. A page may rest on only one station at a time."),
        ("1.1.2", "article", "1.1", "ink track",
         "Ink is tracked from one to eight on the inkwell gauge. Ink rises by two when the inkwell is "
         "tended and falls by one at the end of each session. A page begun below ink three is spoiled."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening vellum",
         "Each scribe begins with five sheets of vellum and two sheets of parchment. Sheets are consumed "
         "when a page is illuminated and are not replenished except by completing a codex."),
        ("1.2.2", "article", "1.2", "gilt reserve",
         "Each scribe holds a reserve of eight flakes of gilt. A flake is spent to claim a contested margin "
         "and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Scribing", None),
        ("2.1", "section", "2", "Sessions", None),
        ("2.1.1", "article", "2.1", "actions per session",
         "In each session a scribe takes exactly two actions, drawn from tending a station, illuminating a "
         "page, or trading at the stall. The same station may not be tended twice in one session."),
        ("2.1.2", "article", "2.1", "the stall",
         "A scribe may trade at the stall once per session, exchanging two sheets of one kind for one sheet "
         "of the other. The stall is shut during the final session."),
        ("2.1.3", "article", "2.1", "provisional apprentice indulgence",
         "As a provisional measure during a scribe's first sanctioned commission, that scribe may re-ink a "
         "spoiled page once per session without spending an action. This transitional indulgence forgives "
         "early clumsiness and lapses at the close of the debut commission. The indulgence may not raise ink "
         "above three and may never be used in the final session."),
        ("2.2", "section", "2", "Illumination", None),
        ("2.2.1", "article", "2.2", "gilding a page",
         "Gilding a page requires the inkwell at or above ink four and consumes the sheets named on the "
         "commission. A gilded page is laid on the drying rack and may not be reworked."),
        ("2.2.2", "article", "2.2", "contested margins",
         "A margin claimed by two scribes in one session is contested and is illuminated by neither until one "
         "scribe spends a flake of gilt to claim it. An unclaimed margin scores nothing."),
        ("3", "chapter", None, "Adjudication and Conduct", None),
        ("3.1", "section", "3", "Adjudication", None),
        ("3.1.1", "article", "3.1", "page value",
         "Each illuminated page scores four points at the close of the commission, and a page gilded above ink "
         "six scores twice its value. Unfinished pages score nothing."),
        ("3.1.2", "article", "3.1", "the codex award",
         "A scribe who completes a codex of three pages in one suit of illumination earns a codex award of six "
         "points. The award is granted once per commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two scribes are level on points at the close of the commission, the tie is broken in favour of "
         "the scribe whose illuminated pages carry the greater total value, each page valued as defined in "
         "section 3.1.1. A scribe holding more gilt flakes wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "forgery penalty",
         "Illuminating a page without the required ink or sheets is forgery, penalised by the loss of the "
         "scribe's two highest-scoring illuminated pages. A forgery discovered after adjudication stands and "
         "is not penalised."),
        ("3.2.2", "article", "3.2", "defacement sanction",
         "Smudging a rival's page or spilling a rival's ink is defacement, sanctioned as for forgery under "
         "section 3.2.1, applied to the session in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Trading commissions by prior arrangement between scribes is collusion, sanctioned as for forgery "
         "under section 3.2.1 and, in addition, the forfeiture of the colluding scribes' gilt reserve for the "
         "remainder of the commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each illuminated page scores six points at the close of the commission, and a page gilded above "
             "ink six scores twice its value. Unfinished pages score nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each illuminated page scores eight points at the close of the commission, and a page gilded above "
             "ink six scores twice its value. A page completed in the final session scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "In each session a scribe takes exactly three actions, drawn from tending a station, illuminating a "
             "page, or trading at the stall. No more than two of the three actions may be spent tending stations.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each illuminated page scores seven points at the close of the commission, and a page gilded above "
             "ink six scores twice its value. Unfinished pages score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "stroke correction",
             "A scribe may correct a single misdrawn stroke in a session before the next action is taken, provided "
             "it does not raise ink above three. Unlike the former apprentice indulgence, this correction is "
             "available to every scribe, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each scribe holds a reserve of twelve flakes of gilt. A flake is spent to claim a contested margin "
             "and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "In each session a scribe takes exactly two actions, drawn from tending a station, illuminating a page, "
             "or trading at the stall, and may not tend the same station twice; a scribe at ink eight forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for forgery under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for forgery under section 3.2.1"),
        ("3.1.3", "3.1.1", "each page valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "stroke correction / apprentice indulgence")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Quillmark, how many points did each illuminated page score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Quillmark, how many actions did a scribe take in each session under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Quillmark, what did Amendment No. 2 of 2008 change the score of an illuminated page to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Quillmark, what did Amendment No. 2 of 2008 change the number of actions per session to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Quillmark, what is the penalty for smudging a rival's page or spilling a rival's ink (defacement)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Quillmark, what penalty does trading commissions by prior arrangement incur, beyond losing the gilt reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Quillmark, under the rules in force in 2011, when two scribes finish level on points, what point value is used for each illuminated page to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Quillmark, under the rules in force in 2006, when two scribes finish level on points, what point value is used for each illuminated page to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Quillmark, what is the current rule letting a scribe correct a misdrawn stroke?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Quillmark, was there any rule letting a scribe re-ink a spoiled page without spending an action in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 5 — Lanternfall (festival lantern-launching). §3.1.1 lantern value 4→6→9→7;
# §2.1.1 actions two→three→two+rider; §1.2.2 wick reserve 8→10; §2.1.3→§2.1.4 lineage.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
LANTERNFALL = {
    "id": "lanternfall", "title": "Official Rules of Lanternfall (festival lantern-launching)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Sky and Launcher", None),
        ("1.1", "section", "1", "The Sky", None),
        ("1.1.1", "article", "1.1", "sky-lane layout",
         "The night sky is divided into nine lanes rising in three altitude tiers. The highest "
         "tier may be reached only when the festival wind stands calm."),
        ("1.1.2", "article", "1.1", "wind track",
         "The wind advances along a track of six gusts from calm to gale. Each gust pushes every "
         "drifting lantern one lane sideways, and a lantern caught in a gale is extinguished."),
        ("1.2", "section", "1", "The Launcher", None),
        ("1.2.1", "article", "1.2", "flame allowance",
         "Each launcher begins a festival with a flame allowance of twelve embers. One ember is "
         "spent for each tier climbed and each lane claimed, and a launcher out of embers may "
         "drift but may not climb."),
        ("1.2.2", "article", "1.2", "wick reserve",
         "Each launcher holds a reserve of eight spare wicks. A wick is spent to steady a lantern "
         "in a contested lane and is recovered only by landing a full flight."),
        ("2", "chapter", None, "The Launch", None),
        ("2.1", "section", "2", "Climbing", None),
        ("2.1.1", "article", "2.1", "launch actions",
         "On each launch a launcher takes exactly two actions, chosen from climbing a tier, "
         "claiming a lane, or trimming a wick. The same action may not be taken twice in one launch."),
        ("2.1.2", "article", "2.1", "landing",
         "A launcher may land a lantern from any tier as a free action, banking the lane it holds. "
         "A landed launcher may not climb again until the wind has advanced one gust."),
        ("2.1.3", "article", "2.1", "provisional novice ember-grace",
         "As a provisional measure during a launcher's first sanctioned festival, that launcher is "
         "granted two extra embers on each launch. This transitional grace warms the newcomer's hand "
         "and lapses at the close of the debut festival. The extra embers may not be carried between "
         "launches and may never be used to reach the highest tier."),
        ("2.2", "section", "2", "Claiming", None),
        ("2.2.1", "article", "2.2", "claiming a lane",
         "Claiming a lane requires a lantern to rest in it for a full gust and consumes one wick of "
         "the launcher's reserve. A claimed lane is lit for the launcher and may not be re-claimed."),
        ("2.2.2", "article", "2.2", "contested lanes",
         "A lane held by two lanterns on the same gust is contested and lights for neither until one "
         "launcher steadies a wick to hold it. An unsteadied contested lane is darkened at the next gale."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "lantern value",
         "Each lit lane scores four points at the close of the festival, and a lane lit in the highest "
         "tier scores twice its value. Lanes darkened by a gale score nothing."),
        ("3.1.2", "article", "3.1", "the flight bonus",
         "A launcher who lights a lane in every altitude tier in a single launch earns a flight bonus "
         "of four points. The bonus is granted once per festival and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two launchers are level on points at the close of the festival, the tie is broken in "
         "favour of the launcher whose lit lanes carry the greater total value, each lane valued as "
         "defined in section 3.1.1. A launcher holding more wicks wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "smothering penalty",
         "Claiming a lane already darkened, or climbing past the wind-permitted tier, is a smothering "
         "violation, penalised by the loss of the launcher's two highest-scoring lit lanes. A violation "
         "discovered after the festival is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "dousing sanction",
         "Snuffing a rival's lantern or cutting a rival's wick is dousing, sanctioned as for a smothering "
         "violation under section 3.2.1, applied to the launch in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the lanes by prior arrangement between launchers is collusion, sanctioned as for a "
         "smothering violation under section 3.2.1 and, in addition, the forfeiture of the colluding "
         "launchers' wick reserve for the remainder of the festival."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each lit lane scores six points at the close of the festival, and a lane lit in the highest "
             "tier scores twice its value. Lanes darkened by a gale score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each lit lane scores nine points at the close of the festival, and a lane lit in the highest "
             "tier scores twice its value. A lane lit while the wind is rising scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each launch a launcher takes exactly three actions, chosen from climbing a tier, claiming a "
             "lane, or trimming a wick. No more than two of the three actions may be spent claiming lanes.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each lit lane scores seven points at the close of the festival, and a lane lit in the highest "
             "tier scores twice its value. Lanes darkened by a gale score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "drift correction",
             "A launcher may correct a single misjudged landing in a launch before the wind next gusts, provided "
             "it does not re-enter the highest tier. Unlike the former novice grace, this correction is available "
             "to every launcher, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each launcher holds a reserve of ten spare wicks. A wick is spent to steady a lantern in a "
             "contested lane and is recovered only by landing a full flight."),
            ("REPLACE_TEXT", "2.1.1",
             "On each launch a launcher takes exactly two actions, chosen from climbing a tier, claiming a lane, "
             "or trimming a wick, and may not repeat an action; a launcher with no embers forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a smothering violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a smothering violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each lane valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "drift correction / novice ember-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Lanternfall, how many points did each lit lane score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Lanternfall, how many actions did a launcher take on each launch under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Lanternfall, what did Amendment No. 2 of 2010 change the score of a lit lane to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Lanternfall, what did Amendment No. 2 of 2010 change the number of actions per launch to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Lanternfall, what is the penalty for snuffing a rival's lantern or cutting a rival's wick (dousing)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Lanternfall, what penalty does dividing the lanes by prior arrangement incur, beyond losing the wick reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Lanternfall, under the rules in force in 2013, when two launchers finish level on points, what point value is used for each lit lane to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Lanternfall, under the rules in force in 2008, when two launchers finish level on points, what point value is used for each lit lane to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Lanternfall, what is the current rule letting a launcher correct a misjudged landing?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Lanternfall, was there any rule granting a launcher extra embers on a launch in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 6 — Cogfair (clockwork automaton exhibition). §3.1.1 automaton value 5→8→11→9.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
COGFAIR = {
    "id": "cogfair", "title": "Official Rules of Cogfair (clockwork automaton exhibition)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Bench and Stock", None),
        ("1.1", "section", "1", "The Bench", None),
        ("1.1.1", "article", "1.1", "bench layout",
         "Each artificer works a bench of five posts: the lathe, the mainspring vice, the gear rack, "
         "the escapement jig, and the exhibition stand. Only one post may be worked per action."),
        ("1.1.2", "article", "1.1", "tension gauge",
         "Mainspring tension is read from one to ten on the vice gauge. Tension rises by two when the "
         "vice is wound and falls by one at the close of each round. An automaton begun above tension "
         "seven earns a precision mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening parts",
         "Each artificer begins with six brass cogs, two steel springs, and one jewel bearing. Parts are "
         "consumed when an automaton is assembled and are not replenished except by completing an exhibit."),
        ("1.2.2", "article", "1.2", "assistant tokens",
         "Each artificer holds a reserve of four assistant tokens. A token is spent to take a second action "
         "in a round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Working the Bench", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round an artificer takes exactly two actions, drawn from working a post, assembling an "
         "automaton, or trading at the fair. The same post may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the fair",
         "An artificer may trade at the fair once per round, exchanging two parts of one kind for one part of "
         "another. The fair is closed during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice winding-grace",
         "As a provisional measure during an artificer's first sanctioned exhibition, that artificer may rewind "
         "the mainspring once per round without spending an action. This transitional grace offsets inexperience "
         "and lapses at the close of the debut exhibition. The grace may not raise tension above seven and may "
         "never be used in the final round."),
        ("2.2", "section", "2", "Assembly", None),
        ("2.2.1", "article", "2.2", "assembling an automaton",
         "Assembling an automaton requires the mainspring at or above tension five and consumes the parts listed "
         "on the commission. An assembled automaton is placed on the exhibition stand and may not be dismantled."),
        ("2.2.2", "article", "2.2", "exhibit bonus",
         "An artificer who assembles three automatons of the same movement in one exhibition completes an exhibit, "
         "replenishing all spent parts of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "automaton value",
         "Each assembled automaton scores five points at the close of the exhibition, and an automaton assembled "
         "above tension seven scores twice its value. Unassembled commissions score nothing."),
        ("3.1.2", "article", "3.1", "the exhibit award",
         "An artificer who completes an exhibit earns an exhibit award of six points. The award is granted once per "
         "exhibition and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two artificers are level on points at the close of the exhibition, the tie is broken in favour of the "
         "artificer whose assembled automatons carry the greater total value, each automaton valued as defined in "
         "section 3.1.1. An artificer holding more jewel bearings wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "misassembly penalty",
         "Assembling an automaton without the required tension or parts is a misassembly, penalised by the loss of the "
         "artificer's two highest-scoring assembled automatons. A misassembly discovered after judging stands and is "
         "not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Slackening a rival's mainspring or removing a rival's parts is tampering, sanctioned as for a misassembly "
         "under section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between artificers is collusion, sanctioned as for a misassembly under section "
         "3.2.1 and, in addition, the forfeiture of the colluding artificers' assistant tokens for the remainder of "
         "the exhibition."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each assembled automaton scores eight points at the close of the exhibition, and an automaton assembled "
             "above tension seven scores twice its value. Unassembled commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each assembled automaton scores eleven points at the close of the exhibition, and an automaton assembled "
             "above tension seven scores twice its value. An automaton assembled in the final round scores one "
             "additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round an artificer takes exactly three actions, drawn from working a post, assembling an automaton, "
             "or trading at the fair. No more than two of the three actions may be spent working posts.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each assembled automaton scores nine points at the close of the exhibition, and an automaton assembled above "
             "tension seven scores twice its value. Unassembled commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "winding correction",
             "An artificer may correct a single mis-set winding in a round before the next action is taken, provided it "
             "does not raise tension above seven. Unlike the former novice grace, this correction is available to every "
             "artificer, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each artificer holds a reserve of six assistant tokens. A token is spent to take a second action in a round "
             "and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round an artificer takes exactly two actions, drawn from working a post, assembling an automaton, or "
             "trading at the fair, and may not work the same post twice; an artificer at tension ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a misassembly under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a misassembly under section 3.2.1"),
        ("3.1.3", "3.1.1", "each automaton valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "winding correction / novice winding-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Cogfair, how many points did each assembled automaton score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Cogfair, how many actions did an artificer take each round under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Cogfair, what did Amendment No. 2 of 2009 change the score of an assembled automaton to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Cogfair, what did Amendment No. 2 of 2009 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Cogfair, what is the penalty for slackening a rival's mainspring or removing a rival's parts (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Cogfair, what penalty does agreeing to fix commissions incur, beyond losing the assistant tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Cogfair, under the rules in force in 2012, when two artificers finish level on points, what point value is used for each assembled automaton to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Cogfair, under the rules in force in 2007, when two artificers finish level on points, what point value is used for each assembled automaton to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Cogfair, what is the current rule letting an artificer correct a mis-set winding?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Cogfair, was there any rule letting an artificer rewind the mainspring without spending an action in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 7 — Saltreach (salt-caravan trading). §3.1.1 consignment value 3→5→8→6.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
SALTREACH = {
    "id": "saltreach", "title": "Official Rules of Saltreach (salt-caravan trading)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Routes and Caravan", None),
        ("1.1", "section", "1", "The Routes", None),
        ("1.1.1", "article", "1.1", "route map",
         "The trade map links nine oases along three caravan routes. The deep-desert route may be "
         "travelled only when the season stands at cool."),
        ("1.1.2", "article", "1.1", "season track",
         "The season advances along a track of six turns from cool to scorching. Each turn shifts every "
         "caravan one route of permitted travel, and an oasis left unclaimed at scorching runs dry."),
        ("1.2", "section", "1", "The Caravan", None),
        ("1.2.1", "article", "1.2", "water allowance",
         "Each trader begins a season with a water allowance of twelve skins. One skin is spent for each "
         "route crossed and each oasis worked, and a trader out of water must halt, forfeiting any salt "
         "not yet stored."),
        ("1.2.2", "article", "1.2", "coin reserve",
         "Each trader holds a reserve of eight coins. A coin is spent to outbid a rival at a contested oasis "
         "and is recovered only by completing a full consignment."),
        ("2", "chapter", None, "The Journey", None),
        ("2.1", "section", "2", "Travel", None),
        ("2.1.1", "article", "2.1", "travel actions",
         "On each leg a trader takes exactly two actions, chosen from crossing a route, working an oasis, or "
         "paying a coin. The same action may not be taken twice in one leg."),
        ("2.1.2", "article", "2.1", "making camp",
         "A trader may make camp at any oasis as a free action, storing all gathered salt. A trader who makes "
         "camp may not cross a route again until the season has advanced one turn."),
        ("2.1.3", "article", "2.1", "provisional novice water-grace",
         "As a provisional measure during a trader's first sanctioned caravan, that trader is granted two extra "
         "skins of water on each leg. This transitional grace eases the newcomer's thirst and lapses at the close "
         "of the debut caravan. The extra skins may not be carried between legs and may never be used on the "
         "deep-desert route."),
        ("2.2", "section", "2", "Trade", None),
        ("2.2.1", "article", "2.2", "working an oasis",
         "Working an oasis yields one measure of salt for each full skin spent on it, to a maximum of three "
         "measures. An oasis worked to exhaustion runs dry for the remainder of the caravan."),
        ("2.2.2", "article", "2.2", "contested oases",
         "An oasis worked by two traders in the same season turn is contested and yields to neither until one "
         "trader pays a coin to hold it. An unheld contested oasis runs dry at the next scorching turn."),
        ("3", "chapter", None, "Reckoning and Conduct", None),
        ("3.1", "section", "3", "Reckoning", None),
        ("3.1.1", "article", "3.1", "consignment value",
         "Each stored consignment of salt scores three points at the close of the caravan, and a consignment "
         "gathered on the deep-desert route scores twice its value. Salt lost to a halt scores nothing."),
        ("3.1.2", "article", "3.1", "the route bonus",
         "A trader who stores a consignment from every route in a single season earns a route bonus of four "
         "points. The bonus is granted once per caravan and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two traders are level on points at the close of the caravan, the tie is broken in favour of the "
         "trader whose stored consignments carry the greater total value, each consignment valued as defined in "
         "section 3.1.1. A trader holding more coins wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "smuggling penalty",
         "Working an oasis already dry, or crossing past the season-permitted route, is a smuggling violation, "
         "penalised by the loss of the trader's two highest-scoring stored consignments. A violation discovered "
         "after the caravan is reckoned stands and is not penalised."),
        ("3.2.2", "article", "3.2", "raiding sanction",
         "Spoiling a rival's water or stealing a rival's salt is raiding, sanctioned as for a smuggling violation "
         "under section 3.2.1, applied to the leg in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the oases by prior arrangement between traders is collusion, sanctioned as for a smuggling "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding traders' coin reserve "
         "for the remainder of the caravan."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored consignment of salt scores five points at the close of the caravan, and a consignment "
             "gathered on the deep-desert route scores twice its value. Salt lost to a halt scores nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored consignment of salt scores eight points at the close of the caravan, and a consignment "
             "gathered on the deep-desert route scores twice its value. A consignment stored on a cool turn scores "
             "one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each leg a trader takes exactly three actions, chosen from crossing a route, working an oasis, or "
             "paying a coin. No more than two of the three actions may be spent working oases.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored consignment of salt scores six points at the close of the caravan, and a consignment "
             "gathered on the deep-desert route scores twice its value. Salt lost to a halt scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "camp correction",
             "A trader may correct a single mistimed camp in a leg before the season next advances, provided it does "
             "not re-enter the deep-desert route. Unlike the former novice grace, this correction is available to "
             "every trader, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each trader holds a reserve of ten coins. A coin is spent to outbid a rival at a contested oasis and is "
             "recovered only by completing a full consignment."),
            ("REPLACE_TEXT", "2.1.1",
             "On each leg a trader takes exactly two actions, chosen from crossing a route, working an oasis, or paying "
             "a coin, and may not repeat an action; a trader with no water forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a smuggling violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a smuggling violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each consignment valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "camp correction / novice water-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Saltreach, how many points did each stored consignment of salt score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Saltreach, how many actions did a trader take on each leg under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Saltreach, what did Amendment No. 2 of 2011 change the score of a stored consignment to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Saltreach, what did Amendment No. 2 of 2011 change the number of actions per leg to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Saltreach, what is the penalty for spoiling a rival's water or stealing a rival's salt (raiding)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Saltreach, what penalty does dividing the oases by prior arrangement incur, beyond losing the coin reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Saltreach, under the rules in force in 2014, when two traders finish level on points, what point value is used for each stored consignment to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Saltreach, under the rules in force in 2009, when two traders finish level on points, what point value is used for each stored consignment to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Saltreach, what is the current rule letting a trader correct a mistimed camp?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Saltreach, was there any rule granting a trader extra skins of water on a leg in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 8 — Brackenmoot (woodland council of influence). §3.1.1 glade value 4→7→10→8.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
BRACKENMOOT = {
    "id": "brackenmoot", "title": "Official Rules of Brackenmoot (woodland council of influence)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Wood and Council", None),
        ("1.1", "section", "1", "The Wood", None),
        ("1.1.1", "article", "1.1", "glade map",
         "The wood is charted as nine glades grouped in three groves. The heart-grove may be swayed only "
         "when the moot stands in open session."),
        ("1.1.2", "article", "1.1", "season track",
         "The council season advances along a track of six moots from leaf to fall. Each moot shifts every "
         "speaker one grove of permitted sway, and a glade left unswayed at fall reverts to the wild."),
        ("1.2", "section", "1", "The Speaker", None),
        ("1.2.1", "article", "1.2", "voice allowance",
         "Each speaker begins a season with a voice allowance of twelve calls. One call is spent for each "
         "grove entered and each glade swayed, and a speaker out of calls falls silent, forfeiting any glade "
         "not yet held."),
        ("1.2.2", "article", "1.2", "totem reserve",
         "Each speaker holds a reserve of eight totems. A totem is spent to hold a contested glade and is "
         "recovered only by carrying a moot outright."),
        ("2", "chapter", None, "The Moot", None),
        ("2.1", "section", "2", "Sway", None),
        ("2.1.1", "article", "2.1", "moot actions",
         "On each moot a speaker takes exactly two actions, chosen from entering a grove, swaying a glade, or "
         "raising a totem. The same action may not be taken twice in one moot."),
        ("2.1.2", "article", "2.1", "withdrawing",
         "A speaker may withdraw from any grove as a free action, holding the glades already swayed. A speaker "
         "who withdraws may not enter a grove again until the season has advanced one moot."),
        ("2.1.3", "article", "2.1", "provisional newcomer voice-grace",
         "As a provisional measure during a speaker's first sanctioned council, that speaker is granted two extra "
         "calls on each moot. This transitional grace steadies the newcomer's voice and lapses at the close of the "
         "debut council. The extra calls may not be carried between moots and may never be used in the heart-grove."),
        ("2.2", "section", "2", "Holding", None),
        ("2.2.1", "article", "2.2", "swaying a glade",
         "Swaying a glade requires a speaker to hold the floor for a full moot and consumes one totem of the "
         "speaker's reserve. A swayed glade is held by the speaker and may not be re-swayed."),
        ("2.2.2", "article", "2.2", "contested glades",
         "A glade swayed by two speakers in the same moot is contested and is held by neither until one speaker "
         "raises a totem to hold it. An unheld contested glade reverts to the wild at the next fall."),
        ("3", "chapter", None, "Tally and Conduct", None),
        ("3.1", "section", "3", "Tally", None),
        ("3.1.1", "article", "3.1", "glade value",
         "Each held glade scores four points at the close of the council, and a glade held in the heart-grove "
         "scores twice its value. Glades reverted to the wild score nothing."),
        ("3.1.2", "article", "3.1", "the grove bonus",
         "A speaker who holds a glade in every grove in a single moot earns a grove bonus of four points. The "
         "bonus is granted once per council and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two speakers are level on points at the close of the council, the tie is broken in favour of the "
         "speaker whose held glades carry the greater total value, each glade valued as defined in section 3.1.1. "
         "A speaker holding more totems wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "false-sway penalty",
         "Swaying a glade already reverted, or entering past the season-permitted grove, is a false sway, penalised "
         "by the loss of the speaker's two highest-scoring held glades. A false sway discovered after the council is "
         "tallied stands and is not penalised."),
        ("3.2.2", "article", "3.2", "intimidation sanction",
         "Silencing a rival's voice or seizing a rival's totem is intimidation, sanctioned as for a false sway under "
         "section 3.2.1, applied to the moot in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the glades by prior arrangement between speakers is collusion, sanctioned as for a false sway under "
         "section 3.2.1 and, in addition, the forfeiture of the colluding speakers' totem reserve for the remainder of "
         "the council."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each held glade scores seven points at the close of the council, and a glade held in the heart-grove "
             "scores twice its value. Glades reverted to the wild score nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each held glade scores ten points at the close of the council, and a glade held in the heart-grove scores "
             "twice its value. A glade held through a full season scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each moot a speaker takes exactly three actions, chosen from entering a grove, swaying a glade, or "
             "raising a totem. No more than two of the three actions may be spent swaying glades.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each held glade scores eight points at the close of the council, and a glade held in the heart-grove scores "
             "twice its value. Glades reverted to the wild score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "sway correction",
             "A speaker may correct a single mis-cast sway in a moot before the season next advances, provided it does not "
             "enter the heart-grove. Unlike the former newcomer grace, this correction is available to every speaker, not "
             "only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each speaker holds a reserve of ten totems. A totem is spent to hold a contested glade and is recovered only "
             "by carrying a moot outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each moot a speaker takes exactly two actions, chosen from entering a grove, swaying a glade, or raising a "
             "totem, and may not repeat an action; a speaker with no calls forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a false sway under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a false sway under section 3.2.1"),
        ("3.1.3", "3.1.1", "each glade valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "sway correction / newcomer voice-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Brackenmoot, how many points did each held glade score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Brackenmoot, how many actions did a speaker take on each moot under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Brackenmoot, what did Amendment No. 2 of 2008 change the score of a held glade to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Brackenmoot, what did Amendment No. 2 of 2008 change the number of actions per moot to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Brackenmoot, what is the penalty for silencing a rival's voice or seizing a rival's totem (intimidation)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Brackenmoot, what penalty does dividing the glades by prior arrangement incur, beyond losing the totem reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Brackenmoot, under the rules in force in 2011, when two speakers finish level on points, what point value is used for each held glade to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Brackenmoot, under the rules in force in 2006, when two speakers finish level on points, what point value is used for each held glade to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Brackenmoot, what is the current rule letting a speaker correct a mis-cast sway?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Brackenmoot, was there any rule granting a speaker extra calls on a moot in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 9 — Hollowtide (marsh eel-trapping). §3.1.1 catch value 4→6→9→7.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
HOLLOWTIDE = {
    "id": "hollowtide", "title": "Official Rules of Hollowtide (marsh eel-trapping)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Marsh and Trapper", None),
        ("1.1", "section", "1", "The Marsh", None),
        ("1.1.1", "article", "1.1", "marsh layout",
         "The marsh is charted as nine channels grouped in three reaches. The deep reach may be "
         "fished only when the sluice gates stand open."),
        ("1.1.2", "article", "1.1", "tide-gate track",
         "The tide-gates advance along a track of six turns from flood to ebb. Each turn shifts every "
         "trapper one reach of permitted fishing, and a trap left unset at ebb is washed empty."),
        ("1.2", "section", "1", "The Trapper", None),
        ("1.2.1", "article", "1.2", "withy allowance",
         "Each trapper begins a season with a withy allowance of twelve withies. One withy is spent for "
         "each reach entered and each trap set, and a trapper out of withies must moor, forfeiting any "
         "eels not yet creeled."),
        ("1.2.2", "article", "1.2", "stake reserve",
         "Each trapper holds a reserve of eight stakes. A stake is spent to hold a contested channel and "
         "is recovered only by creeling a full catch."),
        ("2", "chapter", None, "The Fishing", None),
        ("2.1", "section", "2", "Setting", None),
        ("2.1.1", "article", "2.1", "setting actions",
         "On each tide a trapper takes exactly two actions, chosen from entering a reach, setting a trap, "
         "or driving a stake. The same action may not be taken twice in one tide."),
        ("2.1.2", "article", "2.1", "creeling",
         "A trapper may creel from any reach as a free action, banking all gathered eels. A trapper who "
         "creels may not enter a reach again until the gates have advanced one turn."),
        ("2.1.3", "article", "2.1", "provisional novice withy-grace",
         "As a provisional measure during a trapper's first sanctioned season, that trapper is granted two "
         "extra withies on each tide. This transitional grace eases the newcomer's hand and lapses at the "
         "close of the debut season. The extra withies may not be carried between tides and may never be "
         "used in the deep reach."),
        ("2.2", "section", "2", "Catch", None),
        ("2.2.1", "article", "2.2", "working a channel",
         "Working a channel yields one eel for each full withy spent on it, to a maximum of three eels. A "
         "channel fished to exhaustion is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested channels",
         "A channel fished by two trappers on the same tide is contested and yields to neither until one "
         "trapper drives a stake to hold it. An unheld contested channel is washed empty at the next ebb."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "catch value",
         "Each creeled eel scores four points at the close of the season, and an eel taken from the deep "
         "reach scores twice its value. Eels lost to a forced mooring score nothing."),
        ("3.1.2", "article", "3.1", "the reach bonus",
         "A trapper who creels an eel from every reach in a single tide earns a reach bonus of four points. "
         "The bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two trappers are level on points at the close of the season, the tie is broken in favour of "
         "the trapper whose creeled eels carry the greater total value, each eel valued as defined in section "
         "3.1.1. A trapper holding more stakes wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "poaching penalty",
         "Working a channel already closed, or entering past the gate-permitted reach, is a poaching violation, "
         "penalised by the loss of the trapper's two highest-scoring creeled eels. A violation discovered after "
         "the season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "fouling sanction",
         "Springing a rival's trap or cutting a rival's withies is fouling, sanctioned as for a poaching violation "
         "under section 3.2.1, applied to the tide in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the channels by prior arrangement between trappers is collusion, sanctioned as for a poaching "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding trappers' stake reserve "
         "for the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each creeled eel scores six points at the close of the season, and an eel taken from the deep reach "
             "scores twice its value. Eels lost to a forced mooring score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each creeled eel scores nine points at the close of the season, and an eel taken from the deep reach "
             "scores twice its value. An eel creeled on a flooding tide scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each tide a trapper takes exactly three actions, chosen from entering a reach, setting a trap, or "
             "driving a stake. No more than two of the three actions may be spent setting traps.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each creeled eel scores seven points at the close of the season, and an eel taken from the deep reach "
             "scores twice its value. Eels lost to a forced mooring score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "mooring correction",
             "A trapper may correct a single mistimed mooring in a tide before the gates next advance, provided it "
             "does not re-enter the deep reach. Unlike the former novice grace, this correction is available to every "
             "trapper, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each trapper holds a reserve of ten stakes. A stake is spent to hold a contested channel and is "
             "recovered only by creeling a full catch."),
            ("REPLACE_TEXT", "2.1.1",
             "On each tide a trapper takes exactly two actions, chosen from entering a reach, setting a trap, or driving "
             "a stake, and may not repeat an action; a trapper with no withies forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a poaching violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a poaching violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each eel valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "mooring correction / novice withy-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Hollowtide, how many points did each creeled eel score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Hollowtide, how many actions did a trapper take on each tide under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Hollowtide, what did Amendment No. 2 of 2010 change the score of a creeled eel to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Hollowtide, what did Amendment No. 2 of 2010 change the number of actions per tide to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Hollowtide, what is the penalty for springing a rival's trap or cutting a rival's withies (fouling)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Hollowtide, what penalty does dividing the channels by prior arrangement incur, beyond losing the stake reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Hollowtide, under the rules in force in 2013, when two trappers finish level on points, what point value is used for each creeled eel to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Hollowtide, under the rules in force in 2008, when two trappers finish level on points, what point value is used for each creeled eel to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Hollowtide, what is the current rule letting a trapper correct a mistimed mooring?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Hollowtide, was there any rule granting a trapper extra withies on a tide in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 10 — Spindlewick (chandler / candlemaking). §3.1.1 taper value 5→8→11→9.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
SPINDLEWICK = {
    "id": "spindlewick", "title": "Official Rules of Spindlewick (chandler's competition)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Workshop and Stock", None),
        ("1.1", "section", "1", "The Workshop", None),
        ("1.1.1", "article", "1.1", "workshop layout",
         "Each chandler works a bench of five stations: the rendering pot, the wick spool, the dipping vat, "
         "the cooling rail, and the display board. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "heat gauge",
         "Vat heat is read from one to ten on the pot gauge. Heat rises by two when the pot is stoked and "
         "falls by one at the close of each round. A taper begun above heat seven earns a clarity mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening tallow",
         "Each chandler begins with six blocks of tallow, two of beeswax, and one of bayberry. Blocks are "
         "consumed when a taper is dipped and are not replenished except by completing a chandlery."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each chandler holds a reserve of four apprentice tokens. A token is spent to take a second action "
         "in a round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Working the Bench", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a chandler takes exactly two actions, drawn from working a station, dipping a taper, "
         "or trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A chandler may trade at the market once per round, exchanging two blocks of one kind for one block of "
         "another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice relight-grace",
         "As a provisional measure during a chandler's first sanctioned competition, that chandler may restoke "
         "the pot once per round without spending an action. This transitional grace offsets inexperience and "
         "lapses at the close of the debut competition. The grace may not raise heat above seven and may never "
         "be used in the final round."),
        ("2.2", "section", "2", "Dipping", None),
        ("2.2.1", "article", "2.2", "dipping a taper",
         "Dipping a taper requires the vat at or above heat five and consumes the blocks named on the commission. "
         "A dipped taper is laid on the cooling rail and may not be redipped."),
        ("2.2.2", "article", "2.2", "chandlery bonus",
         "A chandler who dips three tapers of the same wax in one competition completes a chandlery, replenishing "
         "all spent blocks of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "taper value",
         "Each dipped taper scores five points at the close of the competition, and a taper dipped above heat seven "
         "scores twice its value. Undipped commissions score nothing."),
        ("3.1.2", "article", "3.1", "the chandlery award",
         "A chandler who completes a chandlery earns a chandlery award of six points. The award is granted once per "
         "competition and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two chandlers are level on points at the close of the competition, the tie is broken in favour of the "
         "chandler whose dipped tapers carry the greater total value, each taper valued as defined in section 3.1.1. "
         "A chandler holding more bayberry blocks wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "misdip penalty",
         "Dipping a taper without the required heat or blocks is a misdip, penalised by the loss of the chandler's "
         "two highest-scoring dipped tapers. A misdip discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Chilling a rival's vat or removing a rival's blocks is tampering, sanctioned as for a misdip under section "
         "3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between chandlers is collusion, sanctioned as for a misdip under section 3.2.1 "
         "and, in addition, the forfeiture of the colluding chandlers' apprentice tokens for the remainder of the "
         "competition."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each dipped taper scores eight points at the close of the competition, and a taper dipped above heat "
             "seven scores twice its value. Undipped commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each dipped taper scores eleven points at the close of the competition, and a taper dipped above heat "
             "seven scores twice its value. A taper dipped in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a chandler takes exactly three actions, drawn from working a station, dipping a taper, or "
             "trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each dipped taper scores nine points at the close of the competition, and a taper dipped above heat seven "
             "scores twice its value. Undipped commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "relight correction",
             "A chandler may correct a single mis-set relight in a round before the next action is taken, provided it "
             "does not raise heat above seven. Unlike the former novice grace, this correction is available to every "
             "chandler, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each chandler holds a reserve of six apprentice tokens. A token is spent to take a second action in a round "
             "and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a chandler takes exactly two actions, drawn from working a station, dipping a taper, or trading "
             "at the market, and may not work the same station twice; a chandler at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a misdip under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a misdip under section 3.2.1"),
        ("3.1.3", "3.1.1", "each taper valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "relight correction / novice relight-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Spindlewick, how many points did each dipped taper score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Spindlewick, how many actions did a chandler take each round under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Spindlewick, what did Amendment No. 2 of 2009 change the score of a dipped taper to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Spindlewick, what did Amendment No. 2 of 2009 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Spindlewick, what is the penalty for chilling a rival's vat or removing a rival's blocks (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Spindlewick, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Spindlewick, under the rules in force in 2012, when two chandlers finish level on points, what point value is used for each dipped taper to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Spindlewick, under the rules in force in 2007, when two chandlers finish level on points, what point value is used for each dipped taper to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Spindlewick, what is the current rule letting a chandler correct a mis-set relight?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Spindlewick, was there any rule letting a chandler restoke the pot without spending an action in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 11 — Gravelast (stonemason cairn-building). §3.1.1 course value 3→5→8→6.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
GRAVELAST = {
    "id": "gravelast", "title": "Official Rules of Gravelast (stonemason cairn-building)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Quarry and Mason", None),
        ("1.1", "section", "1", "The Quarry", None),
        ("1.1.1", "article", "1.1", "quarry layout",
         "The quarry is charted as nine beds grouped in three seams. The deep seam may be cut only when the "
         "weather stands dry."),
        ("1.1.2", "article", "1.1", "weather track",
         "The weather advances along a track of six spells from dry to storm. Each spell shifts every mason one "
         "seam of permitted cutting, and a course left unset at storm is toppled."),
        ("1.2", "section", "1", "The Mason", None),
        ("1.2.1", "article", "1.2", "labour allowance",
         "Each mason begins a contest with a labour allowance of twelve spans. One span is spent for each seam "
         "entered and each course laid, and a mason out of spans must rest, forfeiting any stones not yet bonded."),
        ("1.2.2", "article", "1.2", "mortar reserve",
         "Each mason holds a reserve of eight measures of mortar. A measure is spent to claim a contested bed and "
         "is recovered only by topping out a full cairn."),
        ("2", "chapter", None, "The Building", None),
        ("2.1", "section", "2", "Cutting", None),
        ("2.1.1", "article", "2.1", "building actions",
         "On each course a mason takes exactly two actions, chosen from entering a seam, laying a course, or "
         "setting mortar. The same action may not be taken twice in one course."),
        ("2.1.2", "article", "2.1", "topping out",
         "A mason may top out a cairn from any seam as a free action, bonding all laid courses. A mason who tops "
         "out may not enter a seam again until the weather has advanced one spell."),
        ("2.1.3", "article", "2.1", "provisional novice labour-grace",
         "As a provisional measure during a mason's first sanctioned contest, that mason is granted two extra spans "
         "of labour on each course. This transitional grace spares the newcomer's back and lapses at the close of "
         "the debut contest. The extra spans may not be carried between courses and may never be used in the deep seam."),
        ("2.2", "section", "2", "Bonding", None),
        ("2.2.1", "article", "2.2", "laying a course",
         "Laying a course consumes one measure of mortar and bonds one stone for each full span spent on it, to a "
         "maximum of three stones. A bed cut to exhaustion is closed for the remainder of the contest."),
        ("2.2.2", "article", "2.2", "contested beds",
         "A bed cut by two masons in the same weather spell is contested and yields to neither until one mason sets "
         "a measure of mortar to claim it. An unclaimed contested bed is toppled at the next storm."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "course value",
         "Each bonded course scores three points at the close of the contest, and a course built from the deep seam "
         "scores twice its value. Courses toppled by a storm score nothing."),
        ("3.1.2", "article", "3.1", "the seam bonus",
         "A mason who bonds a course from every seam in a single course-round earns a seam bonus of four points. The "
         "bonus is granted once per contest and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two masons are level on points at the close of the contest, the tie is broken in favour of the mason "
         "whose bonded courses carry the greater total value, each course valued as defined in section 3.1.1. A mason "
         "holding more mortar wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "shoddy-work penalty",
         "Laying a course on a closed bed, or cutting past the weather-permitted seam, is shoddy work, penalised by "
         "the loss of the mason's two highest-scoring bonded courses. Shoddy work discovered after the contest is "
         "scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "sabotage sanction",
         "Toppling a rival's course or fouling a rival's mortar is sabotage, sanctioned as for shoddy work under "
         "section 3.2.1, applied to the course-round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the beds by prior arrangement between masons is collusion, sanctioned as for shoddy work under "
         "section 3.2.1 and, in addition, the forfeiture of the colluding masons' mortar reserve for the remainder "
         "of the contest."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bonded course scores five points at the close of the contest, and a course built from the deep seam "
             "scores twice its value. Courses toppled by a storm score nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bonded course scores eight points at the close of the contest, and a course built from the deep seam "
             "scores twice its value. A course bonded on a dry spell scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each course a mason takes exactly three actions, chosen from entering a seam, laying a course, or setting "
             "mortar. No more than two of the three actions may be spent laying courses.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bonded course scores six points at the close of the contest, and a course built from the deep seam "
             "scores twice its value. Courses toppled by a storm score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "topping correction",
             "A mason may correct a single mistimed topping-out in a course-round before the weather next advances, provided "
             "it does not re-enter the deep seam. Unlike the former novice grace, this correction is available to every "
             "mason, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each mason holds a reserve of ten measures of mortar. A measure is spent to claim a contested bed and is "
             "recovered only by topping out a full cairn."),
            ("REPLACE_TEXT", "2.1.1",
             "On each course a mason takes exactly two actions, chosen from entering a seam, laying a course, or setting "
             "mortar, and may not repeat an action; a mason with no spans forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for shoddy work under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for shoddy work under section 3.2.1"),
        ("3.1.3", "3.1.1", "each course valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "topping correction / novice labour-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Gravelast, how many points did each bonded course score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Gravelast, how many actions did a mason take on each course under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Gravelast, what did Amendment No. 2 of 2011 change the score of a bonded course to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Gravelast, what did Amendment No. 2 of 2011 change the number of actions per course to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Gravelast, what is the penalty for toppling a rival's course or fouling a rival's mortar (sabotage)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Gravelast, what penalty does dividing the beds by prior arrangement incur, beyond losing the mortar reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Gravelast, under the rules in force in 2014, when two masons finish level on points, what point value is used for each bonded course to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Gravelast, under the rules in force in 2009, when two masons finish level on points, what point value is used for each bonded course to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Gravelast, what is the current rule letting a mason correct a mistimed topping-out?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Gravelast, was there any rule granting a mason extra spans of labour on a course in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 12 — Mirementh (topiary hedge-maze). §3.1.1 parterre value 4→7→10→8.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
MIREMENTH = {
    "id": "mirementh", "title": "Official Rules of Mirementh (topiary hedge-maze)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Garden and Gardener", None),
        ("1.1", "section", "1", "The Garden", None),
        ("1.1.1", "article", "1.1", "garden layout",
         "The garden is charted as nine parterres grouped in three quarters. The inner quarter may be clipped "
         "only when the season stands at growth."),
        ("1.1.2", "article", "1.1", "season track",
         "The season advances along a track of six turns from bud to frost. Each turn shifts every gardener one "
         "quarter of permitted clipping, and a parterre left untrimmed at frost runs to weed."),
        ("1.2", "section", "1", "The Gardener", None),
        ("1.2.1", "article", "1.2", "vigour allowance",
         "Each gardener begins a season with a vigour allowance of twelve drops of sap. One drop is spent for each "
         "quarter entered and each parterre clipped, and a gardener out of vigour must rest, forfeiting any sprigs "
         "not yet potted."),
        ("1.2.2", "article", "1.2", "sprig reserve",
         "Each gardener holds a reserve of eight cuttings. A cutting is spent to claim a contested parterre and is "
         "recovered only by completing a full topiary."),
        ("2", "chapter", None, "The Clipping", None),
        ("2.1", "section", "2", "Trimming", None),
        ("2.1.1", "article", "2.1", "trimming actions",
         "On each turn a gardener takes exactly two actions, chosen from entering a quarter, clipping a parterre, or "
         "taking a cutting. The same action may not be taken twice in one turn."),
        ("2.1.2", "article", "2.1", "potting",
         "A gardener may pot from any quarter as a free action, banking all clipped sprigs. A gardener who pots may "
         "not enter a quarter again until the season has advanced one turn."),
        ("2.1.3", "article", "2.1", "provisional novice vigour-grace",
         "As a provisional measure during a gardener's first sanctioned season, that gardener is granted two extra "
         "drops of sap on each turn. This transitional grace steadies the newcomer's shears and lapses at the close "
         "of the debut season. The extra drops may not be carried between turns and may never be used in the inner quarter."),
        ("2.2", "section", "2", "Shaping", None),
        ("2.2.1", "article", "2.2", "clipping a parterre",
         "Clipping a parterre consumes one cutting and yields one sprig for each full drop spent on it, to a maximum "
         "of three sprigs. A parterre clipped to the quick is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested parterres",
         "A parterre clipped by two gardeners in the same turn is contested and yields to neither until one gardener "
         "spends a cutting to claim it. An unclaimed contested parterre runs to weed at the next frost."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "parterre value",
         "Each clipped parterre scores four points at the close of the season, and a parterre shaped in the inner "
         "quarter scores twice its value. Parterres run to weed score nothing."),
        ("3.1.2", "article", "3.1", "the quarter bonus",
         "A gardener who clips a parterre in every quarter in a single turn earns a quarter bonus of four points. "
         "The bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two gardeners are level on points at the close of the season, the tie is broken in favour of the "
         "gardener whose clipped parterres carry the greater total value, each parterre valued as defined in section "
         "3.1.1. A gardener holding more cuttings wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "overclipping penalty",
         "Clipping a parterre already run to weed, or entering past the season-permitted quarter, is overclipping, "
         "penalised by the loss of the gardener's two highest-scoring clipped parterres. Overclipping discovered "
         "after the season is judged stands and is not penalised."),
        ("3.2.2", "article", "3.2", "trampling sanction",
         "Trampling a rival's parterre or stealing a rival's cuttings is trampling, sanctioned as for overclipping "
         "under section 3.2.1, applied to the turn in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the parterres by prior arrangement between gardeners is collusion, sanctioned as for overclipping "
         "under section 3.2.1 and, in addition, the forfeiture of the colluding gardeners' sprig reserve for the "
         "remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each clipped parterre scores seven points at the close of the season, and a parterre shaped in the inner "
             "quarter scores twice its value. Parterres run to weed score nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each clipped parterre scores ten points at the close of the season, and a parterre shaped in the inner "
             "quarter scores twice its value. A parterre kept trim through a full season scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each turn a gardener takes exactly three actions, chosen from entering a quarter, clipping a parterre, "
             "or taking a cutting. No more than two of the three actions may be spent clipping parterres.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each clipped parterre scores eight points at the close of the season, and a parterre shaped in the inner "
             "quarter scores twice its value. Parterres run to weed score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "clip correction",
             "A gardener may correct a single miscut clipping in a turn before the season next advances, provided it does "
             "not enter the inner quarter. Unlike the former novice grace, this correction is available to every gardener, "
             "not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each gardener holds a reserve of ten cuttings. A cutting is spent to claim a contested parterre and is "
             "recovered only by completing a full topiary."),
            ("REPLACE_TEXT", "2.1.1",
             "On each turn a gardener takes exactly two actions, chosen from entering a quarter, clipping a parterre, or "
             "taking a cutting, and may not repeat an action; a gardener with no vigour forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for overclipping under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for overclipping under section 3.2.1"),
        ("3.1.3", "3.1.1", "each parterre valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "clip correction / novice vigour-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Mirementh, how many points did each clipped parterre score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Mirementh, how many actions did a gardener take on each turn under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Mirementh, what did Amendment No. 2 of 2008 change the score of a clipped parterre to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Mirementh, what did Amendment No. 2 of 2008 change the number of actions per turn to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Mirementh, what is the penalty for trampling a rival's parterre or stealing a rival's cuttings (trampling)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Mirementh, what penalty does dividing the parterres by prior arrangement incur, beyond losing the sprig reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Mirementh, under the rules in force in 2011, when two gardeners finish level on points, what point value is used for each clipped parterre to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Mirementh, under the rules in force in 2006, when two gardeners finish level on points, what point value is used for each clipped parterre to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Mirementh, what is the current rule letting a gardener correct a miscut clipping?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Mirementh, was there any rule granting a gardener extra drops of sap on a turn in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 13 — Verdance (apiary honey competition). §3.1.1 comb value 4→6→9→7.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
VERDANCE = {
    "id": "verdance", "title": "Official Rules of Verdance (apiary honey competition)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Meadow and Keeper", None),
        ("1.1", "section", "1", "The Meadow", None),
        ("1.1.1", "article", "1.1", "meadow layout",
         "The meadow is charted as nine plots grouped in three pastures. The high pasture may be "
         "foraged only when the weather stands fair."),
        ("1.1.2", "article", "1.1", "bloom track",
         "The bloom advances along a track of six weeks from first flower to wilt. Each week shifts "
         "every keeper one pasture of permitted foraging, and a hive left unsupered at wilt is robbed empty."),
        ("1.2", "section", "1", "The Keeper", None),
        ("1.2.1", "article", "1.2", "smoke allowance",
         "Each keeper begins a season with a smoke allowance of twelve puffs. One puff is spent for each "
         "pasture entered and each hive worked, and a keeper out of smoke must withdraw, forfeiting any combs "
         "not yet drawn."),
        ("1.2.2", "article", "1.2", "frame reserve",
         "Each keeper holds a reserve of eight spare frames. A frame is spent to hold a contested plot and is "
         "recovered only by drawing a full harvest."),
        ("2", "chapter", None, "The Foraging", None),
        ("2.1", "section", "2", "Tending", None),
        ("2.1.1", "article", "2.1", "tending actions",
         "On each week a keeper takes exactly two actions, chosen from entering a pasture, working a hive, or "
         "setting a frame. The same action may not be taken twice in one week."),
        ("2.1.2", "article", "2.1", "drawing off",
         "A keeper may draw off from any pasture as a free action, banking all gathered combs. A keeper who "
         "draws off may not enter a pasture again until the bloom has advanced one week."),
        ("2.1.3", "article", "2.1", "provisional novice smoke-grace",
         "As a provisional measure during a keeper's first sanctioned season, that keeper is granted two extra "
         "puffs of smoke on each week. This transitional grace eases the newcomer's nerves and lapses at the "
         "close of the debut season. The extra puffs may not be carried between weeks and may never be used in "
         "the high pasture."),
        ("2.2", "section", "2", "Harvest", None),
        ("2.2.1", "article", "2.2", "working a hive",
         "Working a hive yields one comb for each full puff spent on it, to a maximum of three combs. A hive "
         "worked to exhaustion is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested plots",
         "A plot foraged by two keepers in the same week is contested and yields to neither until one keeper "
         "sets a frame to hold it. An unheld contested plot is robbed empty at the next wilt."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "comb value",
         "Each drawn comb scores four points at the close of the season, and a comb taken from the high pasture "
         "scores twice its value. Combs lost to a forced withdrawal score nothing."),
        ("3.1.2", "article", "3.1", "the pasture bonus",
         "A keeper who draws a comb from every pasture in a single week earns a pasture bonus of four points. "
         "The bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two keepers are level on points at the close of the season, the tie is broken in favour of the "
         "keeper whose drawn combs carry the greater total value, each comb valued as defined in section 3.1.1. "
         "A keeper holding more frames wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "robbing penalty",
         "Working a hive already closed, or entering past the bloom-permitted pasture, is a robbing violation, "
         "penalised by the loss of the keeper's two highest-scoring drawn combs. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "swarming sanction",
         "Loosing a swarm on a rival's hive or stealing a rival's frames is a swarming offence, sanctioned as for "
         "a robbing violation under section 3.2.1, applied to the week in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the plots by prior arrangement between keepers is collusion, sanctioned as for a robbing violation "
         "under section 3.2.1 and, in addition, the forfeiture of the colluding keepers' frame reserve for the "
         "remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each drawn comb scores six points at the close of the season, and a comb taken from the high pasture "
             "scores twice its value. Combs lost to a forced withdrawal score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each drawn comb scores nine points at the close of the season, and a comb taken from the high pasture "
             "scores twice its value. A comb drawn during the first bloom scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a keeper takes exactly three actions, chosen from entering a pasture, working a hive, or "
             "setting a frame. No more than two of the three actions may be spent working hives.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each drawn comb scores seven points at the close of the season, and a comb taken from the high pasture "
             "scores twice its value. Combs lost to a forced withdrawal score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "withdrawal correction",
             "A keeper may correct a single mistimed withdrawal in a week before the bloom next advances, provided it "
             "does not re-enter the high pasture. Unlike the former novice grace, this correction is available to every "
             "keeper, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each keeper holds a reserve of ten spare frames. A frame is spent to hold a contested plot and is "
             "recovered only by drawing a full harvest."),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a keeper takes exactly two actions, chosen from entering a pasture, working a hive, or setting "
             "a frame, and may not repeat an action; a keeper with no smoke forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a robbing violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a robbing violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each comb valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "withdrawal correction / novice smoke-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Verdance, how many points did each drawn comb score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Verdance, how many actions did a keeper take on each week under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Verdance, what did Amendment No. 2 of 2010 change the score of a drawn comb to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Verdance, what did Amendment No. 2 of 2010 change the number of actions per week to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Verdance, what is the penalty for loosing a swarm on a rival's hive or stealing a rival's frames (a swarming offence)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Verdance, what penalty does dividing the plots by prior arrangement incur, beyond losing the frame reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Verdance, under the rules in force in 2013, when two keepers finish level on points, what point value is used for each drawn comb to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Verdance, under the rules in force in 2008, when two keepers finish level on points, what point value is used for each drawn comb to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Verdance, what is the current rule letting a keeper correct a mistimed withdrawal?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Verdance, was there any rule granting a keeper extra puffs of smoke on a week in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 14 — Stormhaul (trawler net-hauling). §3.1.1 haul value 5→8→11→9.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
STORMHAUL = {
    "id": "stormhaul", "title": "Official Rules of Stormhaul (trawler net-hauling)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Grounds and Boat", None),
        ("1.1", "section", "1", "The Grounds", None),
        ("1.1.1", "article", "1.1", "grounds layout",
         "The fishing grounds are charted as nine shoals grouped in three banks. The deep banks may be trawled "
         "only when the sea stands calm."),
        ("1.1.2", "article", "1.1", "swell track",
         "The swell advances along a track of six watches from calm to gale. Each watch shifts every skipper one "
         "bank of permitted trawling, and a net left unhauled at gale is lost overboard."),
        ("1.2", "section", "1", "The Boat", None),
        ("1.2.1", "article", "1.2", "fuel allowance",
         "Each skipper begins a voyage with a fuel allowance of twelve drums. One drum is spent for each bank "
         "entered and each shoal trawled, and a skipper out of fuel must drift, forfeiting any fish not yet holded."),
        ("1.2.2", "article", "1.2", "net reserve",
         "Each skipper holds a reserve of eight spare nets. A net is spent to hold a contested shoal and is "
         "recovered only by landing a full hold."),
        ("2", "chapter", None, "The Voyage", None),
        ("2.1", "section", "2", "Trawling", None),
        ("2.1.1", "article", "2.1", "trawling actions",
         "On each watch a skipper takes exactly two actions, chosen from entering a bank, trawling a shoal, or "
         "shooting a net. The same action may not be taken twice in one watch."),
        ("2.1.2", "article", "2.1", "making port",
         "A skipper may make port from any bank as a free action, landing all holded fish. A skipper who makes "
         "port may not enter a bank again until the swell has advanced one watch."),
        ("2.1.3", "article", "2.1", "provisional novice fuel-grace",
         "As a provisional measure during a skipper's first sanctioned voyage, that skipper is granted two extra "
         "drums of fuel on each watch. This transitional grace eases the newcomer's first season and lapses at the "
         "close of the debut voyage. The extra drums may not be carried between watches and may never be used in "
         "the deep banks."),
        ("2.2", "section", "2", "Catch", None),
        ("2.2.1", "article", "2.2", "trawling a shoal",
         "Trawling a shoal yields one hold of fish for each full drum spent on it, to a maximum of three holds. A "
         "shoal trawled to exhaustion is closed for the remainder of the voyage."),
        ("2.2.2", "article", "2.2", "contested shoals",
         "A shoal trawled by two skippers in the same watch is contested and yields to neither until one skipper "
         "shoots a net to hold it. An unheld contested shoal is scattered at the next gale."),
        ("3", "chapter", None, "Reckoning and Conduct", None),
        ("3.1", "section", "3", "Reckoning", None),
        ("3.1.1", "article", "3.1", "haul value",
         "Each landed hold scores five points at the close of the voyage, and a hold taken from the deep banks "
         "scores twice its value. Fish lost to a forced drift score nothing."),
        ("3.1.2", "article", "3.1", "the bank bonus",
         "A skipper who lands a hold from every bank in a single watch earns a bank bonus of four points. The "
         "bonus is granted once per voyage and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two skippers are level on points at the close of the voyage, the tie is broken in favour of the "
         "skipper whose landed holds carry the greater total value, each hold valued as defined in section 3.1.1. "
         "A skipper holding more nets wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "overfishing penalty",
         "Trawling a shoal already closed, or entering past the swell-permitted bank, is an overfishing violation, "
         "penalised by the loss of the skipper's two highest-scoring landed holds. A violation discovered after the "
         "voyage is reckoned stands and is not penalised."),
        ("3.2.2", "article", "3.2", "ramming sanction",
         "Ramming a rival's boat or cutting a rival's nets is ramming, sanctioned as for an overfishing violation "
         "under section 3.2.1, applied to the watch in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the shoals by prior arrangement between skippers is collusion, sanctioned as for an overfishing "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding skippers' net reserve for "
         "the remainder of the voyage."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each landed hold scores eight points at the close of the voyage, and a hold taken from the deep banks "
             "scores twice its value. Fish lost to a forced drift score nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each landed hold scores eleven points at the close of the voyage, and a hold taken from the deep banks "
             "scores twice its value. A hold landed on a calm watch scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a skipper takes exactly three actions, chosen from entering a bank, trawling a shoal, or "
             "shooting a net. No more than two of the three actions may be spent trawling shoals.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each landed hold scores nine points at the close of the voyage, and a hold taken from the deep banks "
             "scores twice its value. Fish lost to a forced drift score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "port correction",
             "A skipper may correct a single mistimed making-port in a watch before the swell next advances, provided "
             "it does not re-enter the deep banks. Unlike the former novice grace, this correction is available to "
             "every skipper, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each skipper holds a reserve of ten spare nets. A net is spent to hold a contested shoal and is "
             "recovered only by landing a full hold."),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a skipper takes exactly two actions, chosen from entering a bank, trawling a shoal, or "
             "shooting a net, and may not repeat an action; a skipper with no fuel forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for an overfishing violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for an overfishing violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each hold valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "port correction / novice fuel-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Stormhaul, how many points did each landed hold score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Stormhaul, how many actions did a skipper take on each watch under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Stormhaul, what did Amendment No. 2 of 2009 change the score of a landed hold to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Stormhaul, what did Amendment No. 2 of 2009 change the number of actions per watch to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Stormhaul, what is the penalty for ramming a rival's boat or cutting a rival's nets (ramming)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Stormhaul, what penalty does dividing the shoals by prior arrangement incur, beyond losing the net reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Stormhaul, under the rules in force in 2012, when two skippers finish level on points, what point value is used for each landed hold to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Stormhaul, under the rules in force in 2007, when two skippers finish level on points, what point value is used for each landed hold to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Stormhaul, what is the current rule letting a skipper correct a mistimed making-port?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Stormhaul, was there any rule granting a skipper extra drums of fuel on a watch in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 15 — Glasswend (glassblowing competition). §3.1.1 vessel value 3→5→8→6.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
GLASSWEND = {
    "id": "glasswend", "title": "Official Rules of Glasswend (glassblowing competition)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Hotshop and Stock", None),
        ("1.1", "section", "1", "The Hotshop", None),
        ("1.1.1", "article", "1.1", "hotshop layout",
         "Each glassblower works a hotshop of five stations: the furnace, the gather punty, the blowing bench, "
         "the annealing oven, and the display shelf. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "heat gauge",
         "Furnace heat is read from one to ten on the glory-hole gauge. Heat rises by two when the furnace is "
         "stoked and falls by one at the close of each round. A vessel begun above heat seven earns a clarity mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening batch",
         "Each glassblower begins with six gathers of clear, two of cobalt, and one of gold-ruby. Gathers are "
         "consumed when a vessel is blown and are not replenished except by completing a service."),
        ("1.2.2", "article", "1.2", "assistant tokens",
         "Each glassblower holds a reserve of four assistant tokens. A token is spent to take a second action in "
         "a round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Working the Glass", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a glassblower takes exactly two actions, drawn from working a station, blowing a vessel, "
         "or trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A glassblower may trade at the market once per round, exchanging two gathers of one kind for one gather "
         "of another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice reheat-grace",
         "As a provisional measure during a glassblower's first sanctioned competition, that glassblower may reheat "
         "at the glory hole once per round without spending an action. This transitional grace offsets inexperience "
         "and lapses at the close of the debut competition. The grace may not raise heat above seven and may never "
         "be used in the final round."),
        ("2.2", "section", "2", "Blowing", None),
        ("2.2.1", "article", "2.2", "blowing a vessel",
         "Blowing a vessel requires the furnace at or above heat five and consumes the gathers named on the "
         "commission. A blown vessel is set in the annealing oven and may not be reblown."),
        ("2.2.2", "article", "2.2", "service bonus",
         "A glassblower who blows three vessels of the same colour in one competition completes a service, "
         "replenishing all spent gathers of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "vessel value",
         "Each blown vessel scores three points at the close of the competition, and a vessel blown above heat seven "
         "scores twice its value. Unblown commissions score nothing."),
        ("3.1.2", "article", "3.1", "the service award",
         "A glassblower who completes a service earns a service award of six points. The award is granted once per "
         "competition and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two glassblowers are level on points at the close of the competition, the tie is broken in favour of "
         "the glassblower whose blown vessels carry the greater total value, each vessel valued as defined in section "
         "3.1.1. A glassblower holding more gold-ruby gathers wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "misblow penalty",
         "Blowing a vessel without the required heat or gathers is a misblow, penalised by the loss of the "
         "glassblower's two highest-scoring blown vessels. A misblow discovered after judging stands and is not "
         "penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Chilling a rival's furnace or removing a rival's gathers is tampering, sanctioned as for a misblow under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between glassblowers is collusion, sanctioned as for a misblow under section "
         "3.2.1 and, in addition, the forfeiture of the colluding glassblowers' assistant tokens for the remainder "
         "of the competition."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each blown vessel scores five points at the close of the competition, and a vessel blown above heat "
             "seven scores twice its value. Unblown commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each blown vessel scores eight points at the close of the competition, and a vessel blown above heat "
             "seven scores twice its value. A vessel blown in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a glassblower takes exactly three actions, drawn from working a station, blowing a vessel, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each blown vessel scores six points at the close of the competition, and a vessel blown above heat seven "
             "scores twice its value. Unblown commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "reheat correction",
             "A glassblower may correct a single mis-set reheat in a round before the next action is taken, provided it "
             "does not raise heat above seven. Unlike the former novice grace, this correction is available to every "
             "glassblower, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each glassblower holds a reserve of six assistant tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a glassblower takes exactly two actions, drawn from working a station, blowing a vessel, or "
             "trading at the market, and may not work the same station twice; a glassblower at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a misblow under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a misblow under section 3.2.1"),
        ("3.1.3", "3.1.1", "each vessel valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "reheat correction / novice reheat-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Glasswend, how many points did each blown vessel score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Glasswend, how many actions did a glassblower take each round under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Glasswend, what did Amendment No. 2 of 2011 change the score of a blown vessel to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Glasswend, what did Amendment No. 2 of 2011 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Glasswend, what is the penalty for chilling a rival's furnace or removing a rival's gathers (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Glasswend, what penalty does agreeing to fix commissions incur, beyond losing the assistant tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Glasswend, under the rules in force in 2014, when two glassblowers finish level on points, what point value is used for each blown vessel to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Glasswend, under the rules in force in 2009, when two glassblowers finish level on points, what point value is used for each blown vessel to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Glasswend, what is the current rule letting a glassblower correct a mis-set reheat?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Glasswend, was there any rule letting a glassblower reheat at the glory hole without spending an action in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 16 — Frostmere (ice-harvesting). §3.1.1 block value 4→7→10→8.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
FROSTMERE = {
    "id": "frostmere", "title": "Official Rules of Frostmere (ice-harvesting)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Lake and Cutter", None),
        ("1.1", "section", "1", "The Lake", None),
        ("1.1.1", "article", "1.1", "lake layout",
         "The frozen lake is charted as nine fields grouped in three reaches. The deep reach may be cut only when "
         "the cold stands hard."),
        ("1.1.2", "article", "1.1", "thaw track",
         "The thaw advances along a track of six days from hard freeze to melt. Each day shifts every cutter one "
         "reach of permitted cutting, and a block left unsledded at melt cracks to slush."),
        ("1.2", "section", "1", "The Cutter", None),
        ("1.2.1", "article", "1.2", "labour allowance",
         "Each cutter begins a season with a labour allowance of twelve hours. One hour is spent for each reach "
         "entered and each field cut, and a cutter out of hours must rest, forfeiting any blocks not yet stored."),
        ("1.2.2", "article", "1.2", "sled reserve",
         "Each cutter holds a reserve of eight sleds. A sled is spent to hold a contested field and is recovered "
         "only by filling a full icehouse."),
        ("2", "chapter", None, "The Harvest", None),
        ("2.1", "section", "2", "Cutting", None),
        ("2.1.1", "article", "2.1", "cutting actions",
         "On each day a cutter takes exactly two actions, chosen from entering a reach, cutting a field, or hitching "
         "a sled. The same action may not be taken twice in one day."),
        ("2.1.2", "article", "2.1", "stowing",
         "A cutter may stow from any reach as a free action, banking all cut blocks. A cutter who stows may not enter "
         "a reach again until the thaw has advanced one day."),
        ("2.1.3", "article", "2.1", "provisional novice labour-grace",
         "As a provisional measure during a cutter's first sanctioned season, that cutter is granted two extra hours "
         "of labour on each day. This transitional grace spares the newcomer's strength and lapses at the close of the "
         "debut season. The extra hours may not be carried between days and may never be used in the deep reach."),
        ("2.2", "section", "2", "Storing", None),
        ("2.2.1", "article", "2.2", "cutting a field",
         "Cutting a field yields one block for each full hour spent on it, to a maximum of three blocks. A field cut "
         "to open water is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested fields",
         "A field cut by two cutters on the same day is contested and yields to neither until one cutter hitches a "
         "sled to hold it. An unheld contested field cracks to slush at the next melt."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "block value",
         "Each stored block scores four points at the close of the season, and a block taken from the deep reach "
         "scores twice its value. Blocks lost to a forced rest score nothing."),
        ("3.1.2", "article", "3.1", "the reach bonus",
         "A cutter who stores a block from every reach in a single day earns a reach bonus of four points. The bonus "
         "is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two cutters are level on points at the close of the season, the tie is broken in favour of the cutter "
         "whose stored blocks carry the greater total value, each block valued as defined in section 3.1.1. A cutter "
         "holding more sleds wins any remaining tie."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "thin-ice penalty",
         "Cutting a field already closed, or entering past the thaw-permitted reach, is thin-ice cutting, penalised by "
         "the loss of the cutter's two highest-scoring stored blocks. Thin-ice cutting discovered after the season is "
         "scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "claim-jumping sanction",
         "Cutting a rival's marked field or seizing a rival's sleds is claim-jumping, sanctioned as for thin-ice cutting "
         "under section 3.2.1, applied to the day in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the fields by prior arrangement between cutters is collusion, sanctioned as for thin-ice cutting under "
         "section 3.2.1 and, in addition, the forfeiture of the colluding cutters' sled reserve for the remainder of the "
         "season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored block scores seven points at the close of the season, and a block taken from the deep reach "
             "scores twice its value. Blocks lost to a forced rest score nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored block scores ten points at the close of the season, and a block taken from the deep reach "
             "scores twice its value. A block stored on a hard-freeze day scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a cutter takes exactly three actions, chosen from entering a reach, cutting a field, or hitching "
             "a sled. No more than two of the three actions may be spent cutting fields.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stored block scores eight points at the close of the season, and a block taken from the deep reach "
             "scores twice its value. Blocks lost to a forced rest score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "stow correction",
             "A cutter may correct a single mistimed stowing in a day before the thaw next advances, provided it does not "
             "re-enter the deep reach. Unlike the former novice grace, this correction is available to every cutter, not "
             "only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each cutter holds a reserve of ten sleds. A sled is spent to hold a contested field and is recovered only by "
             "filling a full icehouse."),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a cutter takes exactly two actions, chosen from entering a reach, cutting a field, or hitching a "
             "sled, and may not repeat an action; a cutter with no hours forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for thin-ice cutting under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for thin-ice cutting under section 3.2.1"),
        ("3.1.3", "3.1.1", "each block valued as defined in section 3.1.1"),
    ],
    "lineage": [("2.1.3", "2.1.4", "stow correction / novice labour-grace")],
    "questions": [
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Frostmere, how many points did each stored block score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Frostmere, how many actions did a cutter take on each day under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Frostmere, what did Amendment No. 2 of 2008 change the score of a stored block to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Frostmere, what did Amendment No. 2 of 2008 change the number of actions per day to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Frostmere, what is the penalty for cutting a rival's marked field or seizing a rival's sleds (claim-jumping)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Frostmere, what penalty does dividing the fields by prior arrangement incur, beyond losing the sled reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Frostmere, under the rules in force in 2011, when two cutters finish level on points, what point value is used for each stored block to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Frostmere, under the rules in force in 2006, when two cutters finish level on points, what point value is used for each stored block to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Frostmere, what is the current rule letting a cutter correct a mistimed stowing?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Frostmere, was there any rule granting a cutter extra hours of labour on a day in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 17 — Loomhaven (tapestry-weaving). §3.1.1 bolt value 4→6→9→7. Bench-style.
# Includes the multi-hop chain §3.1.4 -> §3.1.3 -> §3.1.1.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
LOOMHAVEN = {
    "id": "loomhaven", "title": "Official Rules of Loomhaven (tapestry-weaving)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Loom and Stock", None),
        ("1.1", "section", "1", "The Loom", None),
        ("1.1.1", "article", "1.1", "loom layout",
         "Each weaver works a loom of five stations: the warping frame, the shuttle race, the heddle "
         "bank, the dye vat, and the display beam. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "tension gauge",
         "Warp tension is read from one to ten on the beam dial. Tension rises by two when the frame is "
         "wound and falls by one at the close of each round. A bolt begun above tension seven gains a sheen mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening skeins",
         "Each weaver begins with six skeins of wool, two of silk, and one of gold thread. Skeins are "
         "consumed when a bolt is woven and are not replenished except by completing a hanging."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each weaver holds a reserve of four apprentice tokens. A token is spent to take a second action "
         "in a round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Weaving", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a weaver takes exactly two actions, drawn from working a station, weaving a bolt, "
         "or trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A weaver may trade at the market once per round, exchanging two skeins of one kind for one skein "
         "of another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice rethread-grace",
         "As a provisional measure during a weaver's first sanctioned commission, that weaver may rethread "
         "a broken warp once per round without spending an action. This transitional grace forgives early "
         "clumsiness and lapses at the close of the debut commission. The grace may not raise tension above "
         "seven and may never be used in the final round."),
        ("2.2", "section", "2", "Finishing", None),
        ("2.2.1", "article", "2.2", "weaving a bolt",
         "Weaving a bolt requires the warp at or above tension five and consumes the skeins named on the "
         "commission. A woven bolt is hung on the display beam and may not be unpicked."),
        ("2.2.2", "article", "2.2", "hanging bonus",
         "A weaver who weaves three bolts of the same fibre in one commission completes a hanging, "
         "replenishing all spent skeins of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "bolt value",
         "Each woven bolt scores four points at the close of the commission, and a bolt woven above tension "
         "seven scores twice its value. Unwoven commissions score nothing."),
        ("3.1.2", "article", "3.1", "the hanging award",
         "A weaver who completes a hanging earns a hanging award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two weavers are level on points at the close of the commission, the tie is broken in favour of "
         "the weaver whose woven bolts carry the greater total value, each bolt valued as defined in section "
         "3.1.1. A weaver holding more gold thread wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break "
         "value of a single bolt as fixed in section 3.1.3, paid in guild marks. The purse is presented once "
         "and may not be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "false-weave penalty",
         "Weaving a bolt without the required tension or skeins is a false weave, penalised by the loss of the "
         "weaver's two highest-scoring woven bolts. A false weave discovered after judging stands and is not "
         "penalised."),
        ("3.2.2", "article", "3.2", "fraying sanction",
         "Slackening a rival's warp or removing a rival's skeins is fraying, sanctioned as for a false weave "
         "under section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between weavers is collusion, sanctioned as for a false weave under "
         "section 3.2.1 and, in addition, the forfeiture of the colluding weavers' apprentice tokens for the "
         "remainder of the commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each woven bolt scores six points at the close of the commission, and a bolt woven above tension "
             "seven scores twice its value. Unwoven commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each woven bolt scores nine points at the close of the commission, and a bolt woven above tension "
             "seven scores twice its value. A bolt woven in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a weaver takes exactly three actions, drawn from working a station, weaving a bolt, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each woven bolt scores seven points at the close of the commission, and a bolt woven above tension "
             "seven scores twice its value. Unwoven commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "rethread correction",
             "A weaver may correct a single mis-set rethread in a round before the next action is taken, provided "
             "it does not raise tension above seven. Unlike the former novice grace, this correction is available "
             "to every weaver, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each weaver holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a weaver takes exactly two actions, drawn from working a station, weaving a bolt, or "
             "trading at the market, and may not work the same station twice; a weaver at tension ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a false weave under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a false weave under section 3.2.1"),
        ("3.1.3", "3.1.1", "each bolt valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single bolt as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "rethread correction / novice rethread-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2013,
         "query": "In Loomhaven, under the rules in force in 2013, the master's purse to the champion is set at three times what per-bolt point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Loomhaven, how many points did each woven bolt score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Loomhaven, how many actions did a weaver take each round under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Loomhaven, what did Amendment No. 2 of 2010 change the score of a woven bolt to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Loomhaven, what did Amendment No. 2 of 2010 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Loomhaven, what is the penalty for slackening a rival's warp or removing a rival's skeins (fraying)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Loomhaven, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Loomhaven, under the rules in force in 2013, when two weavers finish level on points, what point value is used for each woven bolt to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Loomhaven, under the rules in force in 2008, when two weavers finish level on points, what point value is used for each woven bolt to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Loomhaven, what is the current rule letting a weaver correct a mis-set rethread?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Loomhaven, was there any rule letting a weaver rethread a broken warp without spending an action in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 18 — Quarrowend (gem-cutting). §3.1.1 gem value 5→8→11→9. Bench-style.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
QUARROWEND = {
    "id": "quarrowend", "title": "Official Rules of Quarrowend (lapidary competition)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Workshop and Stock", None),
        ("1.1", "section", "1", "The Workshop", None),
        ("1.1.1", "article", "1.1", "workshop layout",
         "Each lapidary works a bench of five stations: the saw, the grinding lap, the polishing wheel, the "
         "dop station, and the display tray. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "speed gauge",
         "Wheel speed is read from one to ten on the treadle gauge. Speed rises by two when the treadle is "
         "pumped and falls by one at the close of each round. A gem begun above speed seven gains a fire mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening rough",
         "Each lapidary begins with six pieces of quartz rough, two of beryl, and one of corundum. Rough is "
         "consumed when a gem is cut and is not replenished except by completing a parure."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each lapidary holds a reserve of four apprentice tokens. A token is spent to take a second action in "
         "a round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Cutting", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a lapidary takes exactly two actions, drawn from working a station, cutting a gem, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A lapidary may trade at the market once per round, exchanging two pieces of one rough for one piece "
         "of another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice regrind-grace",
         "As a provisional measure during a lapidary's first sanctioned competition, that lapidary may regrind "
         "a botched facet once per round without spending an action. This transitional grace offsets inexperience "
         "and lapses at the close of the debut competition. The grace may not raise speed above seven and may "
         "never be used in the final round."),
        ("2.2", "section", "2", "Faceting", None),
        ("2.2.1", "article", "2.2", "cutting a gem",
         "Cutting a gem requires the wheel at or above speed five and consumes the rough named on the "
         "commission. A cut gem is set on the display tray and may not be recut."),
        ("2.2.2", "article", "2.2", "parure bonus",
         "A lapidary who cuts three gems of the same rough in one competition completes a parure, replenishing "
         "all spent rough of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "gem value",
         "Each cut gem scores five points at the close of the competition, and a gem cut above speed seven "
         "scores twice its value. Uncut commissions score nothing."),
        ("3.1.2", "article", "3.1", "the parure award",
         "A lapidary who completes a parure earns a parure award of six points. The award is granted once per "
         "competition and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two lapidaries are level on points at the close of the competition, the tie is broken in favour "
         "of the lapidary whose cut gems carry the greater total value, each gem valued as defined in section "
         "3.1.1. A lapidary holding more corundum wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a competition's close is three times the tie-break "
         "value of a single gem as fixed in section 3.1.3, paid in guild marks. The purse is presented once and "
         "may not be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "miscut penalty",
         "Cutting a gem without the required speed or rough is a miscut, penalised by the loss of the lapidary's "
         "two highest-scoring cut gems. A miscut discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Slowing a rival's wheel or removing a rival's rough is tampering, sanctioned as for a miscut under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between lapidaries is collusion, sanctioned as for a miscut under section "
         "3.2.1 and, in addition, the forfeiture of the colluding lapidaries' apprentice tokens for the remainder "
         "of the competition."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut gem scores eight points at the close of the competition, and a gem cut above speed seven "
             "scores twice its value. Uncut commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut gem scores eleven points at the close of the competition, and a gem cut above speed seven "
             "scores twice its value. A gem cut in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a lapidary takes exactly three actions, drawn from working a station, cutting a gem, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut gem scores nine points at the close of the competition, and a gem cut above speed seven "
             "scores twice its value. Uncut commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "regrind correction",
             "A lapidary may correct a single mis-set regrind in a round before the next action is taken, provided "
             "it does not raise speed above seven. Unlike the former novice grace, this correction is available to "
             "every lapidary, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each lapidary holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a lapidary takes exactly two actions, drawn from working a station, cutting a gem, or "
             "trading at the market, and may not work the same station twice; a lapidary at speed ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a miscut under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a miscut under section 3.2.1"),
        ("3.1.3", "3.1.1", "each gem valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single gem as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "regrind correction / novice regrind-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2012,
         "query": "In Quarrowend, under the rules in force in 2012, the master's purse to the champion is set at three times what per-gem point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Quarrowend, how many points did each cut gem score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Quarrowend, how many actions did a lapidary take each round under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Quarrowend, what did Amendment No. 2 of 2009 change the score of a cut gem to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Quarrowend, what did Amendment No. 2 of 2009 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Quarrowend, what is the penalty for slowing a rival's wheel or removing a rival's rough (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Quarrowend, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Quarrowend, under the rules in force in 2012, when two lapidaries finish level on points, what point value is used for each cut gem to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Quarrowend, under the rules in force in 2007, when two lapidaries finish level on points, what point value is used for each cut gem to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Quarrowend, what is the current rule letting a lapidary correct a mis-set regrind?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Quarrowend, was there any rule letting a lapidary regrind a botched facet without spending an action in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 19 — Thornmoot (cider-orchard pressing). §3.1.1 barrel value 3→5→8→6. Field-style.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
THORNMOOT = {
    "id": "thornmoot", "title": "Official Rules of Thornmoot (cider-orchard pressing)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Orchard and Presser", None),
        ("1.1", "section", "1", "The Orchard", None),
        ("1.1.1", "article", "1.1", "orchard layout",
         "The orchard is charted as nine plots grouped in three rows. The old-stock row may be picked only "
         "when the season stands at ripe."),
        ("1.1.2", "article", "1.1", "season track",
         "The season advances along a track of six weeks from blossom to frost. Each week shifts every presser "
         "one row of permitted picking, and a plot left unpicked at frost drops to rot."),
        ("1.2", "section", "1", "The Presser", None),
        ("1.2.1", "article", "1.2", "labour allowance",
         "Each presser begins a season with a labour allowance of twelve hours. One hour is spent for each row "
         "entered and each plot picked, and a presser out of hours must rest, forfeiting any cider not yet casked."),
        ("1.2.2", "article", "1.2", "stave reserve",
         "Each presser holds a reserve of eight spare staves. A stave is spent to hold a contested plot and is "
         "recovered only by casking a full pressing."),
        ("2", "chapter", None, "The Pressing", None),
        ("2.1", "section", "2", "Picking", None),
        ("2.1.1", "article", "2.1", "picking actions",
         "On each week a presser takes exactly two actions, chosen from entering a row, pressing a plot, or "
         "fitting a stave. The same action may not be taken twice in one week."),
        ("2.1.2", "article", "2.1", "casking",
         "A presser may cask from any row as a free action, banking all pressed cider. A presser who casks may "
         "not enter a row again until the season has advanced one week."),
        ("2.1.3", "article", "2.1", "provisional novice labour-grace",
         "As a provisional measure during a presser's first sanctioned season, that presser is granted two extra "
         "hours of labour on each week. This transitional grace spares the newcomer's back and lapses at the close "
         "of the debut season. The extra hours may not be carried between weeks and may never be used in the "
         "old-stock row."),
        ("2.2", "section", "2", "Casking", None),
        ("2.2.1", "article", "2.2", "pressing a plot",
         "Pressing a plot yields one barrel for each full hour spent on it, to a maximum of three barrels. A plot "
         "pressed to exhaustion is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested plots",
         "A plot pressed by two pressers in the same week is contested and yields to neither until one presser "
         "fits a stave to hold it. An unheld contested plot drops to rot at the next frost."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "barrel value",
         "Each casked barrel scores three points at the close of the season, and a barrel pressed from the "
         "old-stock row scores twice its value. Cider lost to a forced rest scores nothing."),
        ("3.1.2", "article", "3.1", "the row bonus",
         "A presser who casks a barrel from every row in a single week earns a row bonus of four points. The "
         "bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two pressers are level on points at the close of the season, the tie is broken in favour of the "
         "presser whose casked barrels carry the greater total value, each barrel valued as defined in section "
         "3.1.1. A presser holding more staves wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the harvest purse",
         "The harvest purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single barrel as fixed in section 3.1.3, paid from the orchard fund. The purse is awarded once and may "
         "not be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "scrumping penalty",
         "Pressing a plot already closed, or entering past the season-permitted row, is a scrumping violation, "
         "penalised by the loss of the presser's two highest-scoring casked barrels. A violation discovered after "
         "the season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "souring sanction",
         "Souring a rival's cider or stealing a rival's staves is souring, sanctioned as for a scrumping violation "
         "under section 3.2.1, applied to the week in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the plots by prior arrangement between pressers is collusion, sanctioned as for a scrumping "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding pressers' stave reserve "
         "for the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked barrel scores five points at the close of the season, and a barrel pressed from the "
             "old-stock row scores twice its value. Cider lost to a forced rest scores nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked barrel scores eight points at the close of the season, and a barrel pressed from the "
             "old-stock row scores twice its value. A barrel casked on a ripe week scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a presser takes exactly three actions, chosen from entering a row, pressing a plot, or "
             "fitting a stave. No more than two of the three actions may be spent pressing plots.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked barrel scores six points at the close of the season, and a barrel pressed from the "
             "old-stock row scores twice its value. Cider lost to a forced rest scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "casking correction",
             "A presser may correct a single mistimed casking in a week before the season next advances, provided "
             "it does not re-enter the old-stock row. Unlike the former novice grace, this correction is available "
             "to every presser, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each presser holds a reserve of ten spare staves. A stave is spent to hold a contested plot and is "
             "recovered only by casking a full pressing."),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a presser takes exactly two actions, chosen from entering a row, pressing a plot, or "
             "fitting a stave, and may not repeat an action; a presser with no hours forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a scrumping violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a scrumping violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each barrel valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single barrel as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "casking correction / novice labour-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2014,
         "query": "In Thornmoot, under the rules in force in 2014, the harvest purse to the champion is set at three times what per-barrel point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Thornmoot, how many points did each casked barrel score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Thornmoot, how many actions did a presser take on each week under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Thornmoot, what did Amendment No. 2 of 2011 change the score of a casked barrel to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Thornmoot, what did Amendment No. 2 of 2011 change the number of actions per week to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Thornmoot, what is the penalty for souring a rival's cider or stealing a rival's staves (souring)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Thornmoot, what penalty does dividing the plots by prior arrangement incur, beyond losing the stave reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Thornmoot, under the rules in force in 2014, when two pressers finish level on points, what point value is used for each casked barrel to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Thornmoot, under the rules in force in 2009, when two pressers finish level on points, what point value is used for each casked barrel to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Thornmoot, what is the current rule letting a presser correct a mistimed casking?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Thornmoot, was there any rule granting a presser extra hours of labour on a week in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 20 — Pitchwell (tar/pitch extraction). §3.1.1 cask value 4→7→10→8. Field-style.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
PITCHWELL = {
    "id": "pitchwell", "title": "Official Rules of Pitchwell (tar-pit working)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Field and Burner", None),
        ("1.1", "section", "1", "The Field", None),
        ("1.1.1", "article", "1.1", "field layout",
         "The tar-field is charted as nine pits grouped in three seeps. The deep seep may be drawn only when "
         "the weather stands dry."),
        ("1.1.2", "article", "1.1", "weather track",
         "The weather advances along a track of six spells from dry to storm. Each spell shifts every burner one "
         "seep of permitted drawing, and a kiln left unfired at storm is doused."),
        ("1.2", "section", "1", "The Burner", None),
        ("1.2.1", "article", "1.2", "fuel allowance",
         "Each burner begins a season with a fuel allowance of twelve loads of cordwood. One load is spent for "
         "each seep entered and each pit drawn, and a burner out of fuel must bank the fire, forfeiting any pitch "
         "not yet casked."),
        ("1.2.2", "article", "1.2", "hoop reserve",
         "Each burner holds a reserve of eight cask hoops. A hoop is spent to hold a contested pit and is "
         "recovered only by casking a full draw."),
        ("2", "chapter", None, "The Burn", None),
        ("2.1", "section", "2", "Drawing", None),
        ("2.1.1", "article", "2.1", "drawing actions",
         "On each spell a burner takes exactly two actions, chosen from entering a seep, drawing a pit, or "
         "setting a hoop. The same action may not be taken twice in one spell."),
        ("2.1.2", "article", "2.1", "banking the fire",
         "A burner may bank the fire from any seep as a free action, storing all drawn pitch. A burner who banks "
         "the fire may not enter a seep again until the weather has advanced one spell."),
        ("2.1.3", "article", "2.1", "provisional novice fuel-grace",
         "As a provisional measure during a burner's first sanctioned season, that burner is granted two extra "
         "loads of cordwood on each spell. This transitional grace eases the newcomer's first season and lapses "
         "at the close of the debut season. The extra loads may not be carried between spells and may never be "
         "used in the deep seep."),
        ("2.2", "section", "2", "Casking", None),
        ("2.2.1", "article", "2.2", "drawing a pit",
         "Drawing a pit yields one cask of pitch for each full load spent on it, to a maximum of three casks. A "
         "pit drawn to exhaustion is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested pits",
         "A pit drawn by two burners in the same spell is contested and yields to neither until one burner sets a "
         "hoop to hold it. An unheld contested pit is doused at the next storm."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "cask value",
         "Each casked draw of pitch scores four points at the close of the season, and a cask drawn from the deep "
         "seep scores twice its value. Pitch lost to a banked fire scores nothing."),
        ("3.1.2", "article", "3.1", "the seep bonus",
         "A burner who casks a draw from every seep in a single spell earns a seep bonus of four points. The bonus "
         "is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two burners are level on points at the close of the season, the tie is broken in favour of the "
         "burner whose casked draws carry the greater total value, each cask valued as defined in section 3.1.1. "
         "A burner holding more hoops wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the field purse",
         "The field purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single cask as fixed in section 3.1.3, paid from the field fund. The purse is awarded once and may not "
         "be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "encroachment penalty",
         "Drawing a pit already closed, or entering past the weather-permitted seep, is an encroachment violation, "
         "penalised by the loss of the burner's two highest-scoring casked draws. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "dousing sanction",
         "Dousing a rival's kiln or stealing a rival's hoops is dousing, sanctioned as for an encroachment violation "
         "under section 3.2.1, applied to the spell in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the pits by prior arrangement between burners is collusion, sanctioned as for an encroachment "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding burners' hoop reserve for "
         "the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked draw of pitch scores seven points at the close of the season, and a cask drawn from the "
             "deep seep scores twice its value. Pitch lost to a banked fire scores nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked draw of pitch scores ten points at the close of the season, and a cask drawn from the "
             "deep seep scores twice its value. A cask drawn on a dry spell scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each spell a burner takes exactly three actions, chosen from entering a seep, drawing a pit, or "
             "setting a hoop. No more than two of the three actions may be spent drawing pits.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each casked draw of pitch scores eight points at the close of the season, and a cask drawn from the "
             "deep seep scores twice its value. Pitch lost to a banked fire scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "banking correction",
             "A burner may correct a single mistimed banking in a spell before the weather next advances, provided "
             "it does not re-enter the deep seep. Unlike the former novice grace, this correction is available to "
             "every burner, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each burner holds a reserve of ten cask hoops. A hoop is spent to hold a contested pit and is "
             "recovered only by casking a full draw."),
            ("REPLACE_TEXT", "2.1.1",
             "On each spell a burner takes exactly two actions, chosen from entering a seep, drawing a pit, or "
             "setting a hoop, and may not repeat an action; a burner with no fuel forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for an encroachment violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for an encroachment violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each cask valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single cask as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "banking correction / novice fuel-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2011,
         "query": "In Pitchwell, under the rules in force in 2011, the field purse to the champion is set at three times what per-cask point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Pitchwell, how many points did each casked draw of pitch score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Pitchwell, how many actions did a burner take on each spell under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Pitchwell, what did Amendment No. 2 of 2008 change the score of a casked draw to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Pitchwell, what did Amendment No. 2 of 2008 change the number of actions per spell to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Pitchwell, what is the penalty for dousing a rival's kiln or stealing a rival's hoops (dousing)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Pitchwell, what penalty does dividing the pits by prior arrangement incur, beyond losing the hoop reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Pitchwell, under the rules in force in 2011, when two burners finish level on points, what point value is used for each casked draw to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Pitchwell, under the rules in force in 2006, when two burners finish level on points, what point value is used for each casked draw to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Pitchwell, what is the current rule letting a burner correct a mistimed banking?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Pitchwell, was there any rule granting a burner extra loads of cordwood on a spell in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 21 — Verdigris (bronze bell-casting). §3.1.1 casting value 4→6→9→7. Bench-style.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
VERDIGRIS = {
    "id": "verdigris", "title": "Official Rules of Verdigris (bronze bell-casting)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Foundry and Stock", None),
        ("1.1", "section", "1", "The Foundry", None),
        ("1.1.1", "article", "1.1", "foundry layout",
         "Each founder works a foundry of five stations: the crucible, the moulding floor, the core oven, the "
         "tuning pit, and the display frame. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "heat gauge",
         "Crucible heat is read from one to ten on the bloom gauge. Heat rises by two when the crucible is "
         "charged and falls by one at the close of each round. A casting begun above heat seven gains a true-tone mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening metal",
         "Each founder begins with six ingots of copper, two of tin, and one of silver. Ingots are consumed when "
         "a bell is cast and are not replenished except by completing a peal."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each founder holds a reserve of four apprentice tokens. A token is spent to take a second action in a "
         "round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Casting", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a founder takes exactly two actions, drawn from working a station, casting a bell, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A founder may trade at the market once per round, exchanging two ingots of one metal for one ingot of "
         "another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice recharge-grace",
         "As a provisional measure during a founder's first sanctioned commission, that founder may recharge the "
         "crucible once per round without spending an action. This transitional grace offsets inexperience and "
         "lapses at the close of the debut commission. The grace may not raise heat above seven and may never be "
         "used in the final round."),
        ("2.2", "section", "2", "Founding", None),
        ("2.2.1", "article", "2.2", "casting a bell",
         "Casting a bell requires the crucible at or above heat five and consumes the ingots named on the "
         "commission. A cast bell is set on the display frame and may not be recast."),
        ("2.2.2", "article", "2.2", "peal bonus",
         "A founder who casts three bells of the same metal in one commission completes a peal, replenishing all "
         "spent ingots of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "casting value",
         "Each cast bell scores four points at the close of the commission, and a bell cast above heat seven "
         "scores twice its value. Uncast commissions score nothing."),
        ("3.1.2", "article", "3.1", "the peal award",
         "A founder who completes a peal earns a peal award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two founders are level on points at the close of the commission, the tie is broken in favour of "
         "the founder whose cast bells carry the greater total value, each bell valued as defined in section "
         "3.1.1. A founder holding more silver wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break value "
         "of a single bell as fixed in section 3.1.3, paid in guild marks. The purse is presented once and may not "
         "be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "miscast penalty",
         "Casting a bell without the required heat or ingots is a miscast, penalised by the loss of the founder's "
         "two highest-scoring cast bells. A miscast discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Cooling a rival's crucible or removing a rival's ingots is tampering, sanctioned as for a miscast under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between founders is collusion, sanctioned as for a miscast under section "
         "3.2.1 and, in addition, the forfeiture of the colluding founders' apprentice tokens for the remainder of "
         "the commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cast bell scores six points at the close of the commission, and a bell cast above heat seven "
             "scores twice its value. Uncast commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cast bell scores nine points at the close of the commission, and a bell cast above heat seven "
             "scores twice its value. A bell cast in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a founder takes exactly three actions, drawn from working a station, casting a bell, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cast bell scores seven points at the close of the commission, and a bell cast above heat seven "
             "scores twice its value. Uncast commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "recharge correction",
             "A founder may correct a single mis-set recharge in a round before the next action is taken, provided "
             "it does not raise heat above seven. Unlike the former novice grace, this correction is available to "
             "every founder, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each founder holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a founder takes exactly two actions, drawn from working a station, casting a bell, or "
             "trading at the market, and may not work the same station twice; a founder at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a miscast under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a miscast under section 3.2.1"),
        ("3.1.3", "3.1.1", "each bell valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single bell as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "recharge correction / novice recharge-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2013,
         "query": "In Verdigris, under the rules in force in 2013, the master's purse to the champion is set at three times what per-bell point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Verdigris, how many points did each cast bell score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Verdigris, how many actions did a founder take each round under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Verdigris, what did Amendment No. 2 of 2010 change the score of a cast bell to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Verdigris, what did Amendment No. 2 of 2010 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Verdigris, what is the penalty for cooling a rival's crucible or removing a rival's ingots (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Verdigris, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Verdigris, under the rules in force in 2013, when two founders finish level on points, what point value is used for each cast bell to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Verdigris, under the rules in force in 2008, when two founders finish level on points, what point value is used for each cast bell to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Verdigris, what is the current rule letting a founder correct a mis-set recharge?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Verdigris, was there any rule letting a founder recharge the crucible without spending an action in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 22 — Hearthmoor (charcoal-burning). §3.1.1 sack value 5→8→11→9. Field-style.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
HEARTHMOOR = {
    "id": "hearthmoor", "title": "Official Rules of Hearthmoor (charcoal-burning)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Wood and Collier", None),
        ("1.1", "section", "1", "The Wood", None),
        ("1.1.1", "article", "1.1", "wood layout",
         "The wood is charted as nine hearths grouped in three coppices. The old coppice may be burned only "
         "when the weather stands still."),
        ("1.1.2", "article", "1.1", "weather track",
         "The weather advances along a track of six watches from still to gale. Each watch shifts every collier "
         "one coppice of permitted burning, and a clamp left unfired at gale is scattered."),
        ("1.2", "section", "1", "The Collier", None),
        ("1.2.1", "article", "1.2", "cordwood allowance",
         "Each collier begins a season with a cordwood allowance of twelve loads. One load is spent for each "
         "coppice entered and each hearth burned, and a collier out of cordwood must damp down, forfeiting any "
         "charcoal not yet sacked."),
        ("1.2.2", "article", "1.2", "turf reserve",
         "Each collier holds a reserve of eight covering turves. A turf is spent to hold a contested hearth and "
         "is recovered only by sacking a full burn."),
        ("2", "chapter", None, "The Burn", None),
        ("2.1", "section", "2", "Firing", None),
        ("2.1.1", "article", "2.1", "firing actions",
         "On each watch a collier takes exactly two actions, chosen from entering a coppice, burning a hearth, "
         "or laying a turf. The same action may not be taken twice in one watch."),
        ("2.1.2", "article", "2.1", "sacking",
         "A collier may sack from any coppice as a free action, banking all burned charcoal. A collier who sacks "
         "may not enter a coppice again until the weather has advanced one watch."),
        ("2.1.3", "article", "2.1", "provisional novice cordwood-grace",
         "As a provisional measure during a collier's first sanctioned season, that collier is granted two extra "
         "loads of cordwood on each watch. This transitional grace eases the newcomer's first season and lapses at "
         "the close of the debut season. The extra loads may not be carried between watches and may never be used "
         "in the old coppice."),
        ("2.2", "section", "2", "Sacking", None),
        ("2.2.1", "article", "2.2", "burning a hearth",
         "Burning a hearth yields one sack of charcoal for each full load spent on it, to a maximum of three "
         "sacks. A hearth burned to ash is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested hearths",
         "A hearth burned by two colliers in the same watch is contested and yields to neither until one collier "
         "lays a turf to hold it. An unheld contested hearth is scattered at the next gale."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "sack value",
         "Each sacked charcoal scores five points at the close of the season, and a sack burned in the old coppice "
         "scores twice its value. Charcoal lost to a forced damping scores nothing."),
        ("3.1.2", "article", "3.1", "the coppice bonus",
         "A collier who sacks charcoal from every coppice in a single watch earns a coppice bonus of four points. "
         "The bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two colliers are level on points at the close of the season, the tie is broken in favour of the "
         "collier whose sacked charcoal carries the greater total value, each sack valued as defined in section "
         "3.1.1. A collier holding more turves wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the moor purse",
         "The moor purse awarded to the champion at a season's close is three times the tie-break value of a single "
         "sack as fixed in section 3.1.3, paid from the moor fund. The purse is awarded once and may not be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "overburning penalty",
         "Burning a hearth already closed, or entering past the weather-permitted coppice, is an overburning "
         "violation, penalised by the loss of the collier's two highest-scoring sacked charcoal. A violation "
         "discovered after the season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "quenching sanction",
         "Quenching a rival's clamp or stealing a rival's turves is quenching, sanctioned as for an overburning "
         "violation under section 3.2.1, applied to the watch in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the hearths by prior arrangement between colliers is collusion, sanctioned as for an overburning "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding colliers' turf reserve for "
         "the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each sacked charcoal scores eight points at the close of the season, and a sack burned in the old "
             "coppice scores twice its value. Charcoal lost to a forced damping scores nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each sacked charcoal scores eleven points at the close of the season, and a sack burned in the old "
             "coppice scores twice its value. A sack burned on a still watch scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a collier takes exactly three actions, chosen from entering a coppice, burning a hearth, "
             "or laying a turf. No more than two of the three actions may be spent burning hearths.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each sacked charcoal scores nine points at the close of the season, and a sack burned in the old "
             "coppice scores twice its value. Charcoal lost to a forced damping scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "damping correction",
             "A collier may correct a single mistimed damping in a watch before the weather next advances, provided "
             "it does not re-enter the old coppice. Unlike the former novice grace, this correction is available to "
             "every collier, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each collier holds a reserve of ten covering turves. A turf is spent to hold a contested hearth and is "
             "recovered only by sacking a full burn."),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a collier takes exactly two actions, chosen from entering a coppice, burning a hearth, or "
             "laying a turf, and may not repeat an action; a collier with no cordwood forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for an overburning violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for an overburning violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each sack valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single sack as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "damping correction / novice cordwood-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2012,
         "query": "In Hearthmoor, under the rules in force in 2012, the moor purse to the champion is set at three times what per-sack point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Hearthmoor, how many points did each sacked charcoal score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Hearthmoor, how many actions did a collier take on each watch under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Hearthmoor, what did Amendment No. 2 of 2009 change the score of a sacked charcoal to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Hearthmoor, what did Amendment No. 2 of 2009 change the number of actions per watch to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Hearthmoor, what is the penalty for quenching a rival's clamp or stealing a rival's turves (quenching)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Hearthmoor, what penalty does dividing the hearths by prior arrangement incur, beyond losing the turf reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Hearthmoor, under the rules in force in 2012, when two colliers finish level on points, what point value is used for each sacked charcoal to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Hearthmoor, under the rules in force in 2007, when two colliers finish level on points, what point value is used for each sacked charcoal to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Hearthmoor, what is the current rule letting a collier correct a mistimed damping?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Hearthmoor, was there any rule granting a collier extra loads of cordwood on a watch in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 23 — Sablewood (woodcarving). §3.1.1 carving value 3→5→8→6. Bench-style.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
SABLEWOOD = {
    "id": "sablewood", "title": "Official Rules of Sablewood (woodcarving)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Bench and Stock", None),
        ("1.1", "section", "1", "The Bench", None),
        ("1.1.1", "article", "1.1", "bench layout",
         "Each carver works a bench of five stations: the saw horse, the gouge rack, the rasp board, the oiling "
         "tray, and the display plinth. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "edge gauge",
         "Tool edge is read from one to ten on the hone gauge. Edge rises by two when the rack is honed and falls "
         "by one at the close of each round. A carving begun above edge seven gains a grain mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening billets",
         "Each carver begins with six billets of lime, two of walnut, and one of boxwood. Billets are consumed "
         "when a carving is cut and are not replenished except by completing a frieze."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each carver holds a reserve of four apprentice tokens. A token is spent to take a second action in a "
         "round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Carving", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a carver takes exactly two actions, drawn from working a station, cutting a carving, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A carver may trade at the market once per round, exchanging two billets of one wood for one billet of "
         "another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice rehone-grace",
         "As a provisional measure during a carver's first sanctioned commission, that carver may rehone a dulled "
         "gouge once per round without spending an action. This transitional grace forgives early clumsiness and "
         "lapses at the close of the debut commission. The grace may not raise edge above seven and may never be "
         "used in the final round."),
        ("2.2", "section", "2", "Finishing", None),
        ("2.2.1", "article", "2.2", "cutting a carving",
         "Cutting a carving requires the edge at or above edge five and consumes the billets named on the "
         "commission. A cut carving is set on the display plinth and may not be recut."),
        ("2.2.2", "article", "2.2", "frieze bonus",
         "A carver who cuts three carvings of the same wood in one commission completes a frieze, replenishing all "
         "spent billets of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "carving value",
         "Each cut carving scores three points at the close of the commission, and a carving cut above edge seven "
         "scores twice its value. Uncut commissions score nothing."),
        ("3.1.2", "article", "3.1", "the frieze award",
         "A carver who completes a frieze earns a frieze award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two carvers are level on points at the close of the commission, the tie is broken in favour of the "
         "carver whose cut carvings carry the greater total value, each carving valued as defined in section 3.1.1. "
         "A carver holding more boxwood wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break value "
         "of a single carving as fixed in section 3.1.3, paid in guild marks. The purse is presented once and may "
         "not be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "miscut penalty",
         "Cutting a carving without the required edge or billets is a miscut, penalised by the loss of the carver's "
         "two highest-scoring cut carvings. A miscut discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Dulling a rival's gouges or removing a rival's billets is tampering, sanctioned as for a miscut under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between carvers is collusion, sanctioned as for a miscut under section 3.2.1 "
         "and, in addition, the forfeiture of the colluding carvers' apprentice tokens for the remainder of the "
         "commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut carving scores five points at the close of the commission, and a carving cut above edge "
             "seven scores twice its value. Uncut commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut carving scores eight points at the close of the commission, and a carving cut above edge "
             "seven scores twice its value. A carving cut in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a carver takes exactly three actions, drawn from working a station, cutting a carving, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut carving scores six points at the close of the commission, and a carving cut above edge seven "
             "scores twice its value. Uncut commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "rehone correction",
             "A carver may correct a single mis-set rehone in a round before the next action is taken, provided it "
             "does not raise edge above seven. Unlike the former novice grace, this correction is available to every "
             "carver, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each carver holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a carver takes exactly two actions, drawn from working a station, cutting a carving, or "
             "trading at the market, and may not work the same station twice; a carver at edge ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a miscut under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a miscut under section 3.2.1"),
        ("3.1.3", "3.1.1", "each carving valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single carving as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "rehone correction / novice rehone-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2014,
         "query": "In Sablewood, under the rules in force in 2014, the master's purse to the champion is set at three times what per-carving point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Sablewood, how many points did each cut carving score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Sablewood, how many actions did a carver take each round under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Sablewood, what did Amendment No. 2 of 2011 change the score of a cut carving to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Sablewood, what did Amendment No. 2 of 2011 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Sablewood, what is the penalty for dulling a rival's gouges or removing a rival's billets (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Sablewood, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Sablewood, under the rules in force in 2014, when two carvers finish level on points, what point value is used for each cut carving to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Sablewood, under the rules in force in 2009, when two carvers finish level on points, what point value is used for each cut carving to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Sablewood, what is the current rule letting a carver correct a mis-set rehone?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Sablewood, was there any rule letting a carver rehone a dulled gouge without spending an action in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 24 — Marrowdeep (ore-mining). §3.1.1 load value 4→7→10→8. Field-style.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
MARROWDEEP = {
    "id": "marrowdeep", "title": "Official Rules of Marrowdeep (ore-mining)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Mine and Miner", None),
        ("1.1", "section", "1", "The Mine", None),
        ("1.1.1", "article", "1.1", "mine layout",
         "The mine is charted as nine drifts grouped in three levels. The deep level may be worked only when the "
         "air stands sweet."),
        ("1.1.2", "article", "1.1", "damp track",
         "The damp advances along a track of six shifts from sweet to foul. Each shift moves every miner one level "
         "of permitted working, and a stope left unhauled at foul floods over."),
        ("1.2", "section", "1", "The Miner", None),
        ("1.2.1", "article", "1.2", "candle allowance",
         "Each miner begins a season with a candle allowance of twelve tallows. One tallow is spent for each "
         "level entered and each drift worked, and a miner out of candles must surface, forfeiting any ore not yet "
         "hauled."),
        ("1.2.2", "article", "1.2", "prop reserve",
         "Each miner holds a reserve of eight pit props. A prop is spent to hold a contested drift and is recovered "
         "only by hauling a full load."),
        ("2", "chapter", None, "The Working", None),
        ("2.1", "section", "2", "Digging", None),
        ("2.1.1", "article", "2.1", "digging actions",
         "On each shift a miner takes exactly two actions, chosen from entering a level, working a drift, or "
         "setting a prop. The same action may not be taken twice in one shift."),
        ("2.1.2", "article", "2.1", "hauling out",
         "A miner may haul out from any level as a free action, banking all worked ore. A miner who hauls out may "
         "not enter a level again until the damp has advanced one shift."),
        ("2.1.3", "article", "2.1", "provisional novice candle-grace",
         "As a provisional measure during a miner's first sanctioned season, that miner is granted two extra "
         "tallows on each shift. This transitional grace eases the newcomer's first season and lapses at the close "
         "of the debut season. The extra tallows may not be carried between shifts and may never be used in the "
         "deep level."),
        ("2.2", "section", "2", "Hauling", None),
        ("2.2.1", "article", "2.2", "working a drift",
         "Working a drift yields one load of ore for each full tallow spent on it, to a maximum of three loads. A "
         "drift worked to exhaustion is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested drifts",
         "A drift worked by two miners in the same shift is contested and yields to neither until one miner sets a "
         "prop to hold it. An unheld contested drift floods over at the next foul shift."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "load value",
         "Each hauled load of ore scores four points at the close of the season, and a load worked in the deep "
         "level scores twice its value. Ore lost to a forced surfacing scores nothing."),
        ("3.1.2", "article", "3.1", "the level bonus",
         "A miner who hauls a load from every level in a single shift earns a level bonus of four points. The "
         "bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two miners are level on points at the close of the season, the tie is broken in favour of the miner "
         "whose hauled loads carry the greater total value, each load valued as defined in section 3.1.1. A miner "
         "holding more props wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the lode purse",
         "The lode purse awarded to the champion at a season's close is three times the tie-break value of a single "
         "load as fixed in section 3.1.3, paid from the mine fund. The purse is awarded once and may not be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "highgrading penalty",
         "Working a drift already closed, or entering past the damp-permitted level, is a highgrading violation, "
         "penalised by the loss of the miner's two highest-scoring hauled loads. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "collapsing sanction",
         "Collapsing a rival's drift or stealing a rival's props is a collapsing offence, sanctioned as for a "
         "highgrading violation under section 3.2.1, applied to the shift in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the drifts by prior arrangement between miners is collusion, sanctioned as for a highgrading "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding miners' prop reserve for "
         "the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each hauled load of ore scores seven points at the close of the season, and a load worked in the deep "
             "level scores twice its value. Ore lost to a forced surfacing scores nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each hauled load of ore scores ten points at the close of the season, and a load worked in the deep "
             "level scores twice its value. A load hauled on a sweet shift scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each shift a miner takes exactly three actions, chosen from entering a level, working a drift, or "
             "setting a prop. No more than two of the three actions may be spent working drifts.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each hauled load of ore scores eight points at the close of the season, and a load worked in the deep "
             "level scores twice its value. Ore lost to a forced surfacing scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "surfacing correction",
             "A miner may correct a single mistimed surfacing in a shift before the damp next advances, provided it "
             "does not re-enter the deep level. Unlike the former novice grace, this correction is available to every "
             "miner, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each miner holds a reserve of ten pit props. A prop is spent to hold a contested drift and is recovered "
             "only by hauling a full load."),
            ("REPLACE_TEXT", "2.1.1",
             "On each shift a miner takes exactly two actions, chosen from entering a level, working a drift, or "
             "setting a prop, and may not repeat an action; a miner with no candles forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a highgrading violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a highgrading violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each load valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single load as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "surfacing correction / novice candle-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2011,
         "query": "In Marrowdeep, under the rules in force in 2011, the lode purse to the champion is set at three times what per-load point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Marrowdeep, how many points did each hauled load of ore score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Marrowdeep, how many actions did a miner take on each shift under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Marrowdeep, what did Amendment No. 2 of 2008 change the score of a hauled load to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Marrowdeep, what did Amendment No. 2 of 2008 change the number of actions per shift to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Marrowdeep, what is the penalty for collapsing a rival's drift or stealing a rival's props (a collapsing offence)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Marrowdeep, what penalty does dividing the drifts by prior arrangement incur, beyond losing the prop reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Marrowdeep, under the rules in force in 2011, when two miners finish level on points, what point value is used for each hauled load to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Marrowdeep, under the rules in force in 2006, when two miners finish level on points, what point value is used for each hauled load to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Marrowdeep, what is the current rule letting a miner correct a mistimed surfacing?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Marrowdeep, was there any rule granting a miner extra tallows on a shift in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 25 — Inkfen (oak-gall ink-making). §3.1.1 flask value 4→6→9→7. Bench-style.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
INKFEN = {
    "id": "inkfen", "title": "Official Rules of Inkfen (oak-gall ink-making)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Workshop and Stock", None),
        ("1.1", "section", "1", "The Workshop", None),
        ("1.1.1", "article", "1.1", "workshop layout",
         "Each inkmaker works a bench of five stations: the steeping tub, the grinding stone, the boiling pan, the "
         "straining frame, and the display shelf. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "heat gauge",
         "Pan heat is read from one to ten on the hearth gauge. Heat rises by two when the pan is stoked and falls "
         "by one at the close of each round. A flask begun above heat seven gains a lustre mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening galls",
         "Each inkmaker begins with six measures of oak galls, two of copperas, and one of gum arabic. Measures "
         "are consumed when a flask is bottled and are not replenished except by completing a service."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each inkmaker holds a reserve of four apprentice tokens. A token is spent to take a second action in a "
         "round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Brewing", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round an inkmaker takes exactly two actions, drawn from working a station, bottling a flask, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "An inkmaker may trade at the market once per round, exchanging two measures of one stock for one measure "
         "of another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice reheat-grace",
         "As a provisional measure during an inkmaker's first sanctioned commission, that inkmaker may restoke the "
         "pan once per round without spending an action. This transitional grace offsets inexperience and lapses at "
         "the close of the debut commission. The grace may not raise heat above seven and may never be used in the "
         "final round."),
        ("2.2", "section", "2", "Bottling", None),
        ("2.2.1", "article", "2.2", "bottling a flask",
         "Bottling a flask requires the pan at or above heat five and consumes the measures named on the "
         "commission. A bottled flask is set on the display shelf and may not be rebottled."),
        ("2.2.2", "article", "2.2", "service bonus",
         "An inkmaker who bottles three flasks of the same recipe in one commission completes a service, "
         "replenishing all spent measures of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "flask value",
         "Each bottled flask scores four points at the close of the commission, and a flask bottled above heat "
         "seven scores twice its value. Unbottled commissions score nothing."),
        ("3.1.2", "article", "3.1", "the service award",
         "An inkmaker who completes a service earns a service award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two inkmakers are level on points at the close of the commission, the tie is broken in favour of "
         "the inkmaker whose bottled flasks carry the greater total value, each flask valued as defined in section "
         "3.1.1. An inkmaker holding more gum arabic wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break value "
         "of a single flask as fixed in section 3.1.3, paid in guild marks. The purse is presented once and may not "
         "be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "misbottle penalty",
         "Bottling a flask without the required heat or measures is a misbottle, penalised by the loss of the "
         "inkmaker's two highest-scoring bottled flasks. A misbottle discovered after judging stands and is not "
         "penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Chilling a rival's pan or removing a rival's measures is tampering, sanctioned as for a misbottle under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between inkmakers is collusion, sanctioned as for a misbottle under section "
         "3.2.1 and, in addition, the forfeiture of the colluding inkmakers' apprentice tokens for the remainder of "
         "the commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bottled flask scores six points at the close of the commission, and a flask bottled above heat "
             "seven scores twice its value. Unbottled commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bottled flask scores nine points at the close of the commission, and a flask bottled above heat "
             "seven scores twice its value. A flask bottled in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round an inkmaker takes exactly three actions, drawn from working a station, bottling a flask, "
             "or trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bottled flask scores seven points at the close of the commission, and a flask bottled above heat "
             "seven scores twice its value. Unbottled commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "restoke correction",
             "An inkmaker may correct a single mis-set restoke in a round before the next action is taken, provided "
             "it does not raise heat above seven. Unlike the former novice grace, this correction is available to "
             "every inkmaker, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each inkmaker holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round an inkmaker takes exactly two actions, drawn from working a station, bottling a flask, or "
             "trading at the market, and may not work the same station twice; an inkmaker at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a misbottle under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a misbottle under section 3.2.1"),
        ("3.1.3", "3.1.1", "each flask valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single flask as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "restoke correction / novice reheat-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2013,
         "query": "In Inkfen, under the rules in force in 2013, the master's purse to the champion is set at three times what per-flask point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Inkfen, how many points did each bottled flask score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Inkfen, how many actions did an inkmaker take each round under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Inkfen, what did Amendment No. 2 of 2010 change the score of a bottled flask to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Inkfen, what did Amendment No. 2 of 2010 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Inkfen, what is the penalty for chilling a rival's pan or removing a rival's measures (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Inkfen, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Inkfen, under the rules in force in 2013, when two inkmakers finish level on points, what point value is used for each bottled flask to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Inkfen, under the rules in force in 2008, when two inkmakers finish level on points, what point value is used for each bottled flask to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Inkfen, what is the current rule letting an inkmaker correct a mis-set restoke?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Inkfen, was there any rule letting an inkmaker restoke the pan without spending an action in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 26 — Reedmarsh (reed-cutting for thatch). §3.1.1 bundle value 5→8→11→9. Field-style.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
REEDMARSH = {
    "id": "reedmarsh", "title": "Official Rules of Reedmarsh (reed-cutting)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Marsh and Cutter", None),
        ("1.1", "section", "1", "The Marsh", None),
        ("1.1.1", "article", "1.1", "marsh layout",
         "The marsh is charted as nine stands grouped in three fens. The deep fen may be cut only when the water "
         "stands low."),
        ("1.1.2", "article", "1.1", "water track",
         "The water advances along a track of six turns from low to flood. Each turn shifts every cutter one fen "
         "of permitted cutting, and a stand left unbundled at flood is swept away."),
        ("1.2", "section", "1", "The Cutter", None),
        ("1.2.1", "article", "1.2", "labour allowance",
         "Each cutter begins a season with a labour allowance of twelve hours. One hour is spent for each fen "
         "entered and each stand cut, and a cutter out of hours must moor, forfeiting any reed not yet bundled."),
        ("1.2.2", "article", "1.2", "withy reserve",
         "Each cutter holds a reserve of eight binding withies. A withy is spent to hold a contested stand and is "
         "recovered only by bundling a full cut."),
        ("2", "chapter", None, "The Cutting", None),
        ("2.1", "section", "2", "Reaping", None),
        ("2.1.1", "article", "2.1", "reaping actions",
         "On each turn a cutter takes exactly two actions, chosen from entering a fen, cutting a stand, or binding "
         "a withy. The same action may not be taken twice in one turn."),
        ("2.1.2", "article", "2.1", "stacking",
         "A cutter may stack from any fen as a free action, banking all bundled reed. A cutter who stacks may not "
         "enter a fen again until the water has advanced one turn."),
        ("2.1.3", "article", "2.1", "provisional novice labour-grace",
         "As a provisional measure during a cutter's first sanctioned season, that cutter is granted two extra "
         "hours of labour on each turn. This transitional grace spares the newcomer's back and lapses at the close "
         "of the debut season. The extra hours may not be carried between turns and may never be used in the deep fen."),
        ("2.2", "section", "2", "Binding", None),
        ("2.2.1", "article", "2.2", "cutting a stand",
         "Cutting a stand yields one bundle of reed for each full hour spent on it, to a maximum of three bundles. "
         "A stand cut to the root is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested stands",
         "A stand cut by two cutters in the same turn is contested and yields to neither until one cutter binds a "
         "withy to hold it. An unheld contested stand is swept away at the next flood."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "bundle value",
         "Each bundled reed scores five points at the close of the season, and a bundle cut from the deep fen "
         "scores twice its value. Reed lost to a forced mooring scores nothing."),
        ("3.1.2", "article", "3.1", "the fen bonus",
         "A cutter who bundles reed from every fen in a single turn earns a fen bonus of four points. The bonus is "
         "granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two cutters are level on points at the close of the season, the tie is broken in favour of the "
         "cutter whose bundled reed carries the greater total value, each bundle valued as defined in section "
         "3.1.1. A cutter holding more withies wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the marsh purse",
         "The marsh purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single bundle as fixed in section 3.1.3, paid from the marsh fund. The purse is awarded once and may not "
         "be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "overcutting penalty",
         "Cutting a stand already closed, or entering past the water-permitted fen, is an overcutting violation, "
         "penalised by the loss of the cutter's two highest-scoring bundled reed. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "flooding sanction",
         "Flooding a rival's stand or stealing a rival's withies is flooding, sanctioned as for an overcutting "
         "violation under section 3.2.1, applied to the turn in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the stands by prior arrangement between cutters is collusion, sanctioned as for an overcutting "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding cutters' withy reserve for "
         "the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bundled reed scores eight points at the close of the season, and a bundle cut from the deep fen "
             "scores twice its value. Reed lost to a forced mooring scores nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bundled reed scores eleven points at the close of the season, and a bundle cut from the deep fen "
             "scores twice its value. A bundle cut on a low turn scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each turn a cutter takes exactly three actions, chosen from entering a fen, cutting a stand, or "
             "binding a withy. No more than two of the three actions may be spent cutting stands.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bundled reed scores nine points at the close of the season, and a bundle cut from the deep fen "
             "scores twice its value. Reed lost to a forced mooring scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "stacking correction",
             "A cutter may correct a single mistimed stacking in a turn before the water next advances, provided it "
             "does not re-enter the deep fen. Unlike the former novice grace, this correction is available to every "
             "cutter, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each cutter holds a reserve of ten binding withies. A withy is spent to hold a contested stand and is "
             "recovered only by bundling a full cut."),
            ("REPLACE_TEXT", "2.1.1",
             "On each turn a cutter takes exactly two actions, chosen from entering a fen, cutting a stand, or "
             "binding a withy, and may not repeat an action; a cutter with no hours forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for an overcutting violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for an overcutting violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each bundle valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single bundle as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "stacking correction / novice labour-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2012,
         "query": "In Reedmarsh, under the rules in force in 2012, the marsh purse to the champion is set at three times what per-bundle point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Reedmarsh, how many points did each bundled reed score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Reedmarsh, how many actions did a cutter take on each turn under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Reedmarsh, what did Amendment No. 2 of 2009 change the score of a bundled reed to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Reedmarsh, what did Amendment No. 2 of 2009 change the number of actions per turn to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Reedmarsh, what is the penalty for flooding a rival's stand or stealing a rival's withies (flooding)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Reedmarsh, what penalty does dividing the stands by prior arrangement incur, beyond losing the withy reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Reedmarsh, under the rules in force in 2012, when two cutters finish level on points, what point value is used for each bundled reed to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Reedmarsh, under the rules in force in 2007, when two cutters finish level on points, what point value is used for each bundled reed to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Reedmarsh, what is the current rule letting a cutter correct a mistimed stacking?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Reedmarsh, was there any rule granting a cutter extra hours of labour on a turn in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 27 — Tallowmere (soap-boiling). §3.1.1 cake value 3→5→8→6. Bench-style.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
TALLOWMERE = {
    "id": "tallowmere", "title": "Official Rules of Tallowmere (soap-boiling)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Boilery and Stock", None),
        ("1.1", "section", "1", "The Boilery", None),
        ("1.1.1", "article", "1.1", "boilery layout",
         "Each boiler works a boilery of five stations: the rendering vat, the lye tub, the boiling copper, the "
         "cooling frame, and the display board. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "heat gauge",
         "Copper heat is read from one to ten on the firebox gauge. Heat rises by two when the firebox is stoked "
         "and falls by one at the close of each round. A cake begun above heat seven gains a clarity mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening fat",
         "Each boiler begins with six firkins of tallow, two of olive oil, and one of laurel oil. Firkins are "
         "consumed when a cake is cut and are not replenished except by completing a batch."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each boiler holds a reserve of four apprentice tokens. A token is spent to take a second action in a "
         "round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Boiling", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a boiler takes exactly two actions, drawn from working a station, cutting a cake, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A boiler may trade at the market once per round, exchanging two firkins of one fat for one firkin of "
         "another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice reboil-grace",
         "As a provisional measure during a boiler's first sanctioned commission, that boiler may restoke the "
         "copper once per round without spending an action. This transitional grace offsets inexperience and "
         "lapses at the close of the debut commission. The grace may not raise heat above seven and may never be "
         "used in the final round."),
        ("2.2", "section", "2", "Cutting", None),
        ("2.2.1", "article", "2.2", "cutting a cake",
         "Cutting a cake requires the copper at or above heat five and consumes the firkins named on the "
         "commission. A cut cake is laid on the cooling frame and may not be recut."),
        ("2.2.2", "article", "2.2", "batch bonus",
         "A boiler who cuts three cakes of the same fat in one commission completes a batch, replenishing all "
         "spent firkins of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "cake value",
         "Each cut cake scores three points at the close of the commission, and a cake cut above heat seven "
         "scores twice its value. Uncut commissions score nothing."),
        ("3.1.2", "article", "3.1", "the batch award",
         "A boiler who completes a batch earns a batch award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two boilers are level on points at the close of the commission, the tie is broken in favour of the "
         "boiler whose cut cakes carry the greater total value, each cake valued as defined in section 3.1.1. A "
         "boiler holding more laurel oil wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break value "
         "of a single cake as fixed in section 3.1.3, paid in guild marks. The purse is presented once and may not "
         "be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "miscook penalty",
         "Cutting a cake without the required heat or firkins is a miscook, penalised by the loss of the boiler's "
         "two highest-scoring cut cakes. A miscook discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Chilling a rival's copper or removing a rival's firkins is tampering, sanctioned as for a miscook under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between boilers is collusion, sanctioned as for a miscook under section "
         "3.2.1 and, in addition, the forfeiture of the colluding boilers' apprentice tokens for the remainder of "
         "the commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut cake scores five points at the close of the commission, and a cake cut above heat seven "
             "scores twice its value. Uncut commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut cake scores eight points at the close of the commission, and a cake cut above heat seven "
             "scores twice its value. A cake cut in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a boiler takes exactly three actions, drawn from working a station, cutting a cake, or "
             "trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each cut cake scores six points at the close of the commission, and a cake cut above heat seven "
             "scores twice its value. Uncut commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "restoke correction",
             "A boiler may correct a single mis-set restoke in a round before the next action is taken, provided it "
             "does not raise heat above seven. Unlike the former novice grace, this correction is available to every "
             "boiler, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each boiler holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a boiler takes exactly two actions, drawn from working a station, cutting a cake, or "
             "trading at the market, and may not work the same station twice; a boiler at heat ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a miscook under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a miscook under section 3.2.1"),
        ("3.1.3", "3.1.1", "each cake valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single cake as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "restoke correction / novice reboil-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2014,
         "query": "In Tallowmere, under the rules in force in 2014, the master's purse to the champion is set at three times what per-cake point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Tallowmere, how many points did each cut cake score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Tallowmere, how many actions did a boiler take each round under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Tallowmere, what did Amendment No. 2 of 2011 change the score of a cut cake to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Tallowmere, what did Amendment No. 2 of 2011 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Tallowmere, what is the penalty for chilling a rival's copper or removing a rival's firkins (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Tallowmere, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Tallowmere, under the rules in force in 2014, when two boilers finish level on points, what point value is used for each cut cake to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Tallowmere, under the rules in force in 2009, when two boilers finish level on points, what point value is used for each cut cake to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Tallowmere, what is the current rule letting a boiler correct a mis-set restoke?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Tallowmere, was there any rule letting a boiler restoke the copper without spending an action in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 28 — Garnetfall (mosaic-laying). §3.1.1 panel value 4→7→10→8. Bench-style.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
GARNETFALL = {
    "id": "garnetfall", "title": "Official Rules of Garnetfall (mosaic-laying)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Studio and Stock", None),
        ("1.1", "section", "1", "The Studio", None),
        ("1.1.1", "article", "1.1", "studio layout",
         "Each setter works a studio of five stations: the cutting bench, the sorting tray, the setting bed, the "
         "grouting trough, and the display easel. Only one station may be worked per action."),
        ("1.1.2", "article", "1.1", "set gauge",
         "Mortar set is read from one to ten on the bed gauge. Set rises by two when the bed is dressed and falls "
         "by one at the close of each round. A panel begun above set seven gains a true-line mark."),
        ("1.2", "section", "1", "Starting Stock", None),
        ("1.2.1", "article", "1.2", "opening tesserae",
         "Each setter begins with six trays of stone tesserae, two of glass, and one of gilt. Trays are consumed "
         "when a panel is laid and are not replenished except by completing a pavement."),
        ("1.2.2", "article", "1.2", "apprentice tokens",
         "Each setter holds a reserve of four apprentice tokens. A token is spent to take a second action in a "
         "round and is recovered only by winning a commission outright."),
        ("2", "chapter", None, "Laying", None),
        ("2.1", "section", "2", "Actions", None),
        ("2.1.1", "article", "2.1", "actions per round",
         "On each round a setter takes exactly two actions, drawn from working a station, laying a panel, or "
         "trading at the market. The same station may not be worked twice in one round."),
        ("2.1.2", "article", "2.1", "the market",
         "A setter may trade at the market once per round, exchanging two trays of one tessera for one tray of "
         "another. The market is shut during the final round."),
        ("2.1.3", "article", "2.1", "provisional novice reset-grace",
         "As a provisional measure during a setter's first sanctioned commission, that setter may redress the bed "
         "once per round without spending an action. This transitional grace forgives early clumsiness and lapses "
         "at the close of the debut commission. The grace may not raise set above seven and may never be used in "
         "the final round."),
        ("2.2", "section", "2", "Finishing", None),
        ("2.2.1", "article", "2.2", "laying a panel",
         "Laying a panel requires the bed at or above set five and consumes the trays named on the commission. A "
         "laid panel is stood on the display easel and may not be relaid."),
        ("2.2.2", "article", "2.2", "pavement bonus",
         "A setter who lays three panels of the same tessera in one commission completes a pavement, replenishing "
         "all spent trays of that kind and scoring a bonus."),
        ("3", "chapter", None, "Judging and Conduct", None),
        ("3.1", "section", "3", "Judging", None),
        ("3.1.1", "article", "3.1", "panel value",
         "Each laid panel scores four points at the close of the commission, and a panel laid above set seven "
         "scores twice its value. Unlaid commissions score nothing."),
        ("3.1.2", "article", "3.1", "the pavement award",
         "A setter who completes a pavement earns a pavement award of six points. The award is granted once per "
         "commission and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two setters are level on points at the close of the commission, the tie is broken in favour of the "
         "setter whose laid panels carry the greater total value, each panel valued as defined in section 3.1.1. A "
         "setter holding more gilt wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the master's purse",
         "The master's purse presented to the champion at a commission's close is three times the tie-break value "
         "of a single panel as fixed in section 3.1.3, paid in guild marks. The purse is presented once and may not "
         "be divided."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "misset penalty",
         "Laying a panel without the required set or trays is a misset, penalised by the loss of the setter's two "
         "highest-scoring laid panels. A misset discovered after judging stands and is not penalised."),
        ("3.2.2", "article", "3.2", "tampering sanction",
         "Disturbing a rival's bed or removing a rival's trays is tampering, sanctioned as for a misset under "
         "section 3.2.1, applied to the round in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Agreeing to fix commissions between setters is collusion, sanctioned as for a misset under section 3.2.1 "
         "and, in addition, the forfeiture of the colluding setters' apprentice tokens for the remainder of the "
         "commission."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each laid panel scores seven points at the close of the commission, and a panel laid above set seven "
             "scores twice its value. Unlaid commissions score nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each laid panel scores ten points at the close of the commission, and a panel laid above set seven "
             "scores twice its value. A panel laid in the final round scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a setter takes exactly three actions, drawn from working a station, laying a panel, or "
             "trading at the market. No more than two of the three actions may be spent working stations.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each laid panel scores eight points at the close of the commission, and a panel laid above set seven "
             "scores twice its value. Unlaid commissions score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "redress correction",
             "A setter may correct a single mis-set redress in a round before the next action is taken, provided it "
             "does not raise set above seven. Unlike the former novice grace, this correction is available to every "
             "setter, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each setter holds a reserve of six apprentice tokens. A token is spent to take a second action in a "
             "round and is recovered only by winning a commission outright."),
            ("REPLACE_TEXT", "2.1.1",
             "On each round a setter takes exactly two actions, drawn from working a station, laying a panel, or "
             "trading at the market, and may not work the same station twice; a setter at set ten forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a misset under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a misset under section 3.2.1"),
        ("3.1.3", "3.1.1", "each panel valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single panel as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "redress correction / novice reset-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2011,
         "query": "In Garnetfall, under the rules in force in 2011, the master's purse to the champion is set at three times what per-panel point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Garnetfall, how many points did each laid panel score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Garnetfall, how many actions did a setter take each round under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Garnetfall, what did Amendment No. 2 of 2008 change the score of a laid panel to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Garnetfall, what did Amendment No. 2 of 2008 change the number of actions per round to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Garnetfall, what is the penalty for disturbing a rival's bed or removing a rival's trays (tampering)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Garnetfall, what penalty does agreeing to fix commissions incur, beyond losing the apprentice tokens?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Garnetfall, under the rules in force in 2011, when two setters finish level on points, what point value is used for each laid panel to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Garnetfall, under the rules in force in 2006, when two setters finish level on points, what point value is used for each laid panel to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Garnetfall, what is the current rule letting a setter correct a mis-set redress?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Garnetfall, was there any rule letting a setter redress the bed without spending an action in the edition in force in 2006, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 29 — Bellwether (wool-shearing). §3.1.1 fleece value 4→6→9→7. Field-style.
# years [2002,2007,2012,2017,2022]; amendments 2005,2010,2015,2020.
# ════════════════════════════════════════════════════════════════════════════
BELLWETHER = {
    "id": "bellwether", "title": "Official Rules of Bellwether (wool-shearing)",
    "years": [2002, 2007, 2012, 2017, 2022],
    "tree": [
        ("1", "chapter", None, "Fold and Shearer", None),
        ("1.1", "section", "1", "The Fold", None),
        ("1.1.1", "article", "1.1", "fold layout",
         "The fold is charted as nine pens grouped in three flocks. The prize flock may be shorn only when the "
         "weather stands fair."),
        ("1.1.2", "article", "1.1", "weather track",
         "The weather advances along a track of six days from fair to storm. Each day shifts every shearer one "
         "flock of permitted shearing, and a pen left unrolled at storm is turned out."),
        ("1.2", "section", "1", "The Shearer", None),
        ("1.2.1", "article", "1.2", "stamina allowance",
         "Each shearer begins a season with a stamina allowance of twelve draws. One draw is spent for each flock "
         "entered and each pen shorn, and a shearer out of stamina must down shears, forfeiting any fleeces not "
         "yet rolled."),
        ("1.2.2", "article", "1.2", "hurdle reserve",
         "Each shearer holds a reserve of eight hurdles. A hurdle is spent to hold a contested pen and is "
         "recovered only by rolling a full clip."),
        ("2", "chapter", None, "The Clip", None),
        ("2.1", "section", "2", "Shearing", None),
        ("2.1.1", "article", "2.1", "shearing actions",
         "On each day a shearer takes exactly two actions, chosen from entering a flock, shearing a pen, or "
         "setting a hurdle. The same action may not be taken twice in one day."),
        ("2.1.2", "article", "2.1", "rolling up",
         "A shearer may roll up from any flock as a free action, banking all shorn fleeces. A shearer who rolls "
         "up may not enter a flock again until the weather has advanced one day."),
        ("2.1.3", "article", "2.1", "provisional novice stamina-grace",
         "As a provisional measure during a shearer's first sanctioned season, that shearer is granted two extra "
         "draws on each day. This transitional grace spares the newcomer's wrist and lapses at the close of the "
         "debut season. The extra draws may not be carried between days and may never be used in the prize flock."),
        ("2.2", "section", "2", "Rolling", None),
        ("2.2.1", "article", "2.2", "shearing a pen",
         "Shearing a pen yields one fleece for each full draw spent on it, to a maximum of three fleeces. A pen "
         "shorn clean is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested pens",
         "A pen shorn by two shearers in the same day is contested and yields to neither until one shearer sets a "
         "hurdle to hold it. An unheld contested pen is turned out at the next storm."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "fleece value",
         "Each rolled fleece scores four points at the close of the season, and a fleece shorn from the prize "
         "flock scores twice its value. Fleeces lost to a forced downing score nothing."),
        ("3.1.2", "article", "3.1", "the flock bonus",
         "A shearer who rolls a fleece from every flock in a single day earns a flock bonus of four points. The "
         "bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two shearers are level on points at the close of the season, the tie is broken in favour of the "
         "shearer whose rolled fleeces carry the greater total value, each fleece valued as defined in section "
         "3.1.1. A shearer holding more hurdles wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the fold purse",
         "The fold purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single fleece as fixed in section 3.1.3, paid from the fold fund. The purse is awarded once and may not "
         "be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "rustling penalty",
         "Shearing a pen already closed, or entering past the weather-permitted flock, is a rustling violation, "
         "penalised by the loss of the shearer's two highest-scoring rolled fleeces. A violation discovered after "
         "the season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "scaring sanction",
         "Scattering a rival's flock or stealing a rival's hurdles is scaring, sanctioned as for a rustling "
         "violation under section 3.2.1, applied to the day in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the pens by prior arrangement between shearers is collusion, sanctioned as for a rustling "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding shearers' hurdle reserve "
         "for the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2005, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each rolled fleece scores six points at the close of the season, and a fleece shorn from the prize "
             "flock scores twice its value. Fleeces lost to a forced downing score nothing.")]},
        {"v": 2, "number": 2, "year": 2010, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each rolled fleece scores nine points at the close of the season, and a fleece shorn from the prize "
             "flock scores twice its value. A fleece rolled on a fair day scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a shearer takes exactly three actions, chosen from entering a flock, shearing a pen, or "
             "setting a hurdle. No more than two of the three actions may be spent shearing pens.")]},
        {"v": 3, "number": 3, "year": 2015, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each rolled fleece scores seven points at the close of the season, and a fleece shorn from the prize "
             "flock scores twice its value. Fleeces lost to a forced downing score nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "downing correction",
             "A shearer may correct a single mistimed downing in a day before the weather next advances, provided "
             "it does not re-enter the prize flock. Unlike the former novice grace, this correction is available to "
             "every shearer, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2020, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each shearer holds a reserve of ten hurdles. A hurdle is spent to hold a contested pen and is "
             "recovered only by rolling a full clip."),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a shearer takes exactly two actions, chosen from entering a flock, shearing a pen, or "
             "setting a hurdle, and may not repeat an action; a shearer with no stamina forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a rustling violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a rustling violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each fleece valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single fleece as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "downing correction / novice stamina-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2013,
         "query": "In Bellwether, under the rules in force in 2013, the fold purse to the champion is set at three times what per-fleece point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2013,
         "query": "In Bellwether, how many points did each rolled fleece score under the rules in force in 2013?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2013,
         "query": "In Bellwether, how many actions did a shearer take on each day under the rules in force in 2013?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Bellwether, what did Amendment No. 2 of 2010 change the score of a rolled fleece to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Bellwether, what did Amendment No. 2 of 2010 change the number of actions per day to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Bellwether, what is the penalty for scattering a rival's flock or stealing a rival's hurdles (scaring)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Bellwether, what penalty does dividing the pens by prior arrangement incur, beyond losing the hurdle reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2013,
         "query": "In Bellwether, under the rules in force in 2013, when two shearers finish level on points, what point value is used for each rolled fleece to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2008,
         "query": "In Bellwether, under the rules in force in 2008, when two shearers finish level on points, what point value is used for each rolled fleece to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Bellwether, what is the current rule letting a shearer correct a mistimed downing?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2008,
         "query": "In Bellwether, was there any rule granting a shearer extra draws on a day in the edition in force in 2008, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 30 — Driftspar (amber beachcombing). §3.1.1 piece value 5→8→11→9. Field-style.
# years [2001,2006,2011,2016,2021]; amendments 2004,2009,2014,2019.
# ════════════════════════════════════════════════════════════════════════════
DRIFTSPAR = {
    "id": "driftspar", "title": "Official Rules of Driftspar (amber beachcombing)",
    "years": [2001, 2006, 2011, 2016, 2021],
    "tree": [
        ("1", "chapter", None, "Shore and Comber", None),
        ("1.1", "section", "1", "The Shore", None),
        ("1.1.1", "article", "1.1", "shore layout",
         "The shore is charted as nine strands grouped in three reaches. The far reach may be combed only when the "
         "surf stands calm."),
        ("1.1.2", "article", "1.1", "tide track",
         "The tide advances along a track of six watches from ebb to surge. Each watch shifts every comber one "
         "reach of permitted combing, and a strand left ungathered at surge is washed clean."),
        ("1.2", "section", "1", "The Comber", None),
        ("1.2.1", "article", "1.2", "stamina allowance",
         "Each comber begins a season with a stamina allowance of twelve hours. One hour is spent for each reach "
         "entered and each strand combed, and a comber out of stamina must withdraw, forfeiting any amber not yet "
         "bagged."),
        ("1.2.2", "article", "1.2", "marker reserve",
         "Each comber holds a reserve of eight claim markers. A marker is spent to hold a contested strand and is "
         "recovered only by bagging a full gathering."),
        ("2", "chapter", None, "The Gathering", None),
        ("2.1", "section", "2", "Combing", None),
        ("2.1.1", "article", "2.1", "combing actions",
         "On each watch a comber takes exactly two actions, chosen from entering a reach, combing a strand, or "
         "setting a marker. The same action may not be taken twice in one watch."),
        ("2.1.2", "article", "2.1", "bagging",
         "A comber may bag from any reach as a free action, banking all gathered amber. A comber who bags may not "
         "enter a reach again until the tide has advanced one watch."),
        ("2.1.3", "article", "2.1", "provisional novice stamina-grace",
         "As a provisional measure during a comber's first sanctioned season, that comber is granted two extra "
         "hours on each watch. This transitional grace eases the newcomer's first season and lapses at the close "
         "of the debut season. The extra hours may not be carried between watches and may never be used in the "
         "far reach."),
        ("2.2", "section", "2", "Bagging", None),
        ("2.2.1", "article", "2.2", "combing a strand",
         "Combing a strand yields one piece of amber for each full hour spent on it, to a maximum of three pieces. "
         "A strand combed bare is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested strands",
         "A strand combed by two combers in the same watch is contested and yields to neither until one comber "
         "sets a marker to hold it. An unheld contested strand is washed clean at the next surge."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "piece value",
         "Each bagged piece of amber scores five points at the close of the season, and a piece combed from the "
         "far reach scores twice its value. Amber lost to a forced withdrawal scores nothing."),
        ("3.1.2", "article", "3.1", "the reach bonus",
         "A comber who bags a piece from every reach in a single watch earns a reach bonus of four points. The "
         "bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two combers are level on points at the close of the season, the tie is broken in favour of the "
         "comber whose bagged amber carries the greater total value, each piece valued as defined in section "
         "3.1.1. A comber holding more markers wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the shore purse",
         "The shore purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single piece as fixed in section 3.1.3, paid from the shore fund. The purse is awarded once and may not "
         "be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "beachcombing penalty",
         "Combing a strand already closed, or entering past the tide-permitted reach, is a beachcombing violation, "
         "penalised by the loss of the comber's two highest-scoring bagged pieces. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "claim-jumping sanction",
         "Combing a rival's marked strand or stealing a rival's markers is claim-jumping, sanctioned as for a "
         "beachcombing violation under section 3.2.1, applied to the watch in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the strands by prior arrangement between combers is collusion, sanctioned as for a beachcombing "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding combers' marker reserve "
         "for the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2004, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bagged piece of amber scores eight points at the close of the season, and a piece combed from "
             "the far reach scores twice its value. Amber lost to a forced withdrawal scores nothing.")]},
        {"v": 2, "number": 2, "year": 2009, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bagged piece of amber scores eleven points at the close of the season, and a piece combed from "
             "the far reach scores twice its value. A piece bagged on a calm watch scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a comber takes exactly three actions, chosen from entering a reach, combing a strand, "
             "or setting a marker. No more than two of the three actions may be spent combing strands.")]},
        {"v": 3, "number": 3, "year": 2014, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each bagged piece of amber scores nine points at the close of the season, and a piece combed from "
             "the far reach scores twice its value. Amber lost to a forced withdrawal scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "withdrawal correction",
             "A comber may correct a single mistimed withdrawal in a watch before the tide next advances, provided "
             "it does not re-enter the far reach. Unlike the former novice grace, this correction is available to "
             "every comber, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2019, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each comber holds a reserve of ten claim markers. A marker is spent to hold a contested strand and is "
             "recovered only by bagging a full gathering."),
            ("REPLACE_TEXT", "2.1.1",
             "On each watch a comber takes exactly two actions, chosen from entering a reach, combing a strand, or "
             "setting a marker, and may not repeat an action; a comber with no stamina forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a beachcombing violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a beachcombing violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each piece valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single piece as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "withdrawal correction / novice stamina-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2012,
         "query": "In Driftspar, under the rules in force in 2012, the shore purse to the champion is set at three times what per-piece point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2012,
         "query": "In Driftspar, how many points did each bagged piece of amber score under the rules in force in 2012?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2012,
         "query": "In Driftspar, how many actions did a comber take on each watch under the rules in force in 2012?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Driftspar, what did Amendment No. 2 of 2009 change the score of a bagged piece to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Driftspar, what did Amendment No. 2 of 2009 change the number of actions per watch to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Driftspar, what is the penalty for combing a rival's marked strand or stealing a rival's markers (claim-jumping)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Driftspar, what penalty does dividing the strands by prior arrangement incur, beyond losing the marker reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2012,
         "query": "In Driftspar, under the rules in force in 2012, when two combers finish level on points, what point value is used for each bagged piece to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2007,
         "query": "In Driftspar, under the rules in force in 2007, when two combers finish level on points, what point value is used for each bagged piece to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Driftspar, what is the current rule letting a comber correct a mistimed withdrawal?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2007,
         "query": "In Driftspar, was there any rule granting a comber extra hours on a watch in the edition in force in 2007, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 31 — Coombe (lavender herb-gathering). §3.1.1 truss value 3→5→8→6. Field-style.
# years [2003,2008,2013,2018,2023]; amendments 2006,2011,2016,2021.
# ════════════════════════════════════════════════════════════════════════════
COOMBE = {
    "id": "coombe", "title": "Official Rules of Coombe (lavender-gathering)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
        ("1", "chapter", None, "Combe and Picker", None),
        ("1.1", "section", "1", "The Combe", None),
        ("1.1.1", "article", "1.1", "combe layout",
         "The combe is charted as nine beds grouped in three slopes. The high slope may be gathered only when the "
         "season stands at full bloom."),
        ("1.1.2", "article", "1.1", "bloom track",
         "The bloom advances along a track of six days from first flower to brown. Each day shifts every picker "
         "one slope of permitted gathering, and a bed left untied at brown goes to seed."),
        ("1.2", "section", "1", "The Picker", None),
        ("1.2.1", "article", "1.2", "stamina allowance",
         "Each picker begins a season with a stamina allowance of twelve hours. One hour is spent for each slope "
         "entered and each bed gathered, and a picker out of stamina must rest, forfeiting any lavender not yet "
         "tied."),
        ("1.2.2", "article", "1.2", "twine reserve",
         "Each picker holds a reserve of eight hanks of twine. A hank is spent to hold a contested bed and is "
         "recovered only by tying a full gathering."),
        ("2", "chapter", None, "The Gathering", None),
        ("2.1", "section", "2", "Picking", None),
        ("2.1.1", "article", "2.1", "picking actions",
         "On each day a picker takes exactly two actions, chosen from entering a slope, gathering a bed, or tying "
         "a hank. The same action may not be taken twice in one day."),
        ("2.1.2", "article", "2.1", "bundling",
         "A picker may bundle from any slope as a free action, banking all tied trusses. A picker who bundles may "
         "not enter a slope again until the bloom has advanced one day."),
        ("2.1.3", "article", "2.1", "provisional novice stamina-grace",
         "As a provisional measure during a picker's first sanctioned season, that picker is granted two extra "
         "hours on each day. This transitional grace spares the newcomer's back and lapses at the close of the "
         "debut season. The extra hours may not be carried between days and may never be used in the high slope."),
        ("2.2", "section", "2", "Tying", None),
        ("2.2.1", "article", "2.2", "gathering a bed",
         "Gathering a bed yields one truss of lavender for each full hour spent on it, to a maximum of three "
         "trusses. A bed gathered to the stalk is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested beds",
         "A bed gathered by two pickers in the same day is contested and yields to neither until one picker ties "
         "a hank to hold it. An unheld contested bed goes to seed at the next brown."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "truss value",
         "Each tied truss scores three points at the close of the season, and a truss gathered from the high slope "
         "scores twice its value. Lavender lost to a forced rest scores nothing."),
        ("3.1.2", "article", "3.1", "the slope bonus",
         "A picker who ties a truss from every slope in a single day earns a slope bonus of four points. The bonus "
         "is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two pickers are level on points at the close of the season, the tie is broken in favour of the "
         "picker whose tied trusses carry the greater total value, each truss valued as defined in section 3.1.1. "
         "A picker holding more twine wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the combe purse",
         "The combe purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single truss as fixed in section 3.1.3, paid from the combe fund. The purse is awarded once and may not "
         "be shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "overgathering penalty",
         "Gathering a bed already closed, or entering past the bloom-permitted slope, is an overgathering "
         "violation, penalised by the loss of the picker's two highest-scoring tied trusses. A violation "
         "discovered after the season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "trampling sanction",
         "Trampling a rival's bed or stealing a rival's twine is trampling, sanctioned as for an overgathering "
         "violation under section 3.2.1, applied to the day in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the beds by prior arrangement between pickers is collusion, sanctioned as for an overgathering "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding pickers' twine reserve "
         "for the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2006, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each tied truss scores five points at the close of the season, and a truss gathered from the high "
             "slope scores twice its value. Lavender lost to a forced rest scores nothing.")]},
        {"v": 2, "number": 2, "year": 2011, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each tied truss scores eight points at the close of the season, and a truss gathered from the high "
             "slope scores twice its value. A truss tied on a full-bloom day scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a picker takes exactly three actions, chosen from entering a slope, gathering a bed, or "
             "tying a hank. No more than two of the three actions may be spent gathering beds.")]},
        {"v": 3, "number": 3, "year": 2016, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each tied truss scores six points at the close of the season, and a truss gathered from the high "
             "slope scores twice its value. Lavender lost to a forced rest scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "bundling correction",
             "A picker may correct a single mistimed bundling in a day before the bloom next advances, provided it "
             "does not re-enter the high slope. Unlike the former novice grace, this correction is available to "
             "every picker, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2021, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each picker holds a reserve of ten hanks of twine. A hank is spent to hold a contested bed and is "
             "recovered only by tying a full gathering."),
            ("REPLACE_TEXT", "2.1.1",
             "On each day a picker takes exactly two actions, chosen from entering a slope, gathering a bed, or "
             "tying a hank, and may not repeat an action; a picker with no stamina forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for an overgathering violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for an overgathering violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each truss valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single truss as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "bundling correction / novice stamina-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2014,
         "query": "In Coombe, under the rules in force in 2014, the combe purse to the champion is set at three times what per-truss point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2014,
         "query": "In Coombe, how many points did each tied truss score under the rules in force in 2014?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2014,
         "query": "In Coombe, how many actions did a picker take on each day under the rules in force in 2014?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Coombe, what did Amendment No. 2 of 2011 change the score of a tied truss to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Coombe, what did Amendment No. 2 of 2011 change the number of actions per day to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Coombe, what is the penalty for trampling a rival's bed or stealing a rival's twine (trampling)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Coombe, what penalty does dividing the beds by prior arrangement incur, beyond losing the twine reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2014,
         "query": "In Coombe, under the rules in force in 2014, when two pickers finish level on points, what point value is used for each tied truss to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2009,
         "query": "In Coombe, under the rules in force in 2009, when two pickers finish level on points, what point value is used for each tied truss to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Coombe, what is the current rule letting a picker correct a mistimed bundling?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2009,
         "query": "In Coombe, was there any rule granting a picker extra hours on a day in the edition in force in 2009, and what was it?"},
    ],
}

# ════════════════════════════════════════════════════════════════════════════
# GAME 32 — Oakbark (tan-bark stripping). §3.1.1 load value 4→7→10→8. Field-style.
# years [2000,2005,2010,2015,2020]; amendments 2003,2008,2013,2018.
# ════════════════════════════════════════════════════════════════════════════
OAKBARK = {
    "id": "oakbark", "title": "Official Rules of Oakbark (tan-bark stripping)",
    "years": [2000, 2005, 2010, 2015, 2020],
    "tree": [
        ("1", "chapter", None, "Wood and Barker", None),
        ("1.1", "section", "1", "The Wood", None),
        ("1.1.1", "article", "1.1", "wood layout",
         "The wood is charted as nine groves grouped in three hangers. The old hanger may be stripped only when "
         "the sap stands rising."),
        ("1.1.2", "article", "1.1", "sap track",
         "The sap advances along a track of six weeks from rising to set. Each week shifts every barker one hanger "
         "of permitted stripping, and a grove left unstacked at set is left to rot."),
        ("1.2", "section", "1", "The Barker", None),
        ("1.2.1", "article", "1.2", "labour allowance",
         "Each barker begins a season with a labour allowance of twelve hours. One hour is spent for each hanger "
         "entered and each grove stripped, and a barker out of hours must rest, forfeiting any bark not yet "
         "stacked."),
        ("1.2.2", "article", "1.2", "spud reserve",
         "Each barker holds a reserve of eight barking spuds. A spud is spent to hold a contested grove and is "
         "recovered only by stacking a full strip."),
        ("2", "chapter", None, "The Stripping", None),
        ("2.1", "section", "2", "Stripping", None),
        ("2.1.1", "article", "2.1", "stripping actions",
         "On each week a barker takes exactly two actions, chosen from entering a hanger, stripping a grove, or "
         "setting a spud. The same action may not be taken twice in one week."),
        ("2.1.2", "article", "2.1", "stacking",
         "A barker may stack from any hanger as a free action, banking all stripped bark. A barker who stacks may "
         "not enter a hanger again until the sap has advanced one week."),
        ("2.1.3", "article", "2.1", "provisional novice labour-grace",
         "As a provisional measure during a barker's first sanctioned season, that barker is granted two extra "
         "hours of labour on each week. This transitional grace spares the newcomer's back and lapses at the close "
         "of the debut season. The extra hours may not be carried between weeks and may never be used in the old "
         "hanger."),
        ("2.2", "section", "2", "Stacking", None),
        ("2.2.1", "article", "2.2", "stripping a grove",
         "Stripping a grove yields one load of bark for each full hour spent on it, to a maximum of three loads. A "
         "grove stripped to the heartwood is closed for the remainder of the season."),
        ("2.2.2", "article", "2.2", "contested groves",
         "A grove stripped by two barkers in the same week is contested and yields to neither until one barker "
         "sets a spud to hold it. An unheld contested grove is left to rot at the next set."),
        ("3", "chapter", None, "Scoring and Conduct", None),
        ("3.1", "section", "3", "Scoring", None),
        ("3.1.1", "article", "3.1", "load value",
         "Each stacked load of bark scores four points at the close of the season, and a load stripped from the "
         "old hanger scores twice its value. Bark lost to a forced rest scores nothing."),
        ("3.1.2", "article", "3.1", "the hanger bonus",
         "A barker who stacks a load from every hanger in a single week earns a hanger bonus of four points. The "
         "bonus is granted once per season and is not shared on a tie."),
        ("3.1.3", "article", "3.1", "tie-break valuation",
         "When two barkers are level on points at the close of the season, the tie is broken in favour of the "
         "barker whose stacked loads carry the greater total value, each load valued as defined in section 3.1.1. "
         "A barker holding more spuds wins any remaining tie."),
        ("3.1.4", "article", "3.1", "the wood purse",
         "The wood purse awarded to the champion at a season's close is three times the tie-break value of a "
         "single load as fixed in section 3.1.3, paid from the wood fund. The purse is awarded once and may not be "
         "shared."),
        ("3.2", "section", "3", "Conduct", None),
        ("3.2.1", "article", "3.2", "stripping penalty",
         "Stripping a grove already closed, or entering past the sap-permitted hanger, is a stripping violation, "
         "penalised by the loss of the barker's two highest-scoring stacked loads. A violation discovered after the "
         "season is scored stands and is not penalised."),
        ("3.2.2", "article", "3.2", "ringing sanction",
         "Ringing a rival's grove or stealing a rival's spuds is ringing, sanctioned as for a stripping violation "
         "under section 3.2.1, applied to the week in which it occurs."),
        ("3.2.3", "article", "3.2", "collusion sanction",
         "Dividing the groves by prior arrangement between barkers is collusion, sanctioned as for a stripping "
         "violation under section 3.2.1 and, in addition, the forfeiture of the colluding barkers' spud reserve for "
         "the remainder of the season."),
    ],
    "amendments": [
        {"v": 1, "number": 1, "year": 2003, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stacked load of bark scores seven points at the close of the season, and a load stripped from "
             "the old hanger scores twice its value. Bark lost to a forced rest scores nothing.")]},
        {"v": 2, "number": 2, "year": 2008, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stacked load of bark scores ten points at the close of the season, and a load stripped from the "
             "old hanger scores twice its value. A load stacked on a rising-sap week scores one additional point."),
            ("REPEAL", "2.1.3"),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a barker takes exactly three actions, chosen from entering a hanger, stripping a grove, "
             "or setting a spud. No more than two of the three actions may be spent stripping groves.")]},
        {"v": 3, "number": 3, "year": 2013, "changes": [
            ("REPLACE_TEXT", "3.1.1",
             "Each stacked load of bark scores eight points at the close of the season, and a load stripped from "
             "the old hanger scores twice its value. Bark lost to a forced rest scores nothing."),
            ("INSERT", ("2.1.4", "article", "2.1", "stacking correction",
             "A barker may correct a single mistimed stacking in a week before the sap next advances, provided it "
             "does not re-enter the old hanger. Unlike the former novice grace, this correction is available to "
             "every barker, not only newcomers."))]},
        {"v": 4, "number": 4, "year": 2018, "changes": [
            ("REPLACE_TEXT", "1.2.2",
             "Each barker holds a reserve of ten barking spuds. A spud is spent to hold a contested grove and is "
             "recovered only by stacking a full strip."),
            ("REPLACE_TEXT", "2.1.1",
             "On each week a barker takes exactly two actions, chosen from entering a hanger, stripping a grove, or "
             "setting a spud, and may not repeat an action; a barker with no hours forfeits one action.")]},
    ],
    "refs": [
        ("3.2.2", "3.2.1", "sanctioned as for a stripping violation under section 3.2.1"),
        ("3.2.3", "3.2.1", "sanctioned as for a stripping violation under section 3.2.1"),
        ("3.1.3", "3.1.1", "each load valued as defined in section 3.1.1"),
        ("3.1.4", "3.1.3", "the tie-break value of a single load as fixed in section 3.1.3"),
    ],
    "lineage": [("2.1.3", "2.1.4", "stacking correction / novice labour-grace")],
    "questions": [
        {"category": "temporal_multi_hop", "target": "3.1.1", "pointer": "3.1.4", "as_of": 2011,
         "query": "In Oakbark, under the rules in force in 2011, the wood purse to the champion is set at three times what per-load point value?"},
        {"category": "as_of_multi", "target": "3.1.1", "as_of": 2011,
         "query": "In Oakbark, how many points did each stacked load of bark score under the rules in force in 2011?"},
        {"category": "as_of_multi", "target": "2.1.1", "as_of": 2011,
         "query": "In Oakbark, how many actions did a barker take on each week under the rules in force in 2011?"},
        {"category": "change_multi", "target": "3.1.1", "amendment": 2,
         "query": "In Oakbark, what did Amendment No. 2 of 2008 change the score of a stacked load to?"},
        {"category": "change_multi", "target": "2.1.1", "amendment": 2,
         "query": "In Oakbark, what did Amendment No. 2 of 2008 change the number of actions per week to?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.2",
         "query": "In Oakbark, what is the penalty for ringing a rival's grove or stealing a rival's spuds (ringing)?"},
        {"category": "cross_ref", "target": "3.2.1", "pointer": "3.2.3",
         "query": "In Oakbark, what penalty does dividing the groves by prior arrangement incur, beyond losing the spud reserve?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2011,
         "query": "In Oakbark, under the rules in force in 2011, when two barkers finish level on points, what point value is used for each stacked load to break the tie?"},
        {"category": "temporal_cross_ref", "target": "3.1.1", "pointer": "3.1.3", "as_of": 2006,
         "query": "In Oakbark, under the rules in force in 2006, when two barkers finish level on points, what point value is used for each stacked load to break the tie?"},
        {"category": "reenact_current", "target": "2.1.4",
         "query": "In Oakbark, what is the current rule letting a barker correct a mistimed stacking?"},
        {"category": "reenact_history", "target": "2.1.3", "as_of": 2006,
         "query": "In Oakbark, was there any rule granting a barker extra hours of labour on a week in the edition in force in 2006, and what was it?"},
    ],
}

GAMES = [VERIDIAN, EMBERWRIGHT, TIDEGLASS, QUILLMARK,
         LANTERNFALL, COGFAIR, SALTREACH, BRACKENMOOT,
         HOLLOWTIDE, SPINDLEWICK, GRAVELAST, MIREMENTH,
         VERDANCE, STORMHAUL, GLASSWEND, FROSTMERE,
         LOOMHAVEN, QUARROWEND, THORNMOOT, PITCHWELL, VERDIGRIS,
         HEARTHMOOR, SABLEWOOD, MARROWDEEP, INKFEN, REEDMARSH,
         TALLOWMERE, GARNETFALL, BELLWETHER, DRIFTSPAR, COOMBE, OAKBARK]


# ── generic helpers ──────────────────────────────────────────────────────────
def _corpus(game):
    return Corpus(build_ops(game))


def _mk_access(game, corpus):
    g = game["id"]; years = game["years"]; max_v = corpus.max_v

    def text_at(label, v):
        uid = f"{g}-{label}"; s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    def active_v(label):
        for v in range(max_v, -1, -1):
            if text_at(label, v) is not None:
                return v
        return None

    def v_in_force(year):
        inforce = [v for v, y in enumerate(years) if y <= year]
        return inforce[-1] if inforce else 0

    am_v = {am["number"]: am["v"] for am in game["amendments"]}
    return text_at, active_v, v_in_force, am_v, max_v


def derive_gold(game, corpus, q):
    """gold (version, text) for a spec, from the log. Category-agnostic: the
    version is chosen by which selector the spec carries (amendment# / as_of year
    / else active). `target` is always the clause holding the ANSWER — the TERMINAL
    clause of a reference chain, for multi-hop. Raises if unresolved."""
    text_at, active_v, v_in_force, am_v, max_v = _mk_access(game, corpus)
    cat, tgt = q["category"], q["target"]
    if q.get("amendment") is not None:
        v = am_v[q["amendment"]]
    elif q.get("as_of"):
        v = v_in_force(q["as_of"])
    else:                       # current / cross_ref / reenact_current
        v = active_v(tgt)
    txt = text_at(tgt, v)
    if txt is None:
        raise ValueError(f"{game['id']} {cat} target §{tgt}@v{v} unresolved")
    return v, txt


def build_all():
    """Assemble every game's corpus + resolved-gold questions. Returns
    [(game, corpus, [q|+gold_v/gold_text])] and prints invariants."""
    out = []
    for game in GAMES:
        corpus = _corpus(game)
        errs = corpus.check_invariants()
        if errs:
            raise SystemExit(f"{game['id']} INVARIANT VIOLATION: {errs[:3]}")
        qs = []
        for q in game["questions"]:
            gv, gt = derive_gold(game, corpus, q)
            qs.append({**q, "game": game["id"], "gold_v": gv, "gold_text": gt})
        out.append((game, corpus, qs))
        print(f"  {game['id']:<12} ops={len(build_ops(game)):>3} max_v={corpus.max_v} "
              f"Qs={len(qs)} hash={corpus.content_hash()}")
    return out


if __name__ == "__main__":
    if "--eval" in sys.argv:
        from games_bench.v4_eval import run_eval
        raise SystemExit(run_eval(build_all()))
    print(f"v4 HARD benchmark — {len(GAMES)} games")
    built = build_all()
    nq = sum(len(qs) for _g, _c, qs in built)
    from collections import Counter
    cats = Counter(q["category"] for _g, _c, qs in built for q in qs)
    print(f"total questions: {nq}")
    print("by category:", dict(cats))
