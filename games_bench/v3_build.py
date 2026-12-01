#!/usr/bin/env python3
"""v3 dataset — CLAUDE-AUTHORED, deterministically assembled (no LLM at build time).

Per the model-division decision: the DATASET (rule prose + questions) is authored by Claude; the method
(router+answer) is Qwen; evaluation/judging is GPT/DeepSeek. This module holds the hand-authored game content
and a plain-code assembler that turns it into a core.py event log (deterministic gold), a date map, amendment
records, and materialized dated edition / amendment files. Reproducible; gold is a pure function of the log.

Authored content lives in GAMES below (one dict per game). Run: python -m games_bench.v3_build
"""
from __future__ import annotations
import json
from pathlib import Path
from games_bench.core import Corpus, Op, INSERT, REPLACE_TEXT, REPEAL

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

# ════════════════════════════════════════════════════════════════════════════════════════════════════════
# AUTHORED CONTENT (Claude). Each game: a narrow/deep tree (Title→Chapter→Section→Article-leaf) with detailed,
# DISTINCTIVE leaf rules, 5 dated editions, and dated+numbered amendments (substantive changes) between editions.
# Labels are stable (no renumber in the temporal core) → uid = "<game>-<label>". Amendment `v` = the edition
# index at which the change takes effect; (number, year) label the amendment for change-questions.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════
GAMES = [
  {
    "id": "tessellan", "title": "Official Rules of Tessellan (tile-placement strategy)",
    "years": [2003, 2008, 2013, 2018, 2023],
    "tree": [
      ("1", "chapter", None, "Equipment and Setup", None),
      ("1.1", "section", "1", "The Board", None),
      ("1.1.1", "article", "1.1", "board dimensions",
       "The board is a hexagonal grid measuring nineteen cells along each edge, for a total of 1,027 playable "
       "cells. The three central cells form the keep and may never be permanently occupied by a single side for "
       "more than two consecutive turns."),
      ("1.1.2", "article", "1.1", "tile supply",
       "Players draw from a shared supply of forty-eight tiles, comprising thirty field tiles, twelve barrier "
       "tiles and six beacon tiles. When the supply is exhausted, drawing is skipped and play continues with "
       "tiles already in hand."),
      ("1.2", "section", "1", "Starting Position", None),
      ("1.2.1", "article", "1.2", "opening placement",
       "At the start of a match each side places three anchor tiles on cells of its home third of the board. No "
       "two anchor tiles may share an edge, and none may be placed within two cells of the keep."),
      ("1.2.2", "article", "1.2", "starting energy reserve",
       "Each side begins the match holding a reserve of twelve energy units. Energy is spent to activate beacons "
       "and is never replenished above the starting reserve except by capturing a beacon."),
      ("2", "chapter", None, "Conduct of Play", None),
      ("2.1", "section", "2", "Turn Structure", None),
      ("2.1.1", "article", "2.1", "actions per turn",
       "On each turn a side performs exactly two actions, chosen from placing a tile, moving a glider, or "
       "activating a beacon. The same action may be taken twice in one turn unless a specific rule forbids it."),
      ("2.1.2", "article", "2.1", "passing a turn",
       "A side may forgo one of its two actions to pass that action. When both sides pass every action across two "
       "consecutive full turns, the round ends immediately and is scored."),
      ("2.1.3", "article", "2.1", "provisional opening-tempo handicap",
       "As a provisional measure for the first three full turns of every match, the side that placed the second "
       "anchor tile during setup is granted one bonus action on each of those turns, used solely to place a tile. "
       "This transitional handicap exists to offset the documented first-mover advantage of the opening side, and "
       "expires automatically after the third full turn. No points may be scored using a bonus action, and a bonus "
       "action may never be used to activate a beacon or capture a tile."),
      ("2.2", "section", "2", "Movement", None),
      ("2.2.1", "article", "2.2", "glider movement range",
       "A glider advances up to four cells per move in a single straight line and may not change direction "
       "mid-move. A glider that begins its move adjacent to a barrier tile may advance only two cells that turn."),
      ("2.2.2", "article", "2.2", "obstruction of movement",
       "A glider may not enter or pass through a cell occupied by two or more opposing tiles. A cell holding "
       "exactly one opposing tile may be entered only to capture that tile, ending the move there."),
      ("3", "chapter", None, "Scoring and Discipline", None),
      ("3.1", "section", "3", "Scoring", None),
      ("3.1.1", "article", "3.1", "objective points",
       "Capturing a beacon scores five points and holding the keep at the end of a round scores three points. "
       "Points are awarded the instant the condition is met and are not lost if the position later changes."),
      ("3.1.2", "article", "3.1", "score cap per round",
       "No side may bank more than thirty points in a single round; points earned beyond this cap are forfeited. "
       "The cap is assessed independently each round and unused capacity does not carry over."),
      ("3.2", "section", "3", "Discipline", None),
      ("3.2.1", "article", "3.2", "stalling-time penalty",
       "A side that takes longer than ninety seconds to complete a single turn commits a stalling violation, "
       "incurring a deduction of two points and a formal warning. The time limit is measured per turn and resets "
       "at the start of each turn."),
      ("3.2.2", "article", "3.2", "foul for displacing an anchor",
       "Deliberately displacing an opponent's anchor tile is a foul, penalised by a deduction of four points and "
       "the immediate removal of the offending side's most recently placed tile. Accidental contact that is "
       "corrected before the turn ends is not a foul."),
      ("3.2.3", "article", "3.2", "repeat-offence suspension",
       "A second disciplinary infraction of any kind by the same side within a single match results in that side "
       "forfeiting its next full turn. A third infraction results in disqualification from the match."),
    ],
    "amendments": [
      {"v": 1, "number": 1, "year": 2006, "changes": [
        ("REPLACE_TEXT", "2.1.1",
         "On each turn a side performs exactly three actions, chosen from placing a tile, moving a glider, or "
         "activating a beacon. No more than two of the three actions in a turn may be beacon activations.")]},
      {"v": 2, "number": 2, "year": 2011, "changes": [
        ("REPLACE_TEXT", "3.1.2",
         "No side may bank more than forty points in a single round; points earned beyond this cap are forfeited. "
         "From this edition the cap may be raised by five for a round in which no foul is committed."),
        ("REPEAL", "2.1.3"),
        ("INSERT", ("2.2.3", "article", "2.2", "long-range relocation",
         "Once per round a side may relocate a single glider to any unoccupied cell in its own half of the board, "
         "in place of both of its actions for that turn. A glider relocated this way may not move again until the "
         "following turn."))]},
      {"v": 3, "number": 3, "year": 2016, "changes": [
        ("REPLACE_TEXT", "3.2.1",
         "A side that takes longer than sixty seconds to complete a single turn commits a stalling violation, "
         "incurring a deduction of three points and a formal warning. A side may bank up to fifteen seconds of "
         "unused time from the previous turn against this limit.")]},
      {"v": 4, "number": 4, "year": 2021, "changes": [
        ("REPLACE_TEXT", "1.2.2",
         "Each side begins the match holding a reserve of fifteen energy units. Energy is spent to activate "
         "beacons and to perform a long-range relocation, and is never replenished above the starting reserve "
         "except by capturing a beacon.")]},
    ],
  },
  {
    "id": "halcyon", "title": "Official Rules of Halcyon Drift (lane racing)",
    "years": [2001, 2006, 2012, 2017, 2022],
    "tree": [
      ("1", "chapter", None, "Course and Craft", None),
      ("1.1", "section", "1", "The Course", None),
      ("1.1.1", "article", "1.1", "course length and lanes",
       "A circuit consists of seven parallel lanes spanning forty segments from the start line to the finish "
       "line. A standard heat is run over three full laps of the circuit."),
      ("1.1.2", "article", "1.1", "drift zones",
       "Three designated segments of every circuit are marked as drift zones, where a craft's lane changes cost "
       "no action. A craft that ends a turn inside a drift zone may not be blocked on the following turn."),
      ("1.2", "section", "1", "The Craft", None),
      ("1.2.1", "article", "1.2", "craft loadout",
       "Each pilot fields a single craft fitted with exactly two thruster modules and one shield module. Modules "
       "may not be exchanged once a heat has begun."),
      ("1.2.2", "article", "1.2", "fuel allowance",
       "Each craft starts a heat with a fuel allowance of twenty fuel cells. One cell is consumed for each "
       "segment of acceleration, and a craft with no fuel may coast but may not accelerate."),
      ("2", "chapter", None, "Racing", None),
      ("2.1", "section", "2", "Movement", None),
      ("2.1.1", "article", "2.1", "acceleration limit",
       "A craft may increase its speed by at most three segments per turn. Speed may be reduced without limit, "
       "but a craft may never move backward along the circuit."),
      ("2.1.2", "article", "2.1", "lane changes",
       "Outside a drift zone a craft may shift at most one lane per turn, and only into an adjacent lane that is "
       "unoccupied at the destination segment. A craft on an outer lane may not shift off the track."),
      ("2.1.3", "article", "2.1", "provisional rolling-start grace lap",
       "As a transitional provision, the opening lap of every heat is run as a rolling-start grace lap during which "
       "no craft may be set back for a collision and the acceleration limit is suspended entirely. Pilots use this "
       "grace lap to settle into their lanes before competitive racing begins on the second lap. Fuel is still "
       "consumed normally during the grace lap, and a craft may not finish the heat while the grace lap is in effect. "
       "This measure is provisional and applies only until standard timing equipment is installed at every circuit."),
      ("2.2", "section", "2", "Overtaking", None),
      ("2.2.1", "article", "2.2", "slipstream bonus",
       "A craft positioned directly behind another within one segment gains a slipstream, adding two segments to "
       "its next move. The slipstream is lost if the trailing craft changes lanes before moving."),
      ("2.2.2", "article", "2.2", "blocking restriction",
       "A leading craft may not change lanes for the sole purpose of blocking a trailing craft within the same "
       "segment. Holding a lane already occupied since the previous turn is not blocking."),
      ("3", "chapter", None, "Results and Conduct", None),
      ("3.1", "section", "3", "Results", None),
      ("3.1.1", "article", "3.1", "finishing order",
       "Finishing position is determined by the segment a craft has crossed when the leader completes the final "
       "lap. A craft that has not crossed the start of the final lap at that moment is not classified."),
      ("3.1.2", "article", "3.1", "points award",
       "The winner of a heat receives ten points, second place six points, and third place three points. No "
       "points are awarded below third place."),
      ("3.2", "section", "3", "Conduct", None),
      ("3.2.1", "article", "3.2", "collision setback penalty",
       "A pilot who causes a collision by entering a segment already occupied by an opposing craft is set back "
       "four segments and loses the slipstream. A collision caused while being blocked is charged to the blocker."),
      ("3.2.2", "article", "3.2", "fuel-tampering penalty",
       "Carrying or consuming fuel beyond the declared twenty-cell allowance is fuel tampering, penalised by "
       "disqualification from the heat. The result of a disqualified craft is struck from the classification."),
      ("3.2.3", "article", "3.2", "caution-flag procedure",
       "Under a caution flag all craft hold their relative positions and may not overtake or accelerate until the "
       "flag is lifted. Lane changes to avoid a hazard are permitted under caution."),
    ],
    "amendments": [
      {"v": 1, "number": 1, "year": 2004, "changes": [
        ("REPLACE_TEXT", "2.1.1",
         "A craft may increase its speed by at most four segments per turn. Speed may be reduced without limit, "
         "but a craft may never move backward, and acceleration of four requires at least two fuel cells in reserve.")]},
      {"v": 2, "number": 2, "year": 2010, "changes": [
        ("REPLACE_TEXT", "3.1.2",
         "The winner of a heat receives twelve points, second place eight points, third place four points, and "
         "fourth place one point."),
        ("REPEAL", "2.1.3"),
        ("INSERT", ("2.2.3", "article", "2.2", "drafting overtake limit",
         "A craft may complete at most two slipstream-assisted overtakes in a single lap. A third attempt in the "
         "same lap is disallowed and the craft must hold its lane."))]},
      {"v": 3, "number": 3, "year": 2015, "changes": [
        ("REPLACE_TEXT", "1.2.2",
         "Each craft starts a heat with a fuel allowance of twenty-four fuel cells. One cell is consumed for each "
         "segment of acceleration, and unused fuel does not carry between heats.")]},
      {"v": 4, "number": 4, "year": 2020, "changes": [
        ("REPLACE_TEXT", "3.2.1",
         "A pilot who causes a collision by entering a segment already occupied by an opposing craft is set back "
         "six segments and loses the slipstream for two turns. A repeat collision in the same heat adds a one-lap penalty.")]},
    ],
  },
  {
    "id": "rootbound", "title": "Official Rules of Rootbound (growth and territory)",
    "years": [2005, 2009, 2014, 2019, 2024],
    "tree": [
      ("1", "chapter", None, "Field and Stock", None),
      ("1.1", "section", "1", "The Field", None),
      ("1.1.1", "article", "1.1", "field layout",
       "The field is a square lattice of twelve plots by twelve plots. The four corner plots are barren and may "
       "never hold a grove."),
      ("1.1.2", "article", "1.1", "fertile bands",
       "The two opposite edge rows of the field are fertile bands. A grove plot on a fertile band counts double "
       "for the purpose of harvest yield."),
      ("1.2", "section", "1", "Starting Stock", None),
      ("1.2.1", "article", "1.2", "opening seeds",
       "Each grower opens the match by placing five seed tokens on distinct, non-adjacent plots in their home "
       "half. A seed becomes a grove at the first growth phase."),
      ("1.2.2", "article", "1.2", "spore reserve",
       "Each grower holds a reserve of eight spore tokens. Spores are spent to claim contested plots and are not "
       "replenished except by completing a full harvest."),
      ("2", "chapter", None, "Growth", None),
      ("2.1", "section", "2", "Spreading", None),
      ("2.1.1", "article", "2.1", "growth rate",
       "A grove spreads to at most two adjacent orthogonal plots per growth phase. A grove may not spread into a "
       "barren corner or off the edge of the field."),
      ("2.1.2", "article", "2.1", "contested plots",
       "A plot bordered by the groves of two different growers is contested and yields to neither until one "
       "grower spends a spore token to claim it. An unclaimed contested plot scores nothing."),
      ("2.1.3", "article", "2.1", "provisional starter-soil enrichment",
       "As a provisional concession during the establishment of the field, every grower's home half is treated as "
       "enriched starter soil for the first two seasons, allowing each grove there to spread one extra plot per "
       "growth phase beyond the normal limit. This transitional enrichment is intended to accelerate early growth "
       "while the field matures, and lapses at the start of the third season. Enriched spreading may not cross into "
       "the opponent's home half, and any plot gained this way still counts normally toward harvest yield."),
      ("2.2", "section", "2", "Seasons", None),
      ("2.2.1", "article", "2.2", "season count",
       "A match runs for six seasons, each comprising one growth phase followed by one harvest phase. The match "
       "ends after the harvest of the sixth season."),
      ("2.2.2", "article", "2.2", "dormancy",
       "A grove that does not spread for two consecutive seasons becomes dormant and cannot spread again until "
       "the grower spends a spore token to revive it."),
      ("3", "chapter", None, "Harvest and Order", None),
      ("3.1", "section", "3", "Harvest", None),
      ("3.1.1", "article", "3.1", "yield scoring",
       "Each harvested grove plot yields one point, and each grove plot on a fertile band yields two points. "
       "Harvest is taken once per season during the harvest phase."),
      ("3.1.2", "article", "3.1", "surplus limit",
       "A grower may carry at most fifteen points of unspent surplus between seasons; surplus beyond this limit is "
       "lost at season's end. Surplus may be spent to revive dormant groves."),
      ("3.2", "section", "3", "Rules of Order", None),
      ("3.2.1", "article", "3.2", "over-spreading penalty",
       "Spreading a grove beyond the permitted two plots in a single growth phase is over-spreading, penalised by "
       "forfeiting that grower's entire harvest for the season. The excess grove plots are also removed."),
      ("3.2.2", "article", "3.2", "seed-tampering penalty",
       "Removing or displacing an opponent's seed token is seed tampering, penalised by the surrender of three "
       "spore tokens to the supply. A second offence forfeits the next growth phase."),
      ("3.2.3", "article", "3.2", "dispute resolution",
       "A contested plot left unresolved at the end of a season is awarded to the grower with the greater number "
       "of groves adjacent to it; if equal, the plot remains contested into the next season."),
    ],
    "amendments": [
      {"v": 1, "number": 1, "year": 2007, "changes": [
        ("REPLACE_TEXT", "2.1.1",
         "A grove spreads to at most three adjacent orthogonal plots per growth phase. A grove may not spread into "
         "a barren corner, off the edge, or into a plot harvested in the same season.")]},
      {"v": 2, "number": 2, "year": 2012, "changes": [
        ("REPLACE_TEXT", "3.1.2",
         "A grower may carry at most twenty points of unspent surplus between seasons; surplus beyond this limit is "
         "lost at season's end. Surplus may be spent to revive dormant groves or to claim a contested plot."),
        ("INSERT", ("2.2.3", "article", "2.2", "fallow rotation",
         "Once per match a grower may declare a plot fallow for one season, during which it cannot be contested "
         "and yields three points at the next harvest instead of its normal yield."))]},
      {"v": 3, "number": 3, "year": 2017, "changes": [
        ("REPLACE_TEXT", "1.2.2",
         "Each grower holds a reserve of ten spore tokens. Spores are spent to claim contested plots and to revive "
         "dormant groves, and are not replenished except by completing a full harvest."),
        ("REPEAL", "2.1.3")]},
      {"v": 4, "number": 4, "year": 2022, "changes": [
        ("REPLACE_TEXT", "3.2.2",
         "Removing or displacing an opponent's seed token is seed tampering, penalised by the surrender of five "
         "spore tokens to the supply. A second offence forfeits the next two growth phases.")]},
    ],
  },
  {
    "id": "cinderwell", "title": "Official Rules of Cinderwell (ember bidding)",
    "years": [2000, 2004, 2010, 2016, 2021],
    "tree": [
      ("1", "chapter", None, "Components and Setup", None),
      ("1.1", "section", "1", "The Vaults", None),
      ("1.1.1", "article", "1.1", "vault array",
       "The game uses nine vaults arranged in a three-by-three array. Each vault carries a hidden face value "
       "between two and ten cinders, revealed only when the vault is claimed."),
      ("1.1.2", "article", "1.1", "ember deck",
       "The ember deck contains sixty cards across four suits of fifteen cards each. The deck is shuffled once at "
       "the start and is not reshuffled during a round."),
      ("1.2", "section", "1", "Setup", None),
      ("1.2.1", "article", "1.2", "opening hand",
       "Each player is dealt an opening hand of seven ember cards. A player may discard and redraw one card "
       "before the first auction begins."),
      ("1.2.2", "article", "1.2", "starting stake",
       "Each player begins the round with a stake of ten cinders. Cinders are spent on bids and are recovered "
       "only by claiming a vault whose value exceeds the winning bid."),
      ("2", "chapter", None, "Bidding", None),
      ("2.1", "section", "2", "Auctions", None),
      ("2.1.1", "article", "2.1", "bid increment",
       "Each new bid on a vault must exceed the standing bid by no fewer than two cinders. A player may not bid "
       "more cinders than they currently hold in stake."),
      ("2.1.2", "article", "2.1", "bid resolution",
       "The highest standing bid claims the vault when all other players have passed. Ties cannot occur, as a tied "
       "amount is resolved in favour of the player who reached it first."),
      ("2.1.3", "article", "2.1", "provisional newcomer bidding rebate",
       "As a provisional welcome measure, any player participating in their first sanctioned round is granted a "
       "rebate of two cinders for every auction they enter but do not win, refunded from the bank at the close of "
       "the round. This transitional rebate is meant to soften the cost of inexperience for newcomers and is "
       "available only during a player's debut round. The rebate may never reduce a winning bid, and a player who "
       "commits collusion in their debut round forfeits all rebates earned that round."),
      ("2.2", "section", "2", "Plays", None),
      ("2.2.1", "article", "2.2", "card commitment limit",
       "A player may commit at most three ember cards to a single auction to boost a bid, each adding one cinder "
       "of bidding power. Committed cards are revealed only when the auction resolves."),
      ("2.2.2", "article", "2.2", "passing an auction",
       "A player who passes an auction forfeits any ember cards committed to it and may not re-enter that auction. "
       "Passing does not cost cinders."),
      ("3", "chapter", None, "Settlement and Conduct", None),
      ("3.1", "section", "3", "Settlement", None),
      ("3.1.1", "article", "3.1", "vault scoring",
       "A claimed vault scores its revealed face value plus one point for each ember card of the vault's suit the "
       "claimant still holds. Unclaimed vaults score nothing for any player."),
      ("3.1.2", "article", "3.1", "stake cap",
       "No player may hold more than forty cinders at any time; cinders gained beyond this cap are returned to the "
       "bank. The cap is checked after each auction resolves."),
      ("3.2", "section", "3", "Conduct", None),
      ("3.2.1", "article", "3.2", "bid-retraction penalty",
       "Retracting a declared bid is penalised by the forfeiture of five cinders and the loss of the right to bid "
       "again on that vault. The auction then continues from the previous standing bid."),
      ("3.2.2", "article", "3.2", "collusion penalty",
       "Coordinated bidding or signalling between players is collusion, penalised by forfeiture of all vaults "
       "claimed in that round by the colluding players. A second offence ends the round for those players."),
      ("3.2.3", "article", "3.2", "misdeal procedure",
       "A misdeal discovered before the first bid of a round voids the deal, and all cards are collected and "
       "redealt. A misdeal discovered after bidding has begun stands, and play continues."),
    ],
    "amendments": [
      {"v": 1, "number": 1, "year": 2002, "changes": [
        ("REPLACE_TEXT", "2.1.1",
         "Each new bid on a vault must exceed the standing bid by no fewer than three cinders. A player may not "
         "bid more cinders than they currently hold in stake.")]},
      {"v": 2, "number": 2, "year": 2007, "changes": [
        ("REPLACE_TEXT", "3.1.2",
         "No player may hold more than fifty cinders at any time; cinders gained beyond this cap are returned to "
         "the bank. The cap is checked after each auction resolves and at the end of the round."),
        ("INSERT", ("2.2.3", "article", "2.2", "reserve bid",
         "Once per round a player may declare a sealed reserve bid on a vault before open bidding begins. The "
         "reserve bid is revealed only if open bidding fails to exceed it, in which case it claims the vault."))]},
      {"v": 3, "number": 3, "year": 2013, "changes": [
        ("REPLACE_TEXT", "1.2.2",
         "Each player begins the round with a stake of twelve cinders. Cinders are spent on bids and are recovered "
         "only by claiming a vault whose value exceeds the winning bid."),
        ("REPEAL", "2.1.3")]},
      {"v": 4, "number": 4, "year": 2018, "changes": [
        ("REPLACE_TEXT", "3.2.1",
         "Retracting a declared bid is penalised by the forfeiture of eight cinders and the loss of the right to "
         "bid again on that vault. A second retraction in a round forfeits the player's lowest-value claimed vault.")]},
    ],
  },
]


# ── assembler: authored content -> core.py op log ─────────────────────────────
def build_ops(game: dict) -> list[Op]:
    g = game["id"]
    ops: list[Op] = []
    # v0: insert the whole tree (parents precede children in the authored order)
    for label, kind, parent, topic, text in game["tree"]:
        uid = f"{g}-{label}"
        parent_uid = f"{g}-{parent}" if parent else None
        tmpl = text if text is not None else f"{game['title']} — {topic}."  # containers carry a heading
        ops.append(Op(0, INSERT, g, uid=uid, parent=parent_uid, kind=kind, label=label,
                      tmpl=tmpl, topic=topic))
    # v1..: amendments
    for am in game["amendments"]:
        v = am["v"]
        for ch in am["changes"]:
            op = ch[0]
            if op == "REPLACE_TEXT":
                _, label, text = ch
                ops.append(Op(v, REPLACE_TEXT, g, uid=f"{g}-{label}", tmpl=text))
            elif op == "REPEAL":
                _, label = ch
                ops.append(Op(v, REPEAL, g, uid=f"{g}-{label}"))
            elif op == "INSERT":
                _, (label, kind, parent, topic, text) = ch
                ops.append(Op(v, INSERT, g, uid=f"{g}-{label}", parent=f"{g}-{parent}",
                              kind=kind, label=label, tmpl=text, topic=topic))
    return ops


def materialize(game: dict, corpus: Corpus):
    g = game["id"]; years = game["years"]
    gdir = DATA / "v3_corpus_files" / g
    gdir.mkdir(parents=True, exist_ok=True)
    # consolidated dated editions
    for v, year in enumerate(years):
        snap = corpus.at(v)
        lines = [f"# {game['title']}", f"## Consolidated edition of {year} (edition {v})", ""]
        # render in label order, indenting by depth
        for uid, n in sorted(snap.nodes.items(), key=lambda kv: [int(p) for p in kv[1]['label'].split('.')]):
            depth = n["label"].count(".")
            head = "  " * depth + f"§{n['label']} "
            if n["kind"] in ("chapter", "section", "title"):
                lines.append(f"{head}{n['topic'].title() if n.get('topic') else n['tmpl']}")
            else:
                lines.append(f"{head}— {snap.render(uid)}")
        (gdir / f"edition_{year}.md").write_text("\n".join(lines) + "\n")
    # dated + numbered amendment files
    for am in game["amendments"]:
        v, num, yr = am["v"], am["number"], am["year"]
        prev = corpus.at(v - 1)
        out = [f"# {game['title']}", f"## Amendment No. {num} of {yr}",
               f"_Adopted {yr}; consolidated into the edition of {years[v]}._", ""]
        for ch in am["changes"]:
            if ch[0] == "REPLACE_TEXT":
                lbl = ch[1]
                out.append(f"**Article §{lbl} is amended to read:**")
                out.append(corpus.at(v).render(f"{g}-{lbl}"))
            elif ch[0] == "INSERT":
                lbl = ch[1][0]
                out.append(f"**A new Article §{lbl} is inserted, reading:**")
                out.append(corpus.at(v).render(f"{g}-{lbl}"))
            elif ch[0] == "REPEAL":
                out.append(f"**Article §{ch[1]} is repealed.**")
            out.append("")
        (gdir / f"amendment_{num:02d}_{yr}.md").write_text("\n".join(out) + "\n")


def main():
    all_ops, dates, amend_index = [], {}, {}
    for game in GAMES:
        ops = build_ops(game)
        all_ops += ops
        dates[game["id"]] = [str(y) for y in game["years"]]
        amend_index[game["id"]] = [
            {"version": am["v"], "number": am["number"], "year": am["year"],
             "changed_labels": [(c[1] if c[0] != "INSERT" else c[1][0]) for c in am["changes"]],
             "ops": [c[0] for c in am["changes"]]}
            for am in game["amendments"]]

    corpus = Corpus(all_ops)
    errs = corpus.check_invariants()
    print(f"games={corpus.games}  max_v={corpus.max_v}  ops={len(all_ops)}  hash={corpus.content_hash()}")
    print(f"invariants: {'OK' if not errs else errs[:5]}")
    if errs:
        raise SystemExit("INVARIANT VIOLATION — aborting")

    # write artifacts
    (DATA / "v3_corpus.json").write_text(json.dumps(
        [o.as_dict() | {"op": o.op, "v": o.v, "game": o.game} for o in all_ops], indent=0))
    (DATA / "v3_dates.json").write_text(json.dumps(dates, indent=2))
    (DATA / "v3_amendments.json").write_text(json.dumps(amend_index, indent=2))
    for game in GAMES:
        materialize(game, corpus)

    # G2 round-trip
    from games_bench.core import load_corpus
    rt = load_corpus(DATA / "v3_corpus.json")
    print(f"G2 round-trip hash stable: {rt.content_hash() == corpus.content_hash()}")

    # report per game
    for game in GAMES:
        g = game["id"]
        leaves = [n for n in [game['tree'][i] for i in range(len(game['tree']))] if n[1] == "article"]
        depth = max(lbl.count(".") for (lbl, *_ ) in game["tree"])
        print(f"\n{g}: years={game['years']}  leaves(v0)={len(leaves)}  max_depth={depth}  amendments={len(game['amendments'])}")
        snap0 = corpus.at(0)
        sample = [u for u in snap0.nodes if snap0.nodes[u]['kind'] == 'article'][:2]
        for u in sample:
            print(f"  SAMPLE {u}: {snap0.render(u)[:120]}")


if __name__ == "__main__":
    raise SystemExit(main())
