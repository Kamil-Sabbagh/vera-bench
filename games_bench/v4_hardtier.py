#!/usr/bin/env python3
"""HARD-TIER difficulty ladder — themed invented-game rulebooks that scale two levers
together to separate a frontier LLM (full-dump) from a version-aware structured resolver.

  H = reference-chain hops  : award -> ... -> value, EXPLICIT "section X.Y.Z" refs, so the
                              transitive structured systems (iter/induced/oracle) parse and
                              traverse them while FAIR+ (1-hop) cannot reach the terminal.
  A = amendments-on-target  : the terminal value is revised A times over dated editions;
                              "as of year Y" requires resolving the in-force version.

Each game emits the SAME schema the rest of the pipeline understands (tree / amendments /
refs / lineage / questions), so v4_pilot.build_ops, core.Corpus, v4_games.derive_gold and
the v4h_eval reference systems all work unchanged. The chain is built so retrieval lands on
the ENTRY (award) clause and the answer (a points value) lives only at the TERMINAL clause;
distractor clauses reuse the terminal phrasing so name-matching cannot shortcut the chain.

Gold is a deterministic function of the log (build-time verify() asserts it).
"""
from __future__ import annotations
import random
from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import NUM_WORDS   # the audited value-accept recognises these words

WORD = {v: k for k, v in NUM_WORDS.items()}   # int -> number-word (guaranteed scorer-recognised)
VALMIN, VALMAX = 2, 16                         # all present in NUM_WORDS -> paraphrase-tolerant

# (key, activity, item, actor, award)
THEMES = [
    ("embermoot", "ember-tending", "ember", "tender", "Ember Laurel"),
    ("saltreach", "salt-panning", "pan", "panner", "Salt Crown"),
    ("loomhaven", "tapestry-weaving", "skein", "weaver", "Loom Wreath"),
    ("quillmark", "scriptorium contest", "folio", "scribe", "Quill Prize"),
    ("verdance", "hive-keeping", "frame", "keeper", "Verdant Cup"),
    ("tideglass", "glass-blowing", "vial", "blower", "Tide Medal"),
    ("cogfair", "clockwork trials", "gear", "wright", "Cog Trophy"),
    ("brackenmoot", "fern-foraging", "frond", "forager", "Bracken Garland"),
    ("driftspar", "kite-racing", "kite", "flier", "Drift Pennant"),
    ("gravelast", "stone-stacking", "cairn", "stacker", "Gravel Standard"),
    ("inkfen", "ink-making", "flask", "inkmaker", "Ink Chalice"),
    ("thornmoot", "rose-pruning", "stem", "pruner", "Thorn Diadem"),
]

TIERS = [("T0", 2, 4), ("T1", 3, 6), ("T2", 4, 8), ("T3", 5, 10), ("T4", 6, 12)]
N_PER_TIER = 24
SEED = 20260623
MAX_HOPS = max(H for _l, H, _A in TIERS)        # runner raises traverse cap to this


def _mk_hard_game(tier, H, A, idx, rng):
    key, activity, item, actor, award = THEMES[idx % len(THEMES)]
    gid = f"hard{H}a{A}_{idx}"                    # globally unique across the ladder
    name = key.capitalize()

    # editions 0..A ; amendment j takes effect at edition j (j=1..A)
    n_ed = A + 1
    years = [rng.randint(1990, 2004)]
    for _ in range(n_ed - 1):
        years.append(years[-1] + rng.randint(3, 6))

    # values are NUMBER-WORDS (the audited value-accept is paraphrase-tolerant only for
    # words anchored to their noun; bare digits fall through to a rigid span). A+1 distinct
    # terminal versions; distractors may overlap (harmless — they sit off the chain).
    D = max(3, H)
    term_vals = rng.sample(range(VALMIN, VALMAX + 1), A + 1)
    distractor_vals = [rng.choice(range(VALMIN, VALMAX + 1)) for _ in range(D)]

    chain = [f"3.1.{k}" for k in range(1, H + 2)]    # 3.1.1 .. 3.1.(H+1)
    entry, terminal = chain[0], chain[-1]

    tree = [("3", "chapter", None, "chapter 3", None),
            ("3.1", "section", "3", "the championship valuation", None),
            ("3.2", "section", "3", "miscellaneous scoring notes", None)]

    def terminal_text(val):
        return f"Each {item} is worth {WORD[val]} points under this rule."

    # entry (award) clause -> chain[1]; intermediates -> next; terminal holds the value
    if H == 0:
        tree.append((entry, "article", "3.1", f"the {award}", terminal_text(term_vals[0])))
    else:
        tree.append((entry, "article", "3.1", f"the {award}",
                     f"The {award} awarded to the champion is the figure fixed by the "
                     f"valuation set out in section {chain[1]}."))
        for i in range(1, H):
            tree.append((chain[i], "article", "3.1", "valuation reference",
                         f"The valuation referred to is the one established in section {chain[i + 1]}."))
        tree.append((terminal, "article", "3.1", f"{item} value", terminal_text(term_vals[0])))

    # distractor clauses in 3.2 reuse the terminal phrasing (name-match traps)
    for j, dv in enumerate(distractor_vals):
        tree.append((f"3.2.{j + 1}", "article", "3.2", "alternate scoring note", terminal_text(dv)))

    # amendments: revise the terminal value at editions 1..A (log records no value)
    amendments = [{"number": j, "year": years[j], "v": j,
                   "changes": [("REPLACE_TEXT", terminal, terminal_text(term_vals[j]))]}
                  for j in range(1, A + 1)]

    # typed reference edges along the chain (oracle); text carries the same "section X" so
    # the induced/iter text parsers recover them
    refs = [(chain[i], chain[i + 1], "fixed by the valuation in") for i in range(H)]

    # one temporal_multi_hop question: as of a MIDDLE edition (forces version resolution),
    # naming the entry concept (award), never the terminal
    estar = rng.randint(1, A - 1) if A >= 2 else A
    asked_year = years[estar] + 1
    q = {"category": "temporal_multi_hop", "target": terminal, "pointer": entry,
         "as_of": asked_year, "_tmpl": 0, "_n_amend": A, "_hops": H, "tier": tier,
         "query": (f"In {name}, under the rules in force in {asked_year}, what is the value "
                   f"on which the {award} is based?")}

    return {"id": gid, "title": f"Official Rules of {name} ({activity})", "years": years,
            "tree": tree, "amendments": amendments, "refs": refs, "lineage": [],
            "questions": [q],
            "_struct": {"tier": tier, "H": H, "A": A, "entry": entry, "terminal": terminal,
                        "estar": estar, "gold_value": WORD[term_vals[estar]]}}


def build_hard_games(tier, H, A, n=N_PER_TIER, seed=SEED):
    """n themed hard games for one (tier, H, A) cell."""
    games = []
    for idx in range(n):
        rng = random.Random((seed * 1000003 + hash((tier, H, A, idx))) & 0x7FFFFFFF)
        games.append(_mk_hard_game(tier, H, A, idx, rng))
    return games


def verify(games):
    """Assert the derived gold equals the constructed terminal value at the asked date."""
    bad = []
    for game in games:
        corpus = Corpus(build_ops(game))
        for q in game["questions"]:
            _v, gold = derive_gold(game, corpus, q)
            want = str(game["_struct"]["gold_value"])
            if want not in gold:
                bad.append((game["id"], want, gold))
    return bad


if __name__ == "__main__":
    for (tier, H, A) in TIERS:
        gs = build_hard_games(tier, H, A)
        bad = verify(gs)
        print(f"{tier}: H={H} A={A}  {len(gs)} games  gold-verify {'OK' if not bad else f'FAIL {bad[:2]}'}")
