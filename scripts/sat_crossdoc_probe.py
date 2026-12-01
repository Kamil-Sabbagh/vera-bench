#!/usr/bin/env python3
"""Cross-DOCUMENT implicit reference probe — the last untested variant.

Unlike the rest of the benchmark (references are within a single rulebook, so extraction is
document-local and a frontier LLM resolves them ~100%), here a clause in one rulebook defers, BY
CONCEPT, to a rule defined in ANOTHER document — like a local regulation citing a framework code.

Structure (a "federation"):
  * F federations; each has a MASTER CODE defining a unique 'standard sanction' value (word-number).
  * Each federation has K member rulebooks; each member's tampering clause says only
    "penalised by the standard sanction" — NO value, NO federation named in that clause.
  * Membership (which rulebook belongs to which federation) is stated ONLY in the master code's
    ROSTER clause ("the {Fed} Code governs: R1, R2, ..."). So the answer to "penalty for tampering
    in rulebook R" requires: find R's federation (via a roster naming R) -> read that federation's
    sanction value. A cross-document, scoping-dependent resolution.

Query (no federation given): "What is the penalty for tampering under the {R} rules?"
Gold value: R's federation's standard-sanction value (the MASTER sanction clause carries it).

We measure RECALL-IN-CONTEXT (does the gold value clause land in the budget?) for:
  single-shot flat-RAG@k : top-k by similarity over the WHOLE corpus          (the naive baseline)
  agentic 2-hop (proxy)  : retrieve the roster naming R, then that fed's sanction (is roster
                           retrievable? -> whether an iterative RAG agent COULD solve it)
  structured index       : membership + sanction edges -> exact                (the graph)
Deterministic; no LLM. Honest question: does flat-RAG fail in a NON-artifact way, and is the gap
closed cheaply (by an agentic retriever), or only by structure?

Run: python scripts/sat_crossdoc_probe.py [--F 8 --K 5 --kmax 20]
"""
from __future__ import annotations
import sys, argparse, collections, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4_score2 import NUM_WORDS
WORD = {v: k for k, v in NUM_WORDS.items()}

FEDS = ["Northern League", "Coastal Union", "Highland Circuit", "Riverlands Board",
        "Desert Assembly", "Forest Convocation", "Island Synod", "Plains Federation",
        "Marsh Concord", "Summit Council"]
RBKS = ["embermoot", "saltreach", "loomhaven", "quillmark", "verdance", "tideglass", "cogfair",
        "brackenmoot", "driftspar", "gravelast", "inkfen", "thornmoot", "ashvale", "brinemoor",
        "dewfell", "fennwick", "gorsehill", "quernside", "tarnwick", "vetchmoor", "woldsea",
        "yarrowmere", "cinderhold", "duskwater", "elmgarth", "frostmere", "glimmerfen", "hollowmere",
        "ironvale", "juniper", "kelpmoor", "larkspur", "mossgate", "nettlebed", "oxbow", "pinefell",
        "reedmarsh", "sedgewick", "thistledown", "umberfen"]


def build_corpus(F, K, rng):
    """Return clauses [(uid, text, kind, fed_idx, rbk)] and gold map rbk->value."""
    clauses = []
    rbk_fed = {}
    fed_val = {}
    vals = rng.sample(range(2, 16), F)
    rb_iter = iter(RBKS)
    for f in range(F):
        fed = FEDS[f]; v = vals[f]; fed_val[f] = v
        members = [next(rb_iter) for _ in range(K)]
        for r in members:
            rbk_fed[r] = f
        # master code: sanction (carries the VALUE), roster (carries MEMBERSHIP), distractor
        clauses.append((f"{fed}/sanction",
                        f"Under the {fed} Code, the standard sanction for a breach is the deduction "
                        f"of {WORD[v]} points from the offender's tally.", "sanction", f, None))
        clauses.append((f"{fed}/roster",
                        f"The {fed} Code governs the following member rulebooks: "
                        f"{', '.join(members)}.", "roster", f, None))
        clauses.append((f"{fed}/scope",
                        f"The {fed} Code sets common procedure, eligibility, and appeals for its members.",
                        "distractor", f, None))
        for r in members:
            # the implicit cross-document reference: no value, no federation named here
            clauses.append((f"{r}/tamper",
                            f"In the {r} rules, tampering with a rival's entry is a breach, "
                            f"penalised by the standard sanction.", "tamper", f, r))
            clauses.append((f"{r}/scoring",
                            f"In the {r} rules, each completed entry scores points toward the seasonal title.",
                            "distractor", f, r))
            clauses.append((f"{r}/entry",
                            f"The {r} rules open entry to all registered competitors in good standing.",
                            "distractor", f, r))
    return clauses, rbk_fed, fed_val


def value_in(text, v):
    t = (text or "").lower()
    return f"{WORD[v]} point" in t or f"{v} point" in t


def run(F=8, K=5, kmax=20, seed=0):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    rng = random.Random(seed)
    clauses, rbk_fed, fed_val = build_corpus(F, K, rng)
    uids = [c[0] for c in clauses]; texts = [c[1] for c in clauses]
    kind = {c[0]: c[2] for c in clauses}
    M = enc(texts, qp=pp)
    members = [c for c in clauses if c[2] == "tamper"]
    txt_of = dict((c[0], c[1]) for c in clauses)
    ks = [k for k in (1, 5, 10, 20, 50) if k <= max(kmax, len(uids))]
    flat = {k: [0, 0] for k in ks}             # recall of the VALUE clause in flat top-k (raw query)
    roster = {k: [0, 0] for k in ks}           # roster in top-k under RAW query
    roster_rf = {k: [0, 0] for k in ks}        # roster in top-k under a REFORMULATED query
    agentic = {k: [0, 0] for k in ks}          # end-to-end agentic 2-hop success
    struct = [0, 0]
    rosters = [c for c in clauses if c[2] == "roster"]
    sancts = [c for c in clauses if c[2] == "sanction"]
    for (_uid, _t, _kind, f, r) in members:
        v = fed_val[f]
        gold_sanction = f"{FEDS[f]}/sanction"; gold_roster = f"{FEDS[f]}/roster"
        q = f"What is the penalty for tampering under the {r} rules?"
        order = list(np.argsort(-(M @ enc([q], qp=qp)[0])))
        ranked = [uids[i] for i in order]
        # REFORMULATED hop-1 query an agent would issue to find membership
        q_rf = f"Which league or code governs the {r} rules as a member rulebook?"
        order_rf = list(np.argsort(-(M @ enc([q_rf], qp=qp)[0])))
        ranked_rf = [uids[i] for i in order_rf]
        for k in ks:
            flat[k][0] += 1; flat[k][1] += int(gold_sanction in ranked[:k])
            roster[k][0] += 1; roster[k][1] += int(gold_roster in ranked[:k])
            roster_rf[k][0] += 1; roster_rf[k][1] += int(gold_roster in ranked_rf[:k])
            # agentic 2-hop: hop1 find a roster (in reformulated top-k) whose text NAMES r ->
            # identify its federation; hop2 fetch that federation's sanction -> check value.
            ok = 0
            hop1 = [u for u in ranked_rf[:k] if kind.get(u) == "roster" and f" {r}" in (txt_of[u] + " ")
                    or kind.get(u) == "roster" and r in txt_of[u]]
            if hop1:
                fed_name = hop1[0].split("/")[0]
                sanc_uid = f"{fed_name}/sanction"
                ok = int(value_in(txt_of.get(sanc_uid, ""), v))   # hop2: fed-specific sanction lookup
            agentic[k][0] += 1; agentic[k][1] += ok
        struct[0] += 1; struct[1] += int(value_in(txt_of[gold_sanction], v))
    P = lambda x: f"{100*x[1]//x[0]}%" if x[0] else "—"
    n = len(members); ncl = len(uids)
    print(f"Cross-document implicit reference probe — {F} federations x {K} rulebooks "
          f"= {n} member queries over {ncl} clauses (no LLM)\n")
    print(f"{'system':<34}{'recall of the gold VALUE clause':>34}")
    print("-" * 70)
    print(f"{'single-shot flat-RAG (value clause)':<38}" + "".join(f" @{k}:{P(flat[k]):>4}" for k in ks))
    print(f"{'  roster recall, RAW query':<38}" + "".join(f" @{k}:{P(roster[k]):>4}" for k in ks))
    print(f"{'  roster recall, REFORMULATED query':<38}" + "".join(f" @{k}:{P(roster_rf[k]):>4}" for k in ks))
    print(f"{'AGENTIC 2-hop (reformulate->roster->sanction)':<38}" + "".join(f" @{k}:{P(agentic[k]):>4}" for k in ks))
    print(f"{'structured index (membership+sanction)':<38}{P(struct):>9}")
    print("\nReading:")
    print(" • single-shot flat-RAG can't reach the cross-doc value clause at realistic k.")
    print(" • RAW-query roster recall low -> naive 2-hop also fails; but REFORMULATED-query roster")
    print("   recall shows whether an AGENT that rewrites the query can find the membership clause.")
    print(" • AGENTIC 2-hop = end-to-end (reformulate->find roster naming R->fetch that fed's sanction).")
    print("   If this is high, an iterative RAG agent closes the gap (structure = efficiency, not capability).")
    print("   If it stays low, cross-document implicit scoping is a genuine retrieval-hard setting.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--F", type=int, default=8)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--kmax", type=int, default=20)
    args = ap.parse_args()
    run(args.F, args.K, args.kmax)
