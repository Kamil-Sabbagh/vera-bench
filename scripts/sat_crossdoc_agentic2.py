#!/usr/bin/env python3
"""Cross-document scoping — the FAIR ablation the reviewers demanded.

Two fixes over sat_crossdoc_agentic.py:
  1. STRONG agent: ReAct with a 'Thought' scratchpad (max_tokens=250), an explicit decomposition
     hint ("first find which Code GOVERNS the rulebook, then look up that Code's rule"), clause IDs
     IN the snippets, and up to 8 self-directed searches. (The prior agent was hobbled: 60-token
     one-line outputs, no planning, IDs stripped.)
  2. INDUCED-membership structured baseline: the structured system must itself EXTRACT the
     membership relation from roster clauses (parse "The {Fed} Code governs: R1, R2, ...") and the
     sanction value from text — the SAME information the agent must find — then answer by traversal.
     The previous 'structured index' read the federation index from the gold tuple (an oracle); we
     keep that only as a labeled CEILING.

Compared per query: single-shot flat-RAG (recall) · STRONG agent (accuracy) · induced-membership
structured (extracts rosters from text) · gold-edge oracle (ceiling). Multi-seed with CIs.
Run: python scripts/sat_crossdoc_agentic2.py [--model gpt-4o --seeds 3 --F 8 --K 5]
Writes games_bench/data/sat_crossdoc_agentic2.json
"""
from __future__ import annotations
import sys, re, json, argparse, random
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.evaluate import make_encoder
from games_bench.v4h_probes import ask, is_error
from scripts.sat_crossdoc_probe import build_corpus, value_in, FEDS

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "games_bench" / "data" / "sat_crossdoc_agentic2.json"

STRONG_SYS = (
    "You answer questions about a large corpus of SEPARATE rulebooks by searching it. IMPORTANT: a "
    "rule in one rulebook often defers, by concept, to a rule defined in ANOTHER document — a shared "
    "'Code' (a league/board/union) that governs several member rulebooks. To resolve such a reference:\n"
    "  STEP 1: find which Code GOVERNS the rulebook named in the question (search for its roster / "
    "members / 'governs').\n"
    "  STEP 2: look up THAT Code's rule (e.g. its standard sanction) and read the value.\n"
    "Each turn, write a brief 'Thought:' reasoning about what you still need, then ONE action line:\n"
    "  SEARCH: <query>     or     ANSWER: <final answer, including the number of points>\n"
    "Use several searches if needed; do not answer until you have identified the governing Code AND its value.")


def induced_membership(clauses):
    """Extract membership (rbk->fed) and (fed->value) FROM ROSTER/SANCTION TEXT — no gold tuples."""
    rbk_fed, fed_val = {}, {}
    for (uid, text, kind, _f, _r) in clauses:
        if kind == "roster":
            fed = uid.split("/")[0]
            m = re.search(r"governs the following member rulebooks:\s*(.+?)\.", text)
            if m:
                for r in [x.strip() for x in m.group(1).split(",")]:
                    rbk_fed[r] = fed
        elif kind == "sanction":
            fed = uid.split("/")[0]
            wm = re.search(r"deduction of (\w+) points", text)
            if wm:
                fed_val[fed] = wm.group(1)
    return rbk_fed, fed_val


def strong_agent(model, q0, search, maxsearch):
    transcript = f"Question: {q0}\n"
    used = 0
    for _ in range(maxsearch):
        out = ask(model, STRONG_SYS, transcript + "\n(Your move — Thought then SEARCH: or ANSWER:)", max_tokens=250)
        if is_error(out):
            break
        a = re.search(r"ANSWER:\s*(.+)", out, re.I | re.S)
        s = re.search(r"SEARCH:\s*(.+)", out, re.I)
        if a and (not s or a.start() < s.start()):
            return a.group(1).strip(), used
        used += 1
        query = s.group(1).strip().splitlines()[0] if s else q0
        hits = search(query)
        transcript += f"\nThought+Action: SEARCH: {query}\nResults:\n" + \
            "\n".join(f"  [{u}] {t}" for u, t in hits) + "\n"
    fout = ask(model, STRONG_SYS, transcript + "\nGive your final answer now: ANSWER: <penalty with the number>.", max_tokens=120)
    if is_error(fout):
        return None, used
    fa = re.search(r"ANSWER:\s*(.+)", fout, re.I | re.S)
    return (fa.group(1) if fa else fout).strip(), used


def run(model="gpt-4o", seeds=3, F=8, K=5, maxsearch=8, k=8):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    per_seed = {"flat": [], "agent": [], "induced": [], "oracle": [], "searches": []}
    for seed in range(seeds):
        clauses, rbk_fed_gold, fed_val_gold = build_corpus(F, K, random.Random(seed))
        uids = [c[0] for c in clauses]; texts = [c[1] for c in clauses]
        txt = dict(zip(uids, texts)); M = enc(texts, qp=pp)
        rbk_fed_ind, fed_val_ind = induced_membership(clauses)   # extracted from text
        members = [c for c in clauses if c[2] == "tamper"]

        def search(q, _M=M, _uids=uids, _txt=txt):
            order = np.argsort(-(_M @ enc([q], qp=qp)[0]))[:k]
            return [(_uids[i], _txt[_uids[i]]) for i in order]

        flat = agent = induced = oracle = 0; ns = []
        for (_u, _t, _kd, f, r) in members:
            v = fed_val_gold[f]; q0 = f"What is the penalty for tampering under the {r} rules?"
            flat += int(any(value_in(t, v) for _x, t in search(q0)))
            oracle += int(value_in(txt[f"{FEDS[f]}/sanction"], v))            # gold-edge ceiling
            # induced structured: extract membership+value from text, then traverse
            fed = rbk_fed_ind.get(r); val_word = fed_val_ind.get(fed)
            induced += int(val_word is not None and value_in(f"{val_word} points", v))
            ans, used = strong_agent(model, q0, search, maxsearch)
            agent += int(ans is not None and value_in(ans, v)); ns.append(used)
        n = len(members)
        per_seed["flat"].append(100 * flat / n); per_seed["agent"].append(100 * agent / n)
        per_seed["induced"].append(100 * induced / n); per_seed["oracle"].append(100 * oracle / n)
        per_seed["searches"].append(float(np.mean(ns)))
        print(f"  seed {seed}: flat={100*flat//n}% strong-agent={100*agent//n}% "
              f"induced-struct={100*induced//n}% oracle={100*oracle//n}% (mean searches {np.mean(ns):.1f})")

    def stat(key):
        a = per_seed[key]; m = float(np.mean(a))
        lo, hi = (min(a), max(a)) if len(a) > 1 else (m, m)
        return m, lo, hi
    print(f"\nCross-document FAIR ablation — model={model}, {seeds} seeds, F={F} K={K}, "
          f"strong agent (≤{maxsearch} searches, ReAct+decomposition, IDs in snippets)\n")
    for key, lab in [("flat", "single-shot flat-RAG (recall)"), ("agent", "STRONG agent (accuracy)"),
                     ("induced", "induced-membership structured (extracts rosters)"),
                     ("oracle", "gold-edge oracle (ceiling)")]:
        m, lo, hi = stat(key)
        print(f"  {lab:<46} {m:.0f}%  [{lo:.0f}-{hi:.0f}]")
    OUT.write_text(json.dumps({"model": model, "seeds": seeds, "F": F, "K": K, "maxsearch": maxsearch,
                               "k": k, "per_seed": per_seed}, indent=2))
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--F", type=int, default=8); ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--maxsearch", type=int, default=8); ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    run(a.model, a.seeds, a.F, a.K, a.maxsearch, a.k)
