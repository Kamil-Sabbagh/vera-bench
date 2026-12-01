#!/usr/bin/env python3
"""REAL agentic baseline for the cross-document scoping setting (replaces the deterministic
simulation in sat_crossdoc_probe). A frontier LLM runs a ReAct-style loop: it issues its OWN
search queries over the corpus (we return top-k clause snippets), decides when to stop, and
answers. No reformulation is hardcoded — the agent must discover the federation→sanction path.

Compared: single-shot flat-RAG (one search = raw query, then answer) vs the agent vs the
structured index (exact, given membership+sanction edges). Answer scored deterministically by
value containment. Reports accuracy AND cost (mean #searches / LLM calls) — the efficiency axis
the reviewers said was unmeasured.

Run: python scripts/sat_crossdoc_agentic.py [--model gpt-4o --F 8 --K 5 --maxsearch 3 --k 5]
Writes games_bench/data/sat_crossdoc_agentic.json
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
OUT = REPO / "games_bench" / "data" / "sat_crossdoc_agentic.json"

SYS = ("You answer questions about a large corpus of separate rulebooks by SEARCHING it. A rule in "
       "one rulebook may defer, by concept, to a rule defined in ANOTHER document (e.g. a shared "
       "code). Reply with EXACTLY one line:\n"
       "SEARCH: <a search query>     (retrieve clause snippets; you may search multiple times)\n"
       "ANSWER: <your final concise answer>\n"
       "Search as many times as needed to follow cross-document references before answering.")


def run(model="gpt-4o", F=8, K=5, maxsearch=3, k=5, seed=0):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    clauses, rbk_fed, fed_val = build_corpus(F, K, random.Random(seed))
    uids = [c[0] for c in clauses]; texts = [c[1] for c in clauses]
    txt = dict(zip(uids, texts)); M = enc(texts, qp=pp)
    members = [c for c in clauses if c[2] == "tamper"]

    def search(q):
        order = np.argsort(-(M @ enc([q], qp=qp)[0]))[:k]
        return [(uids[i], texts[i]) for i in order]

    rows = []
    flat = [0, 0]; agent = [0, 0]; struct = [0, 0]; nsearch = []
    for (_u, _t, _kd, f, r) in members:
        v = fed_val[f]; gold_sanc = f"{FEDS[f]}/sanction"
        q0 = f"What is the penalty for tampering under the {r} rules?"
        # single-shot flat-RAG: one search on the raw query, answer from those snippets
        snips = search(q0)
        flat[0] += 1; flat[1] += int(any(value_in(t, v) for _u2, t in snips))
        # structured index: traverse membership+sanction (exact)
        struct[0] += 1; struct[1] += int(value_in(txt[gold_sanc], v))
        # REAL agent: ReAct loop, model writes its own searches. Fair budget; a SEARCH on the
        # final step is honored (retrieve) and THEN the agent is asked once more to answer, so a
        # cut-off SEARCH is never mis-scored as the answer.
        transcript = f"Question: {q0}\n"
        ans = None; used = 0
        for step in range(maxsearch):
            out = ask(model, SYS, transcript + "\nDecide your next action (SEARCH: ... or ANSWER: ...).", max_tokens=60)
            if is_error(out):
                break
            line = next((l for l in out.strip().splitlines() if l.strip()), "")
            m = re.match(r"\s*SEARCH:\s*(.+)", line, re.I)
            a = re.match(r"\s*ANSWER:\s*(.+)", line, re.I)
            if a:
                ans = a.group(1).strip(); break
            q = (m.group(1).strip() if m else q0)        # if it neither SEARCHed nor ANSWERed, search the query
            used += 1
            hits = search(q)
            transcript += f"\nSEARCH: {q}\nResults:\n" + "\n".join(f"  - {t}" for _u2, t in hits) + "\n"
        if ans is None:                                  # dedicated final-answer turn (never a stray SEARCH)
            fout = ask(model, SYS, transcript + "\nBased ONLY on the results above, give your final answer now. "
                       "Reply exactly: ANSWER: <the penalty, including the number of points>.", max_tokens=60)
            if not is_error(fout):
                fa = re.search(r"ANSWER:\s*(.+)", fout, re.I)
                ans = (fa.group(1) if fa else fout).strip()
        ok = int(ans is not None and value_in(ans, v))
        agent[0] += 1; agent[1] += ok; nsearch.append(used)
        rows.append({"rulebook": r, "fed": FEDS[f], "gold_value": v, "agent_answer": ans,
                     "agent_ok": ok, "searches": used, "flat_recall": int(any(value_in(t, v) for _x, t in snips))})

    P = lambda x: f"{100*x[1]//x[0]}% ({x[1]}/{x[0]})" if x[0] else "—"
    print(f"Cross-document REAL agentic baseline — model={model}, {len(members)} queries, "
          f"max {maxsearch} searches, k={k}\n")
    print(f"  single-shot flat-RAG (answer recall) : {P(flat)}")
    print(f"  REAL agentic loop (answer accuracy)  : {P(agent)}   mean searches={np.mean(nsearch):.2f}")
    print(f"  structured index (exact, given edges): {P(struct)}   (1 traversal, 0 LLM calls)")
    print("\nCost (efficiency axis): the agent uses ~{:.1f} LLM calls/query (1 per search + 1 answer); "
          "the structured index uses 0 LLM calls at query time.".format(np.mean(nsearch) + 1))
    OUT.write_text(json.dumps({"model": model, "F": F, "K": K, "maxsearch": maxsearch, "k": k,
                               "flat": flat, "agent": agent, "struct": struct,
                               "mean_searches": float(np.mean(nsearch)), "rows": rows}, indent=2))
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o"); ap.add_argument("--F", type=int, default=8)
    ap.add_argument("--K", type=int, default=5); ap.add_argument("--maxsearch", type=int, default=3)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    run(a.model, a.F, a.K, a.maxsearch, a.k)
