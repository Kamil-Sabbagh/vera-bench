#!/usr/bin/env python3
"""Wedge-question generator + LLM filter (v2 — TPM-safe, scale-honest).

Find questions that REQUIRE structure: the full-context LLM fails, the structured resolver
solves by construction. Generic "harder" (more hops/amendments) does NOT beat the LLM; the
measured failure is EXACT COMPUTATION AT SCALE. So:

  AGG  (cross-corpus aggregation): give the LLM the COMPACT AMENDMENT LEDGER of N games (all
       the facts it needs, ~70 tokens/game so it fits the TPM cap AND scales to many games),
       let it reason step-by-step, and test whether it computes the exact aggregate. This
       isolates *computation* — not retrieval, not context size.
  SUPER/PROV (single-game event reasoning): dump ONLY the named game; the LLM has every fact.

The LLM gets chain-of-thought room (its best shot); a failure is therefore a genuine
computation/bookkeeping failure. Gold is deterministic from the event-log.

Run: python scripts/wedge_probe.py [n_games]   (writes /tmp/wedge_probe.json)
"""
from __future__ import annotations
import json, sys, re, time, collections, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_gen import build_games
from games_bench.v4_pilot import build_ops
from games_bench.core import Corpus
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

LLM = "gpt-4o"
COT = ("Work step by step if you need to, then end with a single line exactly of the form "
       "'ANSWER: <your answer>'.")


def _name(g):
    return g["id"].capitalize()


def _stats(game, corpus):
    years = game["years"]
    apr = collections.Counter()
    for am in game["amendments"]:
        for ch in am["changes"]:
            apr[ch[1] if ch[0] != "INSERT" else ch[1][0]] += 1
    return {"n_amend": len(game["amendments"]), "n_editions": len(years),
            "apr": apr, "max_rule_amend": max(apr.values()) if apr else 0, "years": years}


def build_corpus(n):
    out = []
    for g in build_games(family="a")[:n]:
        c = Corpus(build_ops(g))
        out.append((g, c, _stats(g, c)))
    return out


def ledger(built):
    """Compact, complete amendment ledger — every fact needed for the aggregates."""
    lines = ["AMENDMENT LEDGER — one entry per amendment, grouped by game:"]
    for g, _c, s in built:
        lines.append(f"\n{_name(g)} — {s['n_editions']} editions:")
        for am in g["amendments"]:
            tgt = ", ".join("§" + (ch[1] if ch[0] != "INSERT" else ch[1][0]) for ch in am["changes"])
            lines.append(f"  Amendment {am['number']} of {am['year']} changed {tgt}")
    return "\n".join(lines)


def gen_aggregate_questions(built):
    qs = []
    tot = sum(s["n_amend"] for _g, _c, s in built)
    qs.append({"id": "agg_total", "cat": "AGG", "type": "count", "gold": tot,
               "q": "Counting across every game in the ledger, what is the TOTAL number of amendments?"})
    K = int(statistics.median(s["n_amend"] for _g, _c, s in built))
    qs.append({"id": "agg_count_ge", "cat": "AGG", "type": "count",
               "gold": sum(1 for _g, _c, s in built if s["n_amend"] >= K),
               "q": f"How many games in the ledger have at least {K} amendments?"})
    # argmax questions — only when the top value is strictly unique
    def argmax_q(key, qid, text):
        rank = sorted(built, key=lambda x: -key(x[2]))
        if key(rank[0][2]) != key(rank[1][2]):
            qs.append({"id": qid, "cat": "AGG", "type": "name", "gold": _name(rank[0][0]), "q": text})
    argmax_q(lambda s: s["n_amend"], "agg_most_amend",
             "Which game in the ledger has the most amendments?")
    argmax_q(lambda s: s["max_rule_amend"], "agg_most_amended_rule",
             "Which game in the ledger contains the single rule amended the most times?")
    argmax_q(lambda s: s["n_editions"], "agg_most_editions",
             "Which game in the ledger went through the most editions?")
    # count distinct rules ever amended (more spread -> often unique)
    argmax_q(lambda s: len(s["apr"]), "agg_most_distinct_rules",
             "Which game in the ledger has amended the largest number of DISTINCT rules?")
    return qs


def gen_super_prov(built):
    qs = []
    for g, c, s in built:
        per = collections.defaultdict(list)
        for am in g["amendments"]:
            for ch in am["changes"]:
                if ch[0] == "REPLACE_TEXT":
                    per[ch[1]].append(am["number"])
        for lbl, nums in per.items():
            if len(nums) == 2:      # exactly two -> the first is uniquely the superseded one
                qs.append({"id": f"super_{g['id']}", "cat": "SUPER", "type": "count", "gold": nums[0],
                           "game": g, "corpus": c,
                           "q": f"Rule §{lbl} was amended exactly twice. Which of those two amendments' "
                                f"change to §{lbl} is NO LONGER in force (it was superseded by the later "
                                f"one)? Give the amendment number."})
                break
        if sum(q["cat"] == "SUPER" for q in qs) >= 4:
            break
    for g, c, s in built:
        years = g["years"]
        per = collections.Counter()
        for am in g["amendments"]:
            for ch in am["changes"]:
                if ch[0] == "REPLACE_TEXT":
                    per[ch[1]] += 1
        if not per:
            continue
        tgt = per.most_common(1)[0][0]
        mid_v = max(1, (len(years) - 1) // 2)
        asof = years[mid_v] + 1 if mid_v + 1 < len(years) else years[mid_v]
        inforce_v = max(v for v, y in enumerate(years) if y <= asof)
        last = None
        for am in g["amendments"]:
            if am["v"] <= inforce_v and any(ch[0] == "REPLACE_TEXT" and ch[1] == tgt for ch in am["changes"]):
                last = am["number"]
        if last is not None:
            qs.append({"id": f"prov_{g['id']}", "cat": "PROV", "type": "count", "gold": last,
                       "game": g, "corpus": c,
                       "q": f"As the rules stood in {asof}, which amendment number had most recently set "
                            f"the text of rule §{tgt}? Give the amendment number."})
        if sum(q["cat"] == "PROV" for q in qs) >= 4:
            break
    return qs


def _final(ans):
    m = re.search(r"ANSWER:\s*(.+)", ans, re.I)
    return (m.group(1) if m else ans).strip()


def _score(ans, gold, typ):
    fin = _final(ans)
    if typ == "name":
        return str(gold).lower() in fin.lower()
    # number answer: read the amendment number after "Amendment No."; else any non-year number
    m = re.search(r"amendment\s+(?:no\.?\s*)?(\d+)", fin, re.I)
    if m:
        return int(m.group(1)) == int(gold)
    nums = [int(x) for x in re.findall(r"\d+", fin) if not (1900 <= int(x) <= 2100)]
    return bool(nums) and int(gold) in nums


def run(n=24):
    built = build_corpus(n)
    led = ledger(built)
    print(f"corpus: {len(built)} games | ledger ~{len(led)//4} tokens\n")
    rows = []
    cat = collections.defaultdict(lambda: [0, 0])
    for q in gen_aggregate_questions(built):
        a = ask(LLM, ANSWER_SYS, f"{led}\n\nQuestion: {q['q']}\n{COT}", max_tokens=500)
        err = is_error(a); ok = (not err) and _score(a, q["gold"], q["type"])
        if not err:
            cat[q["cat"]][0] += 1; cat[q["cat"]][1] += int(ok)
        rows.append({"id": q["id"], "cat": q["cat"], "gold": q["gold"], "llm_final": _final(a)[:50] if not err else "[err]", "llm_ok": ok, "err": err})
        print(f"[AGG]  gold={str(q['gold'])[:16]:<16} llm={_final(a)[:24]!r:<26} ok={ok!s:<5} {'<-- DISCRIMINATES' if (not ok and not err) else ('[RATE-LIMIT]' if err else '')}")
    for q in gen_super_prov(built):
        dump = _game_corpus_text(q["game"], q["corpus"])
        a = ask(LLM, ANSWER_SYS, f"In {_name(q['game'])}:\n{dump}\n\nQuestion: {q['q']}\n{COT}", max_tokens=500)
        err = is_error(a); ok = (not err) and _score(a, q["gold"], q["type"])
        if not err:
            cat[q["cat"]][0] += 1; cat[q["cat"]][1] += int(ok)
        rows.append({"id": q["id"], "cat": q["cat"], "gold": q["gold"], "llm_final": _final(a)[:50] if not err else "[err]", "llm_ok": ok, "err": err})
        print(f"[{q['cat']:<5}] gold={str(q['gold'])[:16]:<16} llm={_final(a)[:24]!r:<26} ok={ok!s:<5} {'<-- DISCRIMINATES' if (not ok and not err) else ('[RATE-LIMIT]' if err else '')}")
    print("\n=== full-dump LLM vs structure (structure = 100% by construction) ===")
    for c, d in cat.items():
        print(f"  {c:<6} LLM {d[1]}/{d[0]} ({100*d[1]//max(d[0],1)}%)")
    disc = [r for r in rows if (not r['llm_ok']) and (not r['err'])]
    print(f"\nDISCRIMINATING (LLM fails, structure solves): {len(disc)}/{sum(1 for r in rows if not r['err'])} scorable")
    Path("/tmp/wedge_probe.json").write_text(json.dumps({"model": LLM, "n_games": len(built), "rows": rows}, indent=2))
    print("wrote /tmp/wedge_probe.json")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
