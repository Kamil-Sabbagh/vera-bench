#!/usr/bin/env python3
"""One concrete test of the user's question format:
   'As the rules stood in 2014, what is the most-amended penalty included in the standard sanction?'

A single game whose 'standard sanction' is COMPOSITE (bundles 3 component penalties), each with
its own dated amendment history. Designed so that respecting the 2014 cutoff gives a DIFFERENT
answer than ignoring it (the trap). We compute our structured answer deterministically and ask
the full-context LLM the same question.
"""
import sys, re, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

# component penalty clauses of "the standard sanction"
COMPONENTS = {"4.1": "the points penalty", "4.2": "the suspension", "4.3": "the fine"}
# (amendment_no, year, target_clause)
AMENDMENTS = [
    (1, 2007, "4.3"), (2, 2008, "4.1"), (3, 2009, "4.3"), (4, 2010, "4.2"),
    (5, 2011, "4.1"), (6, 2013, "4.3"), (7, 2016, "4.1"), (8, 2019, "4.1"),
]
ASOF = 2014

DUMP = f"""RULEBOOK: Thornwell (a duelling-kite contest)

== The standard sanction ==
§4.0  A competitor who commits a serious foul is subject to the STANDARD SANCTION, which
      comprises three penalties: {COMPONENTS['4.1']} (§4.1), {COMPONENTS['4.2']} (§4.2),
      and {COMPONENTS['4.3']} (§4.3).
§4.1  {COMPONENTS['4.1'].capitalize()}: the offender forfeits points from their running total.
§4.2  {COMPONENTS['4.2'].capitalize()}: the offender must sit out a number of rounds.
§4.3  {COMPONENTS['4.3'].capitalize()}: the offender pays a sum into the prize pool.

== Amendment history ==
""" + "\n".join(f"Amendment {n} of {y} revised §{t} ({COMPONENTS[t]})" for n, y, t in AMENDMENTS)

QUESTION = ("As the rules of Thornwell stood in 2014, which of the penalties that make up the "
            "standard sanction had been amended the most times? Name the penalty.")


def structured_answer():
    """Deterministic: filter amendments to those in force by ASOF, count per component, argmax."""
    cnt = collections.Counter(t for _n, y, t in AMENDMENTS if y <= ASOF)
    best = max(cnt, key=lambda k: cnt[k])
    return best, COMPONENTS[best], dict(cnt)


def main():
    clause, gold_name, counts = structured_answer()
    # the "ignore the date" trap answer (counts ALL amendments)
    all_cnt = collections.Counter(t for _n, y, t in AMENDMENTS)
    trap = max(all_cnt, key=lambda k: all_cnt[k])
    print("=== STRUCTURED (our resolver, deterministic) ===")
    print(f"  as-of {ASOF} counts: " + ", ".join(f"{COMPONENTS[k]}={counts.get(k,0)}" for k in COMPONENTS))
    print(f"  -> answer: {gold_name} (§{clause})")
    print(f"  [date-ignoring trap would say: {COMPONENTS[trap]} (§{trap}, {all_cnt[trap]} total)]\n")

    print("=== FULL-CONTEXT LLM (gpt-4o, whole game in prompt) ===")
    ans = ask("gpt-4o", ANSWER_SYS,
              f"{DUMP}\n\nQuestion: {QUESTION}\nWork step by step, then end with 'ANSWER: <penalty>'.",
              max_tokens=600)
    if is_error(ans):
        print("  [API error]", ans[:120]); return
    fin = re.search(r"ANSWER:\s*(.+)", ans, re.I)
    final = (fin.group(1) if fin else ans).strip()
    ok = gold_name.split()[-1].lower() in final.lower()  # match key noun (points/suspension/fine)
    print("  full reasoning:\n" + "\n".join("    " + l for l in ans.strip().splitlines()))
    print(f"\n  LLM final: {final!r}")
    print(f"  CORRECT? {ok}  (gold: {gold_name})")
    print(f"  fell for the date-ignoring trap? {COMPONENTS[trap].split()[-1].lower() in final.lower() and not ok}")


if __name__ == "__main__":
    main()
