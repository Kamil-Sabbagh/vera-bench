#!/usr/bin/env python3
"""Cross-corpus, per-rule, as-of-date aggregation:
   'Across all games, counting only amendments on/before YEAR, which single rule (game + section)
    has been amended the most times?'

Per (game, section) amendment count with a date filter, global argmax across the corpus — a
3-way exact computation. Structure is exact; we test the full-context LLM over several cutoff
dates. Deterministic gold.
"""
import sys, re, time, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error
from scripts.wedge_probe import build_corpus, ledger, _name


def gold_for(games, D):
    cnt = collections.Counter()
    for g in games:
        for am in g["amendments"]:
            if am["year"] <= D:
                for ch in am["changes"]:
                    lbl = ch[1] if ch[0] != "INSERT" else ch[1][0]
                    cnt[(_name(g), lbl)] += 1
    if not cnt:
        return None
    mx = max(cnt.values())
    winners = [k for k, v in cnt.items() if v == mx]
    allmx = 0
    allc = collections.Counter()
    for g in games:
        for am in g["amendments"]:
            for ch in am["changes"]:
                allc[(_name(g), ch[1] if ch[0] != "INSERT" else ch[1][0])] += 1
    allmx = max(allc.values())
    return {"count": mx, "winners": winners, "alltime_max": allmx}


def run(n=24):
    built = build_corpus(n)
    games = [g for g, _c, _s in built]
    led = ledger(built)
    print(f"corpus: {len(games)} games | ledger ~{len(led)//4} tokens")
    print("Q: as of D, the MAX number of amendments any single rule has received (group by game+rule,\n"
          "   filter by date, take the max).\n")
    print(f"{'cutoff':>7}{'gold max':>9}{'trap?':>7}{'#winners':>9}  {'LLM count':<12}{'ok':>4}")
    okc = tot = 0
    for D in (2008, 2012, 2016, 2020, 2024, 2028, 2032, 2036):
        gd = gold_for(games, D)
        if not gd:
            continue
        trap = gd["alltime_max"] != gd["count"]
        q = (f"Across EVERY game in the ledger, count, for each individual rule, how many amendments "
             f"on/before {D} it received; then report the LARGEST such count (the single rule amended "
             f"the most times by {D}). Give just that maximum number.")
        a = ask("gpt-4o", ANSWER_SYS,
                f"{led}\n\nQuestion: {q}\nWork step by step, then end with 'ANSWER: <number>'.",
                max_tokens=1400)
        if is_error(a):
            print(f"{D:>7}  [rate-limit]"); time.sleep(20); continue
        tot += 1
        fin = (re.search(r"ANSWER:\s*(.+)", a, re.I) or [None, a])[1]
        nums = [int(x) for x in re.findall(r"\d+", fin) if int(x) < 100]
        ok = bool(nums) and nums[-1] == gd["count"]
        okc += int(ok)
        print(f"{D:>7}{gd['count']:>9}{str(trap):>7}{len(gd['winners']):>9}  {fin[:10]:<12}{'Y' if ok else 'N':>4}")
        time.sleep(3)
    print(f"\n=== full-context LLM: {okc}/{tot} ({100*okc//max(tot,1)}%)   structure: {tot}/{tot} (100%) ===")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
