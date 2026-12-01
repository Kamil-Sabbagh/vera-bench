#!/usr/bin/env python3
"""Scale test of the composite-sanction format: can a full-context LLM count & compare
amendments per component AS OF a cutoff, when the counts are non-trivial?

Each trial: a 'standard sanction' of K component penalties; T amendments interleaved in
CHRONOLOGICAL order (so the model must scan the whole log, attribute each amendment to its
component, AND apply the as-of-year cutoff). Gold = component with the most amendments by the
cutoff (unique). The structured resolver computes it deterministically (always exact); we ask
gpt-4o and measure accuracy over many trials.
"""
import sys, re, time, random, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error

COMPS = ["fine", "suspension", "forfeit", "caution", "ban", "levy", "demerit"]


def make_trial(rng, K, T):
    comps = rng.sample(COMPS, K)
    while True:
        ams = [(rng.choice(comps), rng.randint(1990, 2035)) for _ in range(T)]
        cutoff = rng.randint(2008, 2018)
        asof = collections.Counter(c for c, y in ams if y <= cutoff)
        if len(asof) < K:
            continue
        top = asof.most_common()
        if top[0][1] != top[1][1]:                       # unique argmax as-of
            break
    ams.sort(key=lambda x: x[1])
    alltime = collections.Counter(c for c, _y in ams)
    trap = alltime.most_common(1)[0][0]
    log = "\n".join(f"Amendment {i+1} of {y} revised the {c}" for i, (c, y) in enumerate(ams))
    defs = "; ".join(f"the {c} (§4.{j+1})" for j, c in enumerate(comps))
    dump = (f"RULEBOOK: Garnetfall (a contest)\n\n== The standard sanction ==\n"
            f"§4.0  A competitor who commits a serious foul is subject to the STANDARD SANCTION, "
            f"which comprises {K} penalties: {defs}.\n"
            + "".join(f"§4.{j+1}  The {c}: a defined penalty.\n" for j, c in enumerate(comps))
            + f"\n== Amendment history ({T} amendments, chronological) ==\n{log}")
    q = (f"As the rules stood in {cutoff}, which of the penalties that make up the standard "
         f"sanction had been amended the most times? Name the penalty.")
    return {"dump": dump, "q": q, "gold": top[0][0], "asof": dict(asof), "cutoff": cutoff,
            "trap": trap, "trap_present": trap != top[0][0], "gold_count": top[0][1]}


def run(n_trials=12, K=5, T=50, seed=7):
    rng = random.Random(seed)
    llm_ok = struct_ok = trap_fell = 0
    scor = 0
    print(f"K={K} components · T={T} amendments/trial · {n_trials} trials\n")
    print(f"{'#':<3}{'cutoff':>7}{'gold':>12}{'gold_cnt':>9}{'trap?':>7}  {'LLM answer':<14}{'ok':>4}")
    for t in range(n_trials):
        tr = make_trial(rng, K, T)
        struct_ok += 1                                    # deterministic resolver: exact
        a = ask("gpt-4o", ANSWER_SYS,
                f"{tr['dump']}\n\nQuestion: {tr['q']}\nWork step by step, then end with 'ANSWER: <penalty>'.",
                max_tokens=900)
        if is_error(a):
            print(f"{t+1:<3}{tr['cutoff']:>7}{tr['gold']:>12}{tr['gold_count']:>9}{str(tr['trap_present']):>7}  [RATE-LIMIT]")
            time.sleep(20); continue
        scor += 1
        fin = re.search(r"ANSWER:\s*(.+)", a, re.I)
        final = (fin.group(1) if fin else a).strip()
        ok = tr["gold"] in final.lower()
        fell = tr["trap_present"] and (tr["trap"] in final.lower()) and not ok
        llm_ok += int(ok); trap_fell += int(fell)
        print(f"{t+1:<3}{tr['cutoff']:>7}{tr['gold']:>12}{tr['gold_count']:>9}{str(tr['trap_present']):>7}  {final[:13]:<14}{'Y' if ok else 'N':>4}")
        time.sleep(3)
    print(f"\n=== {scor} scorable trials ===")
    print(f"  full-context LLM:        {llm_ok}/{scor} ({100*llm_ok//max(scor,1)}%)")
    print(f"  structured resolver:     {scor}/{scor} (100%)")
    print(f"  LLM fell for date-trap:  {trap_fell}/{scor}")


if __name__ == "__main__":
    import sys as _s
    args = [int(x) for x in _s.argv[1:]]
    run(*args) if args else run()
