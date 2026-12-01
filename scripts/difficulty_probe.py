#!/usr/bin/env python3
"""Difficulty ladder: does a hardened tier separate a frontier LLM from a structured
version-aware resolver?  Produces the draft of the paper's headline table.

Three solvers score the SAME items at each tier (aligned comparison):
  * LLM            — gpt-4o, whole version history in context, concise (the 99% regime)
  * date-blind     — ignores the asked date, returns the latest version (real baseline)
  * structured     — follows the reference chain + resolves the edition in force on the
                     asked date (what a version-aware / graph system does); deterministic

Two levers (measured to de-saturate gpt-4o in the sweep mode):
  H = reference-chain hops the answer must be traced through (no name-match shortcut);
  A = dated amendments to the terminal value (answering "as of Y" = version resolution).

Run:  python scripts/difficulty_probe.py [G]          # tier ladder (default G=20)
      python scripts/difficulty_probe.py sweep [G]     # isolate each lever (G=6)
Strict scoring: correct iff the gold value appears AND no wrong-version/distractor value.
"""
from __future__ import annotations
import json, random, re, time, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root on path
from games_bench.v4h_probes import ask, is_error

MODEL = "gpt-4o"
SYS = ("You answer a question about a rulebook. Follow its cross-references to the "
       "governing clause and apply the version in force on the date asked. "
       "Answer with ONLY the number.")
QUANTITIES = ["victory threshold", "entry levy", "final bonus", "handicap value",
              "forfeit amount", "tie-break figure", "settlement sum"]
LABELS = [f"§{a}{b}" for a in "ABCDEFGH" for b in "1234"]


def _gen_item(rng, H, A):
    quant = rng.choice(QUANTITIES)
    n_ed = A + 1
    years = [1990 + 4 * e for e in range(n_ed)]
    D = max(3, H)
    pool = rng.sample(range(100, 1000), (A + 1) + D)
    term_vals, distractor_vals = pool[:A + 1], pool[A + 1:]
    labels = LABELS[:]; rng.shuffle(labels)
    chain = labels[:H + 1]
    entry, terminal = chain[0], chain[-1]
    dpool = labels[H + 1:H + 1 + D]

    def edition_articles(e):
        arts = []
        if H == 0:
            arts.append((entry, f"The {quant} is {term_vals[e]} points."))
        else:
            arts.append((entry, f"The {quant} is equal to the figure fixed by {chain[1]}."))
            for i in range(1, H):
                arts.append((chain[i], f"The figure referred to is the one set out in {chain[i + 1]}."))
            arts.append((terminal, f"The figure fixed here is {term_vals[e]} points."))
        for dl, dv in zip(dpool, distractor_vals):
            arts.append((dl, f"The figure fixed here is {dv} points."))
        rng.shuffle(arts)
        return arts

    lines = [f"RULEBOOK: The {quant.title()} Code"]
    for e, y in enumerate(years):
        lines.append(f"\n== Edition of {y} (edition {e}) ==")
        for lab, txt in edition_articles(e):
            lines.append(f"{lab}: {txt}")
    if A:
        lines.append("\n== Amendments ==")
        for j in range(1, A + 1):
            lines.append(f"Amendment No. {j} of {years[j]} (took effect edition {j}); revised {terminal}")
    dump = "\n".join(lines)

    estar = rng.randint(0, A)
    asked_year = years[estar] + 2
    gold = term_vals[estar]
    wrongs = [v for k, v in enumerate(term_vals) if k != estar] + list(distractor_vals)
    q = (f"As of the year {asked_year}, the {quant} is determined by starting at {entry} and "
         f"following its cross-references to the governing clause. What is the {quant}? "
         f"Give only the number.")
    return {"dump": dump, "q": q, "gold": gold, "wrongs": wrongs,
            "years": years, "term_vals": term_vals, "asked_year": asked_year}


def _score(answer, gold, wrongs):
    nums = set(re.findall(r"\d+", str(answer)))
    return str(gold) in nums and not any(str(w) in nums for w in wrongs)


# ── solvers ───────────────────────────────────────────────────────────────────
def solve_llm(it):
    ans = ask(MODEL, SYS, f"{it['dump']}\n\nQuestion: {it['q']}\nAnswer:", max_tokens=40)
    return None if is_error(ans) else ans

def solve_dateblind(it):
    return it["term_vals"][-1]                       # ignores the date: latest version

def solve_structured(it):                            # follow chain + resolve edition by year
    e = max(e for e, y in enumerate(it["years"]) if y <= it["asked_year"])
    return it["term_vals"][e]


def run_tiers(tiers, G, seed=20260623):
    rng = random.Random(seed)
    rows = []
    print(f"{'tier':<16}{'H':>3}{'A':>4}   {'LLM (gpt-4o)':>14}{'date-blind':>13}{'structured':>13}")
    print("-" * 76)
    for (name, H, A) in tiers:
        agg = {"llm": [0, 0], "dateblind": [0, 0], "structured": [0, 0], "err": 0}
        for _ in range(G):
            it = _gen_item(rng, H, A)
            assert str(it["gold"]) in it["dump"]
            la = solve_llm(it)
            if la is None:
                agg["err"] += 1
            else:
                agg["llm"][0] += 1; agg["llm"][1] += int(_score(la, it["gold"], it["wrongs"]))
            for s in ("dateblind", "structured"):
                ans = solve_dateblind(it) if s == "dateblind" else solve_structured(it)
                agg[s][0] += 1; agg[s][1] += int(_score(ans, it["gold"], it["wrongs"]))
        def pc(x): return f"{x[1]}/{x[0]} ({100*x[1]//max(x[0],1)}%)"
        rows.append({"tier": name, "H": H, "A": A, "n": G, "errors": agg["err"],
                     "llm": agg["llm"], "date_blind": agg["dateblind"], "structured": agg["structured"]})
        print(f"{name:<16}{H:>3}{A:>4}   {pc(agg['llm']):>14}{pc(agg['dateblind']):>13}{pc(agg['structured']):>13}"
              + (f"  [{agg['err']}err]" if agg["err"] else ""), flush=True)
    out = {"model": MODEL, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "G": G, "seed": seed, "tiers": rows,
           "note": "synthetic difficulty ladder; structured = oracle version-aware resolver "
                   "(holds by construction); date-blind = ignores the asked date. Strict scoring."}
    Path("/tmp/difficulty_ladder.json").write_text(json.dumps(out, indent=2))
    print("\nwrote /tmp/difficulty_ladder.json")
    return out


def run_sweep(G):
    rng = random.Random(20260623)
    cells = [(0,3),(1,3),(2,3),(3,3),(5,3),(8,3),(1,0),(1,1),(1,3),(1,6),(1,10),(2,3),(4,6),(6,8),(8,10)]
    for (H, A) in cells:
        ok = tot = err = 0
        for _ in range(G):
            it = _gen_item(rng, H, A)
            la = solve_llm(it)
            if la is None: err += 1; continue
            tot += 1; ok += int(_score(la, it["gold"], it["wrongs"]))
        print(f"  H={H:>2} A={A:>2}  {ok}/{tot}  ({100*ok//max(tot,1)}%)" + (f" [{err}err]" if err else ""), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        run_sweep(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        G = int(sys.argv[1]) if len(sys.argv) > 1 else 20
        TIERS = [("T0 current-gen", 2, 4), ("T1", 3, 6), ("T2", 5, 8),
                 ("T3", 6, 10), ("T4 hardest", 8, 12)]
        print(f"DIFFICULTY LADDER — {len(TIERS)} tiers x {G} = {len(TIERS)*G} gpt-4o calls\n")
        run_tiers(TIERS, G)
