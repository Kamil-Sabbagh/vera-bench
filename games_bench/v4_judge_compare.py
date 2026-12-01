#!/usr/bin/env python3
"""Same-answer-set two-judge comparison (round-7 fix: the 27.5%-vs-5.3% comparison
conflated judge config with answer distribution). Judge-1 verdicts are the booleans
stored in v4_eval.json rows (original run); judge-2 verdicts come from the committed
re-judging runner (v4_judge2_run.py) over the SAME stored answers. Containment
(scorer v3.3) is the reference. Reports per-judge FP AND FN per category.
Run: python -m games_bench.v4_judge_compare
"""
from __future__ import annotations
import json, collections
from pathlib import Path
from games_bench.v4_validation import _row_accepts
from games_bench.v4_score2 import ok2

DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"


def main():
    rows = json.loads((DATA / "v4_eval.json").read_text())["rows"]
    accepts = _row_accepts()
    seen = collections.Counter()
    # judge1 per-row verdicts are stored in the rows; recompute containment per row
    j1 = collections.defaultdict(lambda: {"n": 0, "fp": 0, "fn": 0})
    cont_tot = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        idx = seen[r["game"]]; seen[r["game"]] += 1
        qp, acc = accepts[r["game"]][idx]
        assert r["query"][:70] == qp
        for s in ("ours", "fair"):
            det = ok2(r.get(f"{s}_ans", ""), acc)
            if det is None:
                continue
            jud = str(r.get(s)).lower() in ("true", "1")
            c = j1[r["category"]]; c["n"] += 1
            c["fp"] += int(jud and not det)
            c["fn"] += int(det and not jud)
            cont_tot[r["category"]][0] += 1
            cont_tot[r["category"]][1] += int(bool(det))
    j2raw = json.loads((DATA / "v4_judge2.json").read_text())["by_category"]
    print("SAME-ANSWER-SET judge comparison vs containment (scorer v3.3 reference)")
    print(f"{'category':<22}{'n':>5}{'J1 FP':>7}{'J1 FN':>7}{'J2 FP':>7}{'J2 FN':>7}")
    out = {}
    for c in sorted(j1):
        v = j1[c]
        n2, j2y, c2y, fp2 = j2raw.get(c, [0, 0, 0, 0])
        fn2 = max(0, c2y - (j2y - fp2))            # containment+ not credited by judge2
        print(f"{c:<22}{v['n']:>5}{v['fp']:>7}{v['fn']:>7}{fp2:>7}{fn2:>7}")
        out[c] = {"n": v["n"], "judge1_fp": v["fp"], "judge1_fn": v["fn"],
                  "judge2_fp": fp2, "judge2_fn": fn2}
    t1fp = sum(v["fp"] for v in j1.values()); t1fn = sum(v["fn"] for v in j1.values())
    t2fp = sum(o["judge2_fp"] for o in out.values()); t2fn = sum(o["judge2_fn"] for o in out.values())
    n = sum(v["n"] for v in j1.values())
    print("-" * 55)
    print(f"{'TOTAL':<22}{n:>5}{t1fp:>7}{t1fn:>7}{t2fp:>7}{t2fn:>7}")
    print("\nReading: same answers, two judge configs — judge-1 over-credits (high FP, "
          "esp. reference categories); judge-2 under-credits (higher FN). Neither matches "
          "deterministic containment; the direction of error flips with config.")
    (DATA / "v4_judge_compare.json").write_text(json.dumps(
        {"per_category": out,
         "total": {"n": n, "judge1_fp": t1fp, "judge1_fn": t1fn,
                   "judge2_fp": t2fp, "judge2_fn": t2fn}}, indent=2))
    print(f"wrote {DATA / 'v4_judge_compare.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
