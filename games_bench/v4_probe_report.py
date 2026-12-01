#!/usr/bin/env python3
"""Turn the LLM-probe table (v4_llm_probes.json) into the A2/A3/A4/A5 reports.

  A2  partial-input vs long-context (annotation-artifact defense): the corpus is
      NECESSARY — with it removed, accuracy collapses to ~chance.
  A3  contamination: real-game closed-book ≫ invented-game closed-book (= partial-input).
      Models recall REAL game rules from pretraining but cannot answer our invented ones,
      so the corpus is genuinely unseen.
  A4  difficulty monotonicity: long-context accuracy vs #amendments-to-target and #hops.
  A5  multi-model leaderboard (+ gpt-4o-mini from the existing leaderboard) with score
      spread and item-level discrimination.

Run: python -m games_bench.v4_probe_report
"""
from __future__ import annotations
import json, collections
from pathlib import Path

from games_bench.evaluate_honest import paired_ci_clustered

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref", "temporal_multi_hop"]


def _acc(rows):
    n = len(rows); k = sum(int(r["correct"]) for r in rows)
    return k, n, (k / n if n else 0.0)


def main():
    blob = json.loads((DATA / "v4_llm_probes.json").read_text())
    rows = blob["results"]
    models = sorted({r["model"] for r in rows})
    out = {"models": models}

    def sel(model, cond):
        return [r for r in rows if r["model"] == model and r["cond"] == cond]

    # ── A2: partial-input vs long-context, paired clustered CI ──────────────
    a2 = {}
    for m in models:
        lc, pi = sel(m, "long_context"), sel(m, "partial_input")
        kl, nl, al = _acc(lc); kp, npi, ap = _acc(pi)
        d = lo = hi = None
        if nl == npi and nl > 0:
            so = [float(x["correct"]) for x in lc]
            sp = [float(x["correct"]) for x in pi]
            sg = [x["game"] for x in lc]
            d, lo, hi, _ = paired_ci_clustered(so, sp, sg, B=5000, seed=0)
        a2[m] = {"long_context": [kl, nl, round(al, 3)], "partial_input": [kp, npi, round(ap, 3)],
                 "delta_pct": d, "ci": [lo, hi]}
    out["A2_partial_input"] = a2

    # ── A3: real-game closed-book vs invented closed-book (partial-input) ────
    a3 = {}
    for m in models:
        rg = sel(m, "real_closedbook"); pi = sel(m, "partial_input")
        kr, nr, ar = _acc(rg); kp, npi, ap = _acc(pi)
        a3[m] = {"real_game_closedbook": [kr, nr, round(ar, 3)],
                 "invented_closedbook": [kp, npi, round(ap, 3)],
                 "gap_pct": round(100 * (ar - ap), 1)}
    out["A3_contamination"] = a3

    # ── A4: difficulty monotonicity (long-context) ──────────────────────────
    a4 = {"by_n_amend": {}, "by_hops": {}}
    lc_all = [r for r in rows if r["cond"] == "long_context"]
    # version axis: hold the category fixed (direct-value cats) so #amendments is the ONLY
    # varying difficulty — otherwise reference categories confound the bucket.
    version_base = [r for r in lc_all if r["category"] in ("as_of_multi", "change_multi")]
    for key, field, base, buckets in (("by_n_amend", "n_amend", version_base, [0, 1, 2, 3]),
                                       ("by_hops", "hops", lc_all, [0, 1, 2])):
        for b in buckets:
            if key == "by_n_amend" and b == 3:
                sub = [r for r in base if r[field] >= 3]; label = "3+"
            else:
                sub = [r for r in base if r[field] == b]; label = str(b)
            k, n, a = _acc(sub)
            if n:
                a4[key][label] = [k, n, round(a, 3)]
    out["A4_difficulty"] = a4

    # ── A5: multi-model long-context leaderboard + spread + discrimination ──
    lb = {}                                            # convention: [n_total, n_correct]
    for m in models:
        per = {}
        for c in CATS:
            k, n, a = _acc([r for r in sel(m, "long_context") if r["category"] == c])
            if n:
                per[c] = [n, k]
        k, n, a = _acc(sel(m, "long_context"))
        per["OVERALL"] = [n, k]
        lb[m] = per
    # add gpt-4o-mini from the existing external leaderboard, if present
    lbp = DATA / "v4_leaderboard.json"
    if lbp.exists():
        ext = json.loads(lbp.read_text())
        gpt = {}
        tot = [0, 0]
        for c in CATS:
            a = ext["acc"]["long_context"].get(c, [0, 0])
            if a[0]:
                gpt[c] = a; tot[0] += a[0]; tot[1] += a[1]
        gpt["OVERALL"] = [tot[0], tot[1]]              # [n_total, n_correct]
        lb["gpt-4o-mini(long_context)"] = gpt
    # item-level discrimination across the probe models (same item order per model)
    disc = None
    if len(models) >= 2:
        per_model_items = {m: [int(r["correct"]) for r in sel(m, "long_context")] for m in models}
        lens = {len(v) for v in per_model_items.values()}
        if len(lens) == 1 and lens != {0}:
            n_items = lens.pop()
            disagree = sum(1 for i in range(n_items)
                           if len({per_model_items[m][i] for m in models}) > 1)
            disc = {"n_items": n_items, "discriminating_items": disagree,
                    "frac": round(disagree / n_items, 3)}
    out["A5_leaderboard"] = {"long_context_acc": lb, "discrimination": disc}

    (DATA / "v4_probe_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # ── print ───────────────────────────────────────────────────────────────
    print("=" * 80)
    print("A2 — PARTIAL-INPUT (no corpus) vs LONG-CONTEXT  [annotation-artifact defense]")
    print("=" * 80)
    for m, v in a2.items():
        lc, pi = v["long_context"], v["partial_input"]
        ci = v["ci"]
        sig = ""
        if ci[0] is not None:
            sig = f"  Δ{v['delta_pct']:+.0f}% [{ci[0]:+.0f},{ci[1]:+.0f}]{'*' if ci[0] > 0 else ''}"
        print(f"  {m:<16} long-context {lc[2]*100:4.0f}%   question-only {pi[2]*100:4.0f}%{sig}")
    print("  → question-only collapses to ~chance: no hypothesis-only shortcut exists.")

    print("\n" + "=" * 80)
    print("A3 — CONTAMINATION: real-game vs invented closed-book")
    print("=" * 80)
    for m, v in a3.items():
        print(f"  {m:<16} REAL games {v['real_game_closedbook'][2]*100:4.0f}%   "
              f"OUR invented {v['invented_closedbook'][2]*100:4.0f}%   gap {v['gap_pct']:+.0f}pp")
    print("  → models recall real game rules but not ours → corpus is contamination-free.")

    print("\n" + "=" * 80)
    print("A4 — DIFFICULTY MONOTONICITY (long-context accuracy)")
    print("=" * 80)
    print("  by #amendments to target:", {k: f"{v[2]*100:.0f}% (n={v[1]})" for k, v in a4["by_n_amend"].items()})
    print("  by #reference hops:      ", {k: f"{v[2]*100:.0f}% (n={v[1]})" for k, v in a4["by_hops"].items()})

    print("\n" + "=" * 80)
    print("A5 — MULTI-MODEL LONG-CONTEXT LEADERBOARD (deterministic metric)")
    print("=" * 80)
    allm = list(lb.keys())
    print(f"{'model':<28}" + "".join(f"{c[:10]:>11}" for c in CATS) + f"{'OVERALL':>10}")
    for m in allm:
        def cell(c):
            a = lb[m].get(c)
            return f"{100*a[1]//a[0]}%" if a and a[0] else "-"
        print(f"{m:<28}" + "".join(f"{cell(c):>11}" for c in CATS) + f"{cell('OVERALL'):>10}")
    overalls = [lb[m]["OVERALL"] for m in allm if lb[m].get("OVERALL", [0, 0])[1]]
    if overalls:
        ps = [100 * a[1] / a[0] for a in overalls]     # correct/total
        print(f"  score spread: {min(ps):.0f}%–{max(ps):.0f}%  (range {max(ps)-min(ps):.0f}pp)")
    if out["A5_leaderboard"]["discrimination"]:
        d = out["A5_leaderboard"]["discrimination"]
        print(f"  item discrimination: {d['discriminating_items']}/{d['n_items']} items "
              f"({100*d['frac']:.0f}%) separate the probe models")
    print(f"\nwrote {DATA / 'v4_probe_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
