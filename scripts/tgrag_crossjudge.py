#!/usr/bin/env python3
"""Cross-judge validation (audit R4/M6): re-judge STORED answers with an independent judge (Qwen)
and measure agreement with the original deepseek self-judge.

The harness stores each mode's raw answer in rows[*][mode]['ans'] (post-audit). We re-run the SAME
fact-level judge prompt with a different judge model over those answers — no answer regeneration, so
this isolates pure judge disagreement. Reports per-mode accuracy under each judge, item-level
agreement, and Cohen's kappa on binarized (correct>0.5) verdicts.

Run:  python scripts/tgrag_crossjudge.py --judge qwen_instruct
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import importlib.util as _il

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
_sp = _il.spec_from_file_location("h", str(REPO / "scripts" / "tgrag_ectqa_eval.py"))
h = _il.module_from_spec(_sp); _sp.loader.exec_module(h)

ARTIFACTS = [  # (artifact, modes with stored answers)
    # CLEAN RE-COLLECTION (supervisor MW1): every artifact below stores COMPLETE, sha256-hashed
    # answers — the independent judge sees byte-identical text to the self-judge. Priority order.
    ("tgrag_ectqa_tgragclean_deepseek_e5-large.json", ["tgrag"]),
    ("tgrag_ectqa_vaware_telemetry.json", ["vaware"]),
    ("tgrag_ectqa_naive_vtext_rev2_deepseek_e5-large.json", ["naive", "vtext"]),
    ("tgrag_ectqa_retrievalonly_deepseek_e5-large.json", ["hipporag-ro", "lightrag-ro", "tgrag-ro"]),
]
# The original July artifacts (capped answers for some systems) were judged in
# tgrag_crossjudge_qwen_instruct.json and are kept unchanged for the audit trail.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="qwen_instruct")
    ap.add_argument("--limit", type=int, default=0, help="cap items per mode (0=all)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent judge calls (vLLM batches them)")
    ap.add_argument("--repair", action="store_true",
                    help="re-judge only checkpoint entries whose cross verdict is None (transient API failures)")
    a = ap.parse_args()
    h.JUDGE_MODEL = a.judge                                  # judge() reads this global
    out = REPO / "games_bench" / "data" / f"tgrag_crossjudge_clean_{a.judge}.json"
    ckpt = out.with_suffix(".ckpt.json")
    done = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    if not done and out.exists():
        # completed runs delete the ckpt; resume/repair must load from the final artifact
        prev = json.loads(out.read_text()).get("detail", {})
        done = {k: v for k, v in prev.items() if v.get("pairs")}

    for art, modes in ARTIFACTS:
        rows = json.loads((REPO / "games_bench" / "data" / art).read_text())["rows"]
        for m in modes:
            key = f"{art}::{m}"
            rec = done.setdefault(key, {"pairs": []})        # pairs: [orig_c, new_c]
            items = [(r["q"], r["gold"], r[m]) for r in rows
                     if isinstance(r.get(m), dict) and "ans" in r[m]]
            if a.limit:
                items = items[:a.limit]
            if a.repair:
                # re-judge only the None holes (transient API failures during collection);
                # pairs are index-aligned with items by construction.
                holes = [i for i, p in enumerate(rec["pairs"]) if p[1] is None]
                if holes:
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=a.workers) as ex:
                        futs = {i: ex.submit(h.judge, *items[i][:2], items[i][2]["ans"]) for i in holes}
                        fixed = 0
                        for i, fut in futs.items():
                            sc = fut.result()
                            if sc is not None:
                                rec["pairs"][i][1] = round(sc[0], 3)
                                fixed += 1
                    ckpt.write_text(json.dumps(done))
                    print(f"[{key}] repaired {fixed}/{len(holes)} holes", flush=True)
                continue
            start = len(rec["pairs"])                        # resume point
            todo = items[start:]
            # concurrent judging: judge calls are independent; vLLM batches concurrent
            # requests, so N workers ~N-x throughput even on a loaded server. Results are
            # appended in ORIGINAL item order (futures indexed, drained sequentially), so
            # the index-based resume contract is preserved.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(h.judge, q, gold, cell["ans"]) for (q, gold, cell) in todo]
                for j, fut in enumerate(futs):
                    sc = fut.result()
                    cell = todo[j][2]
                    rec["pairs"].append([cell["correct"], (None if sc is None else round(sc[0], 3))])
                    i = start + j
                    if (i + 1) % 25 == 0:
                        ckpt.write_text(json.dumps(done))
                        ok = [p for p in rec["pairs"] if p[1] is not None]
                        ag = sum(1 for o, n in ok if (o > 0.5) == (n > 0.5)) / max(len(ok), 1)
                        print(f"[{key}] {i+1}/{len(items)}  binar-agree={ag:.3f}", flush=True)
            ckpt.write_text(json.dumps(done))

    # summarize
    summary = {}
    for key, rec in done.items():
        ok = [p for p in rec["pairs"] if p[1] is not None]
        if not ok:
            continue
        n = len(ok)
        mo = sum(o for o, _ in ok) / n; mn = sum(x for _, x in ok) / n
        bo = [o > 0.5 for o, _ in ok]; bn = [x > 0.5 for _, x in ok]
        agree = sum(1 for i in range(n) if bo[i] == bn[i]) / n
        po = sum(bo) / n; pn = sum(bn) / n
        pe = po * pn + (1 - po) * (1 - pn)
        kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
        summary[key] = {"n": n, "orig_judge_mean": round(mo, 3), "cross_judge_mean": round(mn, 3),
                        "binary_agreement": round(agree, 3), "cohen_kappa": round(kappa, 3)}
    if not summary:
        sys.exit("refusing to write an empty artifact (no judged pairs) — would clobber prior results")
    out.write_text(json.dumps({"judge": a.judge, "summary": summary, "detail": done}, indent=2))
    print("\n=== cross-judge summary ===")
    for k, v in summary.items():
        print(f"  {k}: orig={v['orig_judge_mean']} cross={v['cross_judge_mean']} "
              f"agree={v['binary_agreement']} kappa={v['cohen_kappa']} (n={v['n']})")
    print(f"wrote {out.name}")
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
