#!/usr/bin/env python3
"""Versioned migration (round-7): make v4_frontier32.json internally consistent —
recompute overall from clean cells, tag per-row models, flag withdrawn repeats."""
import json
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
p = DATA / "v4_frontier32.json"; d = json.loads(p.read_text())
clean = d["acc_32g_clean"]
d["overall_32g_clean"] = {"n_scored": sum(v["n_scored"] for v in clean.values()),
                          "correct": sum(v["correct"] for v in clean.values()),
                          "n_errors": sum(v["n_errors"] for v in clean.values())}
d.pop("overall_32g", None)              # stale pre-clean aggregate (reviewer finding)
for r in d["rows"]:
    r.setdefault("model", "deepseek-chat" if r["category"] in ("cross_ref", "reenact_history")
                 else "gpt-4o")
d["provenance_note"] = ("composite artifact: gpt-4o (scorer v3, run 2026-06-11, value cats; "
                        "429-error rows excluded per n_errors) + deepseek-chat (scorer v3.3, "
                        "span cats; gpt-4o re-score quota-blocked). Per-row model fields set.")
p.write_text(json.dumps(d, indent=2, ensure_ascii=False))
r = DATA / "v4_repeats.json"; dd = json.loads(r.read_text())
if "gpt-4o" in dd.get("results", {}):
    dd["results"]["gpt-4o"]["withdrawn"] = True
    dd["results"]["gpt-4o"]["withdrawn_reason"] = ("repeat coincided with API-quota onset; "
                                                   "rate-limiting confounded with non-determinism")
r.write_text(json.dumps(dd, indent=2))
print("frontier + repeats artifacts migrated")
