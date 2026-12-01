#!/usr/bin/env python3
"""Release migration: remove API-error sentinel rows from released artifacts and
record how many were removed (they were never valid measurements). Versioned in
the repo so artifact cleaning is code-produced, auditable, and re-runnable."""
import json, glob, sys
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
for p in sorted(glob.glob(str(DATA / "*.json"))):
    try:
        d = json.loads(Path(p).read_text())
    except Exception:
        continue
    if isinstance(d, dict) and isinstance(d.get("rows") or d.get("results"), list):
        key = "rows" if "rows" in d else "results"
        n0 = len(d[key])
        d[key] = [r for r in d[key] if not str(r.get("answer", "")).startswith("(err")]
        if len(d[key]) != n0:
            d["stripped_error_rows"] = d.get("stripped_error_rows", 0) + (n0 - len(d[key]))
            Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False))
            print(f"{Path(p).name}: stripped {n0 - len(d[key])} error rows")
print("done")
