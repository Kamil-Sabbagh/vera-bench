#!/usr/bin/env python3
"""Rescore stored Direction-B answers under the FIXED v4_score2 scorer (supervisor
review MW2). Reads an existing artifact (answers stored per row), rebuilds each
question's accept spec from the deterministic generator, recomputes every hit, and
writes <artifact>_rescored.json alongside a before/after summary with game-cluster
bootstrap CIs. The original artifact is left untouched (audit trail).

Usage:
  python scripts/rescore_verabench.py games_bench/data/tgrag_verabench_full36.json
  python scripts/rescore_verabench.py games_bench/data/tgrag_verabench_extras.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2


def cluster_ci(rows, sys_a, sys_b, nboot=10000, seed=12345):
    per = {}
    for r in rows:
        if r["hit"] is None or r["system"] not in (sys_a, sys_b):
            continue
        per.setdefault(r["gid"], {}).setdefault(r["system"], {})[r["qid"]] = float(bool(r["hit"]))
    gd = []
    for g, v in per.items():
        if sys_a in v and sys_b in v:
            qids = sorted(set(v[sys_a]) & set(v[sys_b]))
            gd.append([v[sys_b][q] - v[sys_a][q] for q in qids])
    pooled = np.concatenate([np.array(x) for x in gd])
    rng = np.random.default_rng(seed)
    idx = np.arange(len(gd))
    boots = [np.mean(np.concatenate([np.array(gd[i]) for i in rng.choice(idx, len(idx), replace=True)]))
             for _ in range(nboot)]
    return pooled.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main(path):
    art = Path(path)
    d = json.loads(art.read_text())
    games = {g["id"]: g for g in build_games(family="a") + build_games(family="b")}
    corpora, accepts = {}, {}

    def accept_of(gid, qid):
        key = (gid, qid)
        if key not in accepts:
            game = games[gid]
            if gid not in corpora:
                corpora[gid] = _corpus(game)
            q = game["questions"][qid]
            try:
                _v, gold = derive_gold(game, corpora[gid], q)
                accepts[key] = accept_for(game, corpora[gid], q, gold)
            except Exception:
                accepts[key] = None
        return accepts[key]

    changed, per_sys = 0, {}
    for r in d["rows"]:
        if r.get("hit") is None or r.get("answer") is None:
            continue
        acc = accept_of(r["gid"], r["qid"])
        if acc is None:
            continue
        new = bool(ok2(r["answer"], acc))
        s = per_sys.setdefault(r["system"], {"n": 0, "old": 0, "new": 0})
        s["n"] += 1; s["old"] += int(bool(r["hit"])); s["new"] += int(new)
        if new != bool(r["hit"]):
            changed += 1
            r["hit_prefix_scorer"] = r["hit"]
            r["hit"] = int(new)

    print(f"{art.name}: {changed} hits changed under the fixed scorer")
    for sname, s in sorted(per_sys.items()):
        print(f"  {sname:14s} {s['old']}/{s['n']} = {s['old']/s['n']:.3f}  ->  {s['new']}/{s['n']} = {s['new']/s['n']:.3f}")
    systems = [k for k in per_sys if k != "structured"]
    if len(systems) == 2:
        a, b = sorted(systems)          # fair-flat@5, tgrag-graph
        m, lo, hi = cluster_ci(d["rows"], a, b)
        print(f"  {b} − {a}: {m:+.3f}  95% game-cluster CI [{lo:+.3f}, {hi:+.3f}]")
    d.setdefault("meta", {})["rescored"] = "v4_score2 value-span fix (supervisor MW2), 2026-08-12"
    out = art.with_name(art.stem + "_rescored.json")
    out.write_text(json.dumps(d))
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main(sys.argv[1])
