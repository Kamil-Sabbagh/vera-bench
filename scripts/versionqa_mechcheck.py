#!/usr/bin/env python3
"""Mechanism check (memo A4): does ours-routed change-context actually contain a
change record AND the asked-about version? A score gain without these rising is a
judge/answerer artifact, not real retrieval improvement.

Usage: .venv/bin/python3 scripts/versionqa_mechcheck.py <dump.json> [<dump2.json> ...]
"""
import json, re, sys
from collections import defaultdict

CHANGE_CATS = {"Change Retrieval (e)", "Change Retrieval (i)"}

def verset(q):
    return set(re.findall(r"\b(\d+\.\d+\.\d+|\d+\.\d+)\b", q))

for path in sys.argv[1:]:
    recs = json.loads(open(path).read())
    rows = [r for r in recs if r["category"] in CHANGE_CATS]
    n = len(rows)
    has_change = has_ver = correct = 0
    for r in rows:
        ctx = (r["systems"].get("ours-routed", {}).get("context") or "")
        sc = r["systems"].get("ours-routed", {}).get("score", 0)
        if ("[change" in ctx) or ("· changed in" in ctx) or ("introduced/changed" in ctx):
            has_change += 1
        qv = verset(r["q"])
        if qv and any(v in ctx for v in qv):
            has_ver += 1
        correct += sc
    print(f"\n{path.split('/')[-1]}")
    print(f"  Change questions: {n}")
    print(f"  context contains a change record: {has_change}/{n} ({100*has_change/max(n,1):.0f}%)")
    print(f"  context contains the asked version: {has_ver}/{n} ({100*has_ver/max(n,1):.0f}%)")
    print(f"  ours-routed correct: {correct}/{n} ({100*correct/max(n,1):.0f}%)")
