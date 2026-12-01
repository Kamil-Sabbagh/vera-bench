#!/usr/bin/env python3
"""Exhaustive wrong-value mutation audit of the v4_score2 scorer (supervisor review
MW2, 2026-08-12). For EVERY value item across the full 36-game release:

  (a) the gold text passes;
  (b) the gold text with its number swapped to a WRONG number (word and digit forms)
      FAILS — this is the mutation that exposed the generic-span acceptance bug;
  (c) a value-free excerpt of the gold (number words/digits removed) FAILS — the
      exact exploit shape: right topic wording, no correct value.

Exit code 1 if any property is violated. Run: python scripts/scorer_mutation_audit.py
"""
from __future__ import annotations
import re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2, NUM_WORDS

WORD_OF = {v: k for k, v in NUM_WORDS.items() if not k.isdigit()}


def mutate_wrong_number(gold: str, tag: str) -> str | None:
    """Swap the item's number (word + digit forms) for a different one."""
    try:
        w, n = tag.split("/")
        n = int(n)
    except Exception:
        return None
    wrong_n = n + 13 if n + 13 in WORD_OF else (n + 1 if n + 1 in WORD_OF else 20)
    wrong_w = WORD_OF.get(wrong_n, "twenty")
    out = re.sub(rf"\b{re.escape(w)}\b", wrong_w, gold, flags=re.I)
    out = re.sub(rf"\b{n}\b", str(wrong_n), out)
    return None if out == gold else out


def strip_value(gold: str, tag: str) -> str | None:
    """Remove the number entirely (topic wording intact — the old exploit)."""
    try:
        w, n = tag.split("/")
    except Exception:
        return None
    out = re.sub(rf"\b{re.escape(w)}\b", "", gold, flags=re.I)
    out = re.sub(rf"\b{int(n)}\b", "", out)
    return re.sub(r"\s+", " ", out).strip() or None


def main():
    games = build_games(family="a") + build_games(family="b")
    total = viol_gold = viol_wrong = viol_strip = 0
    examples = []
    for game in games:
        corpus = _corpus(game)
        for q in game["questions"]:
            try:
                _v, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            accept = accept_for(game, corpus, q, gold)
            if not accept or accept.get("kind") != "value":
                continue
            total += 1
            if ok2(gold, accept) is not True:
                viol_gold += 1
                examples.append(("GOLD-FAILS", game["id"], q["query"][:60], gold[:80]))
            wrong = mutate_wrong_number(gold, accept.get("tag") or "")
            if wrong and ok2(wrong, accept):
                viol_wrong += 1
                examples.append(("WRONG-PASSES", game["id"], q["query"][:60], wrong[:80]))
            stripped = strip_value(gold, accept.get("tag") or "")
            if stripped and ok2(stripped, accept):
                viol_strip += 1
                examples.append(("STRIPPED-PASSES", game["id"], q["query"][:60], stripped[:80]))
    print(f"value items audited: {total}")
    print(f"  gold fails:            {viol_gold}")
    print(f"  wrong-number passes:   {viol_wrong}")
    print(f"  value-stripped passes: {viol_strip}")
    for e in examples[:12]:
        print("   ", " | ".join(e))
    ok = viol_gold == viol_wrong == viol_strip == 0
    print("AUDIT " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
