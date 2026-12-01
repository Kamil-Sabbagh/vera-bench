"""Audit how ANSWERABLE each synthetic benchmark question is.

For every row, embed the question and find where its OWN target clause ranks
among all 1,713 active leaves — by pure leaf cosine (best possible for a
content retriever) and by the current soft-boost. If the target ranks far
down even by pure cosine, the QUESTION is under-specified (it doesn't
uniquely identify its target — many clauses are equally/more relevant), which
is a benchmark-quality problem, not a retrieval bug.

Output: prints a table + summary; writes data/benchmark_synth/answerability.json

Usage:
  .venv/bin/python3 scripts/audit_benchmark_answerability.py
"""
from __future__ import annotations
import json
import os
import sys
import logging
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
os.environ.setdefault("NEO4J_PASSWORD", "construction123")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

BENCH = REPO / "data" / "benchmark_synth"
ROWS = BENCH / "benchmark_rows.jsonl"
OUT = BENCH / "answerability.json"


def _target_clause_ids(h, norm_id: str, local_id: str) -> list[int]:
    """Indices into leaf arrays whose component is (norm_id, local_id)."""
    cid_suffix = "__" + local_id.replace(".", "_")
    out = []
    for i in range(len(h.leaf_comp_ids)):
        cid = h.leaf_comp_ids[i]
        if cid.startswith(norm_id) and cid[len(norm_id):].split("__synth")[0] == cid_suffix:
            out.append(i)
    return out


def main() -> int:
    import numpy as np
    from src.benchmark.sp_hierarchical_system import SPHierarchicalRetriever
    h = SPHierarchicalRetriever()
    h._ensure_loaded()

    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    records = []
    for r in rows:
        gid = r["gold_clause_id"]
        norm = r["source_norm"]
        clause = gid.split("#")[1].split("_v")[0]
        qv = h._model.encode([r["question"]], convert_to_numpy=True,
                              normalize_embeddings=True)[0]
        leaf = h.leaf_embs @ qv
        norm_s = h.norm_embs @ qv
        sec_s = h.section_embs @ qv
        boosted = (leaf + h.alpha_norm * norm_s[h.leaf_norm_ix]
                   + h.beta_section * sec_s[h.leaf_section_ix])
        tgt = _target_clause_ids(h, norm, clause)
        if not tgt:
            records.append({"row_id": r["row_id"], "qtype": r["question_type"],
                            "target": f"{norm}#{clause}", "leaf_rank": None,
                            "boosted_rank": None, "note": "target not in index"})
            continue
        ti = max(tgt, key=lambda i: leaf[i])  # best of the target's versions
        leaf_rank = int((leaf > leaf[ti]).sum()) + 1
        boost_rank = int((boosted > boosted[ti]).sum()) + 1
        records.append({
            "row_id": r["row_id"], "qtype": r["question_type"],
            "target": f"{norm}#{clause}",
            "leaf_cosine": round(float(leaf[ti]), 3),
            "leaf_rank": leaf_rank, "boosted_rank": boost_rank,
        })

    # Summary
    in_top1  = sum(1 for x in records if x.get("leaf_rank") == 1)
    in_top5  = sum(1 for x in records if (x.get("leaf_rank") or 999) <= 5)
    in_top10 = sum(1 for x in records if (x.get("leaf_rank") or 999) <= 10)
    unanswerable = sum(1 for x in records if (x.get("leaf_rank") or 999) > 10)
    n = len(records)

    print(f"{'row_id':<16}{'qtype':<16}{'leaf_rank':>10}{'boost_rank':>11}  target")
    print("-" * 75)
    for x in sorted(records, key=lambda r: (r.get('leaf_rank') or 999), reverse=True):
        lr = x.get("leaf_rank"); br = x.get("boosted_rank")
        flag = "  ⚠️ under-specified" if (lr or 999) > 10 else ""
        print(f"{x['row_id']:<16}{x['qtype']:<16}{str(lr):>10}{str(br):>11}  {x['target']}{flag}")

    print("\n=== Answerability (by pure leaf cosine — best a content retriever can do) ===")
    print(f"  target is #1:        {in_top1}/{n}")
    print(f"  target in top-5:     {in_top5}/{n}")
    print(f"  target in top-10:    {in_top10}/{n}")
    print(f"  target BELOW top-10: {unanswerable}/{n}  ← question doesn't uniquely identify its clause")

    OUT.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
