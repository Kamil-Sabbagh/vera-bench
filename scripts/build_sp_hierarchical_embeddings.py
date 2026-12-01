"""Build the 3-level hierarchical embeddings for Russian SP.

Per legacy/docs/2026-05-22-hierarchical-tapir-design.md (design spec).

Levels (all in the same 384-dim space, paraphrase-multilingual-MiniLM-L12-v2):
  - Norm    : token-weighted mean-pool of all active leaves under the Norm
  - Section : token-weighted mean-pool of all active leaves under a top-level
              Component (a раздел — a Component with no HAS_CHILD parent)
  - Leaf    : per-active-CTV embedding (its TextUnit text, expanded with
              Component title + Norm breadcrumb if the text is short — this
              addresses the "synthetic v2 has short text" issue, design Q5)

Output: data/graphs/sp_construction_hier_embeddings.npz with:
  - norm_ids:        (N,)
  - norm_embs:       (N, 384) float32
  - section_ids:     (S,)              ← component_id of a top-level Component
  - section_norm_ix: (S,) int          ← row index into norm_*
  - section_embs:    (S, 384) float32
  - leaf_ev_ids:     (L,)              ← CTV ctv_id (one per active leaf)
  - leaf_comp_ids:   (L,)              ← component_id the leaf belongs to
  - leaf_section_ix: (L,) int          ← row index into section_* (the leaf's ancestor section)
  - leaf_norm_ix:    (L,) int          ← row index into norm_*
  - leaf_embs:       (L, 384) float32

Fully-superseded norms (norm has zero active leaves) are dropped from the
index per design Q3.

Usage:
  .venv/bin/python3 scripts/build_sp_hierarchical_embeddings.py
"""
from __future__ import annotations
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
log = logging.getLogger("hier_embed")

OUT = REPO / "data" / "graphs" / "sp_construction_hier_embeddings.npz"

# Leaves with text length under this get expanded with title + breadcrumb
# before encoding so synthetic v2 short snippets aren't drowned out by
# their long real-clause v1 neighbors when measured by cosine similarity.
SHORT_LEAF_CHARS = 200


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))


def fetch_hierarchy():
    """Pull every active leaf with its Norm, Component, and ancestor-Section.

    Returns:
        leaves: list of dicts {ctv_id, comp_id, comp_title, comp_local_id,
                               section_comp_id, norm_id, norm_oid, full_text}
        norms:  list of dicts {norm_id, norm_oid}  (only norms with ≥1 active leaf)
    """
    drv = _driver()
    leaves: list[dict] = []
    with drv.session() as s:
        # For each active leaf, find its closest top-level ancestor Component
        # (a Component with no HAS_CHILD parent). If the leaf IS top-level
        # itself, it's its own section.
        rows = list(s.run("""
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
            WHERE NOT coalesce(n.external, false)
            MATCH (c)-[:HAS_VERSION]->(v:CTV {is_active: true})
                  -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            OPTIONAL MATCH path = (top:Component)-[:HAS_CHILD*0..]->(c)
            WHERE NOT (top)<-[:HAS_CHILD]-(:Component)
            WITH n, c, v, t,
                 head(collect({top: top, depth: length(path)})) AS first_top
            RETURN n.norm_id        AS norm_id,
                   n.official_id    AS norm_oid,
                   c.component_id   AS comp_id,
                   c.local_id       AS comp_local_id,
                   coalesce(c.title, '') AS comp_title,
                   v.ctv_id         AS ctv_id,
                   coalesce(t.full_text, '') AS full_text,
                   coalesce(first_top.top.component_id, c.component_id) AS section_comp_id
        """))
    drv.close()

    for r in rows:
        leaves.append({
            "ctv_id":          r["ctv_id"],
            "comp_id":         r["comp_id"],
            "comp_title":      r["comp_title"],
            "comp_local_id":   r["comp_local_id"],
            "section_comp_id": r["section_comp_id"],
            "norm_id":         r["norm_id"],
            "norm_oid":        r["norm_oid"] or r["norm_id"],
            "full_text":       r["full_text"],
        })

    # Drop leaves whose full_text is empty even after fallback
    leaves = [le for le in leaves if (le["full_text"] or le["comp_title"]).strip()]
    return leaves


# Weight of the header (norm + clause + title) vs the body when combining the
# two leaf embeddings. The header carries the clause's TOPIC sentence (which in
# СП often lives in the title, e.g. 7.1.2 "При разработке конструктивной системы
# здания…"). Encoding header+body as ONE string let a long body dilute that
# topic signal (a 2000-char body swamps a 60-char title under token mean-pool),
# so a definitional/topic query ranked the right clause far down. We instead
# encode header and body SEPARATELY and store a weighted, renormalised sum, so
# the title is a first-class signal independent of body length.
_HEADER_WEIGHT = 0.30


def _header_text(leaf: dict) -> str:
    """Identifier + title breadcrumb — the length-independent topic signal.
    (Norm name + clause local_id + Component title.) Also gives clause-named
    queries cosine signal — Fix 1 from the 2026-05-22 design doc."""
    return (
        f"{leaf['norm_oid']} · пункт {leaf['comp_local_id']}"
        f"{' · ' + leaf['comp_title'] if leaf['comp_title'] else ''}"
    )


def _body_text(leaf: dict) -> str:
    return (leaf["full_text"] or "").strip()[:2000]


def pool_embeddings(leaves: list[dict], leaf_embs, group_key: str):
    """Token-weighted mean-pool grouped by `group_key`.

    Returns (ordered_keys, pooled_matrix, key_to_row_idx).
    """
    import numpy as np
    by_group: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, le in enumerate(leaves):
        # Use simple char count as token-count proxy (cheap, accurate enough)
        weight = max(1.0, len(le["full_text"] or le["comp_title"]))
        by_group[le[group_key]].append((i, weight))

    keys = sorted(by_group.keys())
    out = np.zeros((len(keys), leaf_embs.shape[1]), dtype=np.float32)
    for gi, k in enumerate(keys):
        members = by_group[k]
        total_w = sum(w for _, w in members)
        for idx, w in members:
            out[gi] += (w / total_w) * leaf_embs[idx]
    # Re-normalize to unit length (so cosine works)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out /= norms
    return keys, out, {k: i for i, k in enumerate(keys)}


def main() -> int:
    log.info("Step 1/4: fetching active-leaf hierarchy from Neo4j…")
    leaves = fetch_hierarchy()
    log.info(f"  {len(leaves)} active leaves across "
              f"{len(set(le['norm_id'] for le in leaves))} norms, "
              f"{len(set(le['section_comp_id'] for le in leaves))} sections")

    log.info(f"Step 2/4: encoding leaves (multilingual-MiniLM-L12-v2)…")
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    # Encode header (topic) and body separately, then store a weighted sum so a
    # long body can't dilute the title's topic signal (see _HEADER_WEIGHT).
    headers = [_header_text(le) for le in leaves]
    bodies = [_body_text(le) for le in leaves]
    h_embs = model.encode(headers, batch_size=64, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    b_embs = model.encode([b or " " for b in bodies], batch_size=64,
                          convert_to_numpy=True, normalize_embeddings=True,
                          show_progress_bar=True).astype(np.float32)
    w = _HEADER_WEIGHT
    leaf_embs = np.empty_like(h_embs)
    for i in range(len(leaves)):
        # Empty-body leaves (e.g. format-A definitions whose text is in the
        # title) use the header alone.
        v = (w * h_embs[i] + (1.0 - w) * b_embs[i]) if bodies[i] else h_embs[i]
        nrm = float(np.linalg.norm(v))
        leaf_embs[i] = (v / nrm) if nrm > 0 else v

    log.info("Step 3/4: aggregating section + norm embeddings…")
    section_ids, section_embs, sec_idx = pool_embeddings(
        leaves, leaf_embs, group_key="section_comp_id")
    norm_ids, norm_embs, norm_idx = pool_embeddings(
        leaves, leaf_embs, group_key="norm_id")

    # Per-section's norm row index
    sec_to_norm: dict[str, str] = {le["section_comp_id"]: le["norm_id"]
                                    for le in leaves}
    section_norm_ix = np.array([norm_idx[sec_to_norm[s]]
                                 for s in section_ids], dtype=np.int32)

    # Per-leaf section + norm row indices
    leaf_section_ix = np.array([sec_idx[le["section_comp_id"]]
                                 for le in leaves], dtype=np.int32)
    leaf_norm_ix = np.array([norm_idx[le["norm_id"]]
                              for le in leaves], dtype=np.int32)

    leaf_ev_ids = np.array([le["ctv_id"] for le in leaves], dtype=object)
    leaf_comp_ids = np.array([le["comp_id"] for le in leaves], dtype=object)
    leaf_comp_local = np.array([le["comp_local_id"] for le in leaves], dtype=object)

    log.info(f"Step 4/4: writing {OUT.name}…")
    np.savez_compressed(
        OUT,
        norm_ids=np.array(norm_ids, dtype=object),
        norm_embs=norm_embs,
        section_ids=np.array(section_ids, dtype=object),
        section_norm_ix=section_norm_ix,
        section_embs=section_embs,
        leaf_ev_ids=leaf_ev_ids,
        leaf_comp_ids=leaf_comp_ids,
        leaf_comp_local=leaf_comp_local,
        leaf_section_ix=leaf_section_ix,
        leaf_norm_ix=leaf_norm_ix,
        leaf_embs=leaf_embs,
    )
    log.info(f"  ✓ wrote {OUT}")
    log.info(f"     norms={len(norm_ids)}  sections={len(section_ids)}  leaves={len(leaves)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
