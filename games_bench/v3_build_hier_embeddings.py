#!/usr/bin/env python3
"""Build the 3-level hierarchical-descent embeddings for the Games v3 corpus
by REUSING the exact logic of scripts/build_sp_hierarchical_embeddings.py
against OUR Neo4j (the one loaded by v3_neo4j_loader.py).

Additive file. It imports the SP build script's functions (fetch_hierarchy,
pool_embeddings, _header_text, _body_text, _HEADER_WEIGHT) so the npz key
structure is byte-for-byte identical to what SPHierarchicalRetriever expects.
The only thing we change is the OUTPUT path.

Output: data/graphs/games_v3_hier_embeddings.npz

Usage:
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=satgraphrag123 \
        .venv/bin/python3 games_bench/v3_build_hier_embeddings.py
"""
from __future__ import annotations
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
log = logging.getLogger("games_hier_embed")

OUT = REPO / "data" / "graphs" / "games_v3_hier_embeddings.npz"


def main() -> int:
    os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
    os.environ.setdefault("NEO4J_USER", "neo4j")
    os.environ.setdefault("NEO4J_PASSWORD", "satgraphrag123")

    # Import the SP build script and reuse its functions unchanged.
    from scripts.build_sp_hierarchical_embeddings import (
        fetch_hierarchy, pool_embeddings, _header_text, _body_text, _HEADER_WEIGHT,
    )
    import numpy as np

    log.info("Step 1/4: fetching active-leaf hierarchy from Neo4j (Games v3)...")
    leaves = fetch_hierarchy()
    log.info(f"  {len(leaves)} active leaves across "
             f"{len(set(le['norm_id'] for le in leaves))} norms, "
             f"{len(set(le['section_comp_id'] for le in leaves))} sections")

    log.info("Step 2/4: encoding leaves (paraphrase-multilingual-MiniLM-L12-v2)...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    headers = [_header_text(le) for le in leaves]
    bodies = [_body_text(le) for le in leaves]
    h_embs = model.encode(headers, batch_size=64, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    b_embs = model.encode([b or " " for b in bodies], batch_size=64,
                          convert_to_numpy=True, normalize_embeddings=True,
                          show_progress_bar=False).astype(np.float32)
    w = _HEADER_WEIGHT
    leaf_embs = np.empty_like(h_embs)
    for i in range(len(leaves)):
        v = (w * h_embs[i] + (1.0 - w) * b_embs[i]) if bodies[i] else h_embs[i]
        nrm = float(np.linalg.norm(v))
        leaf_embs[i] = (v / nrm) if nrm > 0 else v

    log.info("Step 3/4: aggregating section + norm embeddings...")
    section_ids, section_embs, sec_idx = pool_embeddings(
        leaves, leaf_embs, group_key="section_comp_id")
    norm_ids, norm_embs, norm_idx = pool_embeddings(
        leaves, leaf_embs, group_key="norm_id")

    sec_to_norm = {le["section_comp_id"]: le["norm_id"] for le in leaves}
    section_norm_ix = np.array([norm_idx[sec_to_norm[s]] for s in section_ids],
                               dtype=np.int32)
    leaf_section_ix = np.array([sec_idx[le["section_comp_id"]] for le in leaves],
                               dtype=np.int32)
    leaf_norm_ix = np.array([norm_idx[le["norm_id"]] for le in leaves],
                            dtype=np.int32)
    leaf_ev_ids = np.array([le["ctv_id"] for le in leaves], dtype=object)
    leaf_comp_ids = np.array([le["comp_id"] for le in leaves], dtype=object)
    leaf_comp_local = np.array([le["comp_local_id"] for le in leaves], dtype=object)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Step 4/4: writing {OUT.name}...")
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
    log.info(f"  wrote {OUT}")
    log.info(f"     norms={len(norm_ids)}  sections={len(section_ids)}  leaves={len(leaves)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
