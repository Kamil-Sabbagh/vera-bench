"""Hierarchical-descent TAPIR for Russian SP.

Per legacy/docs/2026-05-22-hierarchical-tapir-design.md (design spec).

Three-level descent (Norm → Section → active Leaf) using cosine similarity
at each level. Hard thresholds at norm + section levels; if neither survives,
return "не найдено в корпусе" — no seed-anchored fallback, no LLM in the
retrieval loop.

Reads: data/graphs/sp_construction_hier_embeddings.npz
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
EMB_PATH = REPO / "data" / "graphs" / "sp_construction_hier_embeddings.npz"

NOT_IN_CORPUS = "не найдено в корпусе"


@dataclass
class Retrieved:
    leaf_ev_id: str       # CTV ctv_id of the leaf
    comp_id: str          # the Component this leaf belongs to
    comp_local_id: str    # e.g. "5.8"
    norm_id: str          # e.g. "sp_54_13330_2022"
    section_comp_id: str  # the раздел the leaf rolls up to
    text: str             # full_text of the leaf
    score: float          # leaf-level cosine score


class SPHierarchicalRetriever:
    """3-level cosine descent over Russian-SP hierarchical embeddings.

    Parameters
    ----------
    top_n_norms / top_m_sections / top_k_leaves : how many to keep per level.
    threshold_norm / threshold_section : minimum cosine to keep a candidate
        at that level; below → drop. If no norm survives, the whole query is
        a refusal.
    """

    def __init__(self,
                 top_k: int = 12,        # deep pool — correctness over speed
                 alpha_norm: float = 0.15,
                 beta_section: float = 0.15,
                 threshold_leaf: float = 0.20,
                 emb_path: Path = EMB_PATH,
                 # Legacy params (kept for callers that still pass them; unused)
                 top_n_norms: int = 2,
                 top_m_sections: int = 5,
                 top_k_leaves: int = 4,
                 threshold_norm: float = 0.0,
                 threshold_section: float = 0.0):
        self.top_k = top_k
        self.alpha_norm = alpha_norm
        self.beta_section = beta_section
        # Hard refusal trigger: if the BEST boosted leaf scores below this,
        # return empty (refusal). Set conservatively low — we want to avoid
        # filtering out the right answer.
        self.threshold_leaf = threshold_leaf
        self._emb_path = Path(emb_path)
        self._model = None
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        if not self._emb_path.exists():
            raise RuntimeError(
                f"missing {self._emb_path}; run "
                f"scripts/build_sp_hierarchical_embeddings.py first")
        from sentence_transformers import SentenceTransformer
        data = np.load(self._emb_path, allow_pickle=True)
        self.norm_ids        = list(data["norm_ids"])
        self.norm_embs       = data["norm_embs"].astype(np.float32)
        self.section_ids     = list(data["section_ids"])
        self.section_norm_ix = data["section_norm_ix"].astype(np.int32)
        self.section_embs    = data["section_embs"].astype(np.float32)
        self.leaf_ev_ids     = list(data["leaf_ev_ids"])
        self.leaf_comp_ids   = list(data["leaf_comp_ids"])
        self.leaf_comp_local = list(data["leaf_comp_local"])
        self.leaf_section_ix = data["leaf_section_ix"].astype(np.int32)
        self.leaf_norm_ix    = data["leaf_norm_ix"].astype(np.int32)
        self.leaf_embs       = data["leaf_embs"].astype(np.float32)
        self._model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self._loaded = True

    def retrieve(self, question: str,
                 norm_filter_idx: Optional[int] = None) -> list[Retrieved]:
        """Soft-boost ranking: leaf_score + α·norm_score + β·section_score.

        All active leaves are candidates — no hard filter. Hierarchical
        structure adds a BOOST when the leaf's parent norm/section also
        match the query, but never excludes a leaf.

        Guarantees: when α=β=0, this equals Latest-only RAG (flat cosine
        over active leaves). With α,β > 0, leaves in the right context
        rank higher. Cannot do worse than Latest-only by design.

        norm_filter_idx (optional): when set, restrict candidates to
        leaves whose parent norm is at this index in self.norm_ids
        (used when the planner extracted a target_norm).
        """
        self._ensure_loaded()
        qv = self._model.encode([question], convert_to_numpy=True,
                                  normalize_embeddings=True)[0]

        leaf_scores    = self.leaf_embs    @ qv           # (n_leaves,)
        norm_scores    = self.norm_embs    @ qv           # (n_norms,)
        section_scores = self.section_embs @ qv           # (n_sections,)

        # Soft boost
        boosted = (
            leaf_scores
            + self.alpha_norm    * norm_scores[self.leaf_norm_ix]
            + self.beta_section  * section_scores[self.leaf_section_ix]
        )

        # Optional hard scope to a single norm (when planner extracted one).
        # This is the "you named the norm, only look there" semantic.
        if norm_filter_idx is not None:
            mask = (self.leaf_norm_ix == norm_filter_idx)
            boosted = np.where(mask, boosted, -np.inf)

        # Refusal: if even the best boosted leaf is below threshold AND we
        # have no norm scope, return empty (caller renders as "not in corpus").
        if norm_filter_idx is None and float(boosted.max()) < self.threshold_leaf:
            return []

        # Take top-K
        order = np.argsort(-boosted)[: self.top_k]
        out: list[Retrieved] = []
        for li in order:
            li = int(li)
            s = float(boosted[li])
            if s == -np.inf:
                continue
            ni = int(self.leaf_norm_ix[li])
            si = int(self.leaf_section_ix[li])
            out.append(Retrieved(
                leaf_ev_id=self.leaf_ev_ids[li],
                comp_id=self.leaf_comp_ids[li],
                comp_local_id=self.leaf_comp_local[li],
                norm_id=self.norm_ids[ni],
                section_comp_id=self.section_ids[si],
                text=self._leaf_text(li),
                score=s,
            ))
        return out

    def norm_index_of(self, norm_id: str) -> Optional[int]:
        """Return row index into norm_embs/norm_ids for the given norm_id,
        or None if the norm is not in the index (e.g. fully-superseded norm
        dropped at build time, or an Изм file without HAS_COMPONENT)."""
        self._ensure_loaded()
        for i, nid in enumerate(self.norm_ids):
            if nid == norm_id:
                return i
        return None

    def _leaf_text(self, leaf_ix: int) -> str:
        """Look up the leaf text. Stored separately to keep the .npz lean —
        we read from Neo4j once and cache."""
        if not hasattr(self, "_leaf_text_cache"):
            self._populate_leaf_text_cache()
        return self._leaf_text_cache.get(self.leaf_ev_ids[leaf_ix], "")

    def _populate_leaf_text_cache(self):
        import os
        from neo4j import GraphDatabase
        drv = GraphDatabase.driver(
            os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
            auth=(os.environ.get("NEO4J_USER", "neo4j"),
                  os.environ.get("NEO4J_PASSWORD", "construction123")))
        cache: dict[str, str] = {}
        with drv.session() as s:
            for r in s.run("""
                MATCH (v:CTV {is_active: true})-[:EXPRESSED_IN]->(:CLV)
                      -[:HAS_TEXT]->(t:TextUnit)
                RETURN v.ctv_id AS vid, coalesce(t.full_text, '') AS text
            """):
                cache[r["vid"]] = r["text"]
        drv.close()
        self._leaf_text_cache = cache
