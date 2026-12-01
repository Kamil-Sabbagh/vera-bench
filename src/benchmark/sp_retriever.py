"""Russian-SP hybrid retriever — mirrors src/rag/retriever.py.

Dispatches on QueryType from SPQueryPlanner. POINT_IN_TIME / PROVENANCE
use direct Cypher (the syntactical/version track — same advantage the
Brazilian pipeline had over dense_rag). SEMANTIC falls back to the
hierarchical topical retriever (SPHierarchicalRetriever).

When the question carries the route (norm + clause + optional date),
retrieval is deterministic: one Cypher round-trip, no scoring of
candidates. That's the property the user called out: "if the question
has the info of where to go it should be impossible to get lower value
than the dense rag".
"""
from __future__ import annotations
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional

from .sp_query_planner import SPQueryPlan, QueryType
from .sp_hierarchical_system import SPHierarchicalRetriever, Retrieved as HierRetrieved

log = logging.getLogger(__name__)


@dataclass
class SPRetrievalResult:
    """One retrieved clause + provenance."""
    norm_id:       str         # "sp_54_13330_2022"
    comp_id:       str         # e.g. "sp_54_13330_2022__5_8"
    comp_local_id: str         # "5.8"
    text:          str
    version_num:   Optional[int] = None
    date_start:    Optional[str] = None
    date_end:      Optional[str] = None
    is_active:     bool = True
    is_synthetic:  bool = False
    score:         float = 1.0
    source_path:   str = "cypher"   # "cypher" | "hierarchical"
    # Populated only for diff/comparison queries ("how did X change vs the
    # previous edition?"): the text of this clause's superseded predecessor
    # version, so the articulator can state the delta old→new.
    prev_text:         Optional[str] = None
    prev_version_label: Optional[str] = None  # e.g. "предыдущая редакция (до 2025-01-01)"


class _Records(list):
    """A materialized list of Neo4j records that also supports .single() so it's
    a drop-in for a neo4j Result in the retriever's call sites."""

    def single(self):
        return self[0] if self else None


class _TraceSession:
    """Wraps a Neo4j session so every .run(cypher, **params) is recorded into a
    trace list (the literal Cypher, its params, and the row count). Used to show
    the user EXACTLY which queries the retriever executed. Materializes each
    result to a list (queries here are small) so the count is known immediately."""

    def __init__(self, real, trace: list, label_ref: dict):
        self._real = real
        self._trace = trace
        self._label_ref = label_ref  # {"label": <current branch label>}

    def run(self, query, **params):
        records = _Records(self._real.run(query, **params))
        self._trace.append({
            "label":  self._label_ref.get("label", ""),
            "cypher": query.strip(),
            "params": {k: (v.isoformat() if hasattr(v, "isoformat") else v)
                       for k, v in params.items()},
            "rows":   len(records),
        })
        return records

    def __getattr__(self, name):
        return getattr(self._real, name)


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))


def _resolve_short_norm(short_nid: str, session) -> Optional[str]:
    """Map a short form like 'sp_54' to the full canonical norm_id 'sp_54_13330_2022'.

    If the short form already exists as a norm_id, return it. Otherwise
    pick the most recent matching norm by date_start.
    """
    if not short_nid:
        return None
    r = session.run(
        "MATCH (n:Norm {norm_id: $nid}) RETURN n.norm_id AS nid LIMIT 1",
        nid=short_nid,
    ).single()
    if r:
        return r["nid"]
    # Try ENDS / STARTS WITH matching to find a longer canonical id.
    # Example: short_nid='sp_54' → match 'sp_54_13330_2022'.
    r2 = list(session.run(
        """
        MATCH (n:Norm)
        WHERE n.norm_id STARTS WITH $prefix
          AND NOT coalesce(n.external, false)
          AND NOT coalesce(n.is_izm, false)
        RETURN n.norm_id AS nid
        ORDER BY n.norm_id DESC LIMIT 1
        """,
        prefix=short_nid + "_",
    ))
    if r2:
        return r2[0]["nid"]
    return None


def _resolve_norm(short_or_full: str, session) -> Optional[str]:
    """Return canonical norm_id (full form like 'sp_54_13330_2022') or None."""
    nid = _resolve_short_norm(short_or_full, session)
    return nid


class SPHybridRetriever:
    """Cypher-first retriever for the Russian SP corpus.

    Routes:
      POINT_IN_TIME → direct Cypher on (norm, clause, [date])
      PROVENANCE    → Cypher walks Action / SUPERSEDES / RESULTED_IN
      SEMANTIC      → delegates to SPHierarchicalRetriever (topical descent)
      HYBRID        → POINT_IN_TIME with date + (if no clause) keyword filter
    """

    def __init__(self, hierarchical: Optional[SPHierarchicalRetriever] = None):
        self._hier = hierarchical or SPHierarchicalRetriever()
        # Explainability trace: when enabled, every executed Cypher (+params+rows)
        # and each non-Cypher retrieval step is recorded for UI display.
        self.trace: Optional[list] = None
        self._label_ref: dict = {"label": ""}

    # ── tracing helpers ──────────────────────────────────────────────────────

    def _tracing(self, raw_session):
        """Wrap a session for Cypher tracing if a trace is active."""
        if self.trace is None:
            return raw_session
        return _TraceSession(raw_session, self.trace, self._label_ref)

    def _step(self, label: str):
        """Set the branch label attached to subsequent traced queries, and emit
        a marker step (for non-Cypher steps like embedding descent)."""
        self._label_ref["label"] = label

    def _note(self, label: str, detail: str, **extra):
        """Record a non-Cypher step (e.g. embedding descent) in the trace."""
        if self.trace is not None:
            self.trace.append({"label": label, "note": detail, **extra})

    # ── public dispatch ────────────────────────────────────────────────────

    def retrieve(self, plan: SPQueryPlan, top_k: int = 6,
                 explain: bool = False) -> List[SPRetrievalResult]:
        if explain:
            self.trace = []
            self._label_ref = {"label": ""}
        if plan.query_type == QueryType.POINT_IN_TIME:
            rows = self._retrieve_point_in_time(plan, top_k)
        elif plan.query_type == QueryType.PROVENANCE:
            rows = self._retrieve_provenance(plan, top_k)
        elif plan.query_type == QueryType.HYBRID:
            rows = self._retrieve_hybrid(plan, top_k)
        else:
            rows = self._retrieve_semantic(plan, top_k)
        # Diff/comparison query: enrich each retrieved active clause with its
        # superseded predecessor so the articulator can state the change.
        if getattr(plan, "wants_diff", False) and rows:
            self._step("diff: fetch superseded predecessor of each clause")
            self._attach_predecessors(rows)
        return rows

    # ── handlers ───────────────────────────────────────────────────────────

    def _retrieve_point_in_time(self, plan: SPQueryPlan, top_k: int) -> List[SPRetrievalResult]:
        """Direct Cypher to (norm, clause). Date filter if present, else active.

        If the planner found norm + clause: one round-trip, deterministic.
        If only clause: search across all norms for that local_id.
        If only norm: keyword-filtered active clauses of that norm.
        If neither: fall through to semantic.
        """
        drv = _driver()
        rows: list[SPRetrievalResult] = []
        try:
            with drv.session() as _raw:
                s = self._tracing(_raw)
                target_nid: Optional[str] = None
                if plan.target_norm:
                    self._step("resolve norm name → canonical norm_id")
                    target_nid = _resolve_norm(plan.target_norm, s)

                # Case A: norm + clause → exact lookup
                if target_nid and plan.target_local_id:
                    self._step("Case A: exact (norm + clause) lookup")
                    rows = self._cypher_exact_lookup(
                        s, target_nid, plan.target_local_id,
                        target_date=plan.target_date,
                        use_active=plan.use_active_only,
                    )
                    if rows:
                        return rows[:top_k]
                    # If exact lookup returned nothing (e.g. clause format
                    # mismatch), try fuzzy via ENDS WITH on local_id.
                    self._step("Case A fallback: fuzzy clause match (STARTS WITH)")
                    rows = self._cypher_clause_fuzzy(
                        s, target_nid, plan.target_local_id,
                        target_date=plan.target_date,
                        use_active=plan.use_active_only,
                    )
                    if rows:
                        return rows[:top_k]

                # Case B: only clause → search across all norms
                if plan.target_local_id and not target_nid:
                    self._step("Case B: clause id across all norms")
                    rows = self._cypher_clause_anywhere(
                        s, plan.target_local_id,
                        target_date=plan.target_date,
                        use_active=plan.use_active_only,
                    )
                    if rows:
                        return rows[:top_k]

                # Case C: only norm (no clause) → keyword-filtered active
                # clauses of that norm. Falls back to hierarchical descent
                # scoped to this norm to get embedding-based ranking.
                if target_nid and not plan.target_local_id:
                    self._step("Case C: norm named, no clause → embedding descent scoped to norm")
                    return self._retrieve_norm_scoped_topical(plan, target_nid, top_k)

        finally:
            drv.close()

        # Nothing structural matched → semantic fallback
        return self._retrieve_semantic(plan, top_k)

    def _retrieve_provenance(self, plan: SPQueryPlan, top_k: int) -> List[SPRetrievalResult]:
        """Walk Action / Изм nodes for amendment-history questions."""
        drv = _driver()
        rows: list[SPRetrievalResult] = []
        try:
            with drv.session() as _raw:
                s = self._tracing(_raw)
                if plan.target_norm:
                    self._step("resolve norm name → canonical norm_id")
                target_nid = _resolve_norm(plan.target_norm, s) if plan.target_norm else None

                # Case A: amendment number given → fetch all clauses changed by that Изм
                if plan.amendment_number is not None:
                    self._step("PROVENANCE Case A: clauses changed by amendment № N")
                    cypher = """
                    MATCH (izm:Norm {izm_number: $izm_n})-[:HAS_ACTION]->(a:Action)
                          -[:RESULTED_IN]->(v2:CTV)
                          <-[:HAS_VERSION]-(c:Component)
                    MATCH (v2)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                    MATCH (n:Norm)-[:HAS_COMPONENT]->(c)
                    RETURN n.norm_id        AS norm_id,
                           c.component_id   AS comp_id,
                           c.local_id       AS lid,
                           t.full_text      AS text,
                           v2.version_number AS vnum,
                           v2.is_active     AS active,
                           coalesce(v2.synthetic, false) AS synth,
                           toString(v2.date_start) AS ds,
                           toString(v2.date_end)   AS de
                    LIMIT $k
                    """
                    rows = [self._row(r, "cypher") for r in s.run(
                        cypher, izm_n=plan.amendment_number, k=top_k)]
                    if rows:
                        return rows

                # Case B: norm + clause → version history of that clause
                if target_nid and plan.target_local_id:
                    self._step("PROVENANCE Case B: full version history of the clause")
                    cypher = """
                    MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
                          -[:HAS_VERSION]->(v:CTV)
                    OPTIONAL MATCH (v)<-[:RESULTED_IN]-(a:Action)<-[:HAS_ACTION]-(izm:Norm)
                    MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                    RETURN n.norm_id      AS norm_id,
                           c.component_id AS comp_id,
                           c.local_id     AS lid,
                           t.full_text    AS text,
                           v.version_number AS vnum,
                           v.is_active    AS active,
                           coalesce(v.synthetic, false) AS synth,
                           toString(v.date_start) AS ds,
                           toString(v.date_end)   AS de
                    ORDER BY v.version_number DESC
                    LIMIT $k
                    """
                    rows = [self._row(r, "cypher") for r in s.run(
                        cypher, nid=target_nid, lid=plan.target_local_id, k=top_k)]
                    if rows:
                        return rows

        finally:
            drv.close()

        return self._retrieve_semantic(plan, top_k)

    def _retrieve_hybrid(self, plan: SPQueryPlan, top_k: int) -> List[SPRetrievalResult]:
        """Date present + (norm OR clause). For now: same as POINT_IN_TIME
        (with date_filter). If only date + no structural, falls through."""
        return self._retrieve_point_in_time(plan, top_k)

    def _retrieve_semantic(self, plan: SPQueryPlan, top_k: int) -> List[SPRetrievalResult]:
        """Topical hierarchical descent. No structural refs found in question."""
        self._step("SEMANTIC: embedding hierarchical descent (no Cypher)")
        self._note(
            "SEMANTIC: embedding hierarchical descent (no Cypher)",
            "Нет структурных ссылок в вопросе → косинусный поиск по эмбеддингам. "
            "Запрос кодируется (paraphrase-multilingual-MiniLM-L12-v2, 384-dim), "
            "затем по всем активным пунктам считается boosted = leaf_cosine "
            f"+ α·norm_cosine + β·section_cosine (α=β={self._hier.alpha_norm}); "
            "берётся top-K. Cypher не используется — это чисто векторный путь.",
            model="paraphrase-multilingual-MiniLM-L12-v2",
            formula="boosted = leaf + α·norm + β·section",
        )
        hier = self._hier.retrieve(plan.original_query)
        out = []
        for h in hier[:top_k]:
            out.append(SPRetrievalResult(
                norm_id=h.norm_id, comp_id=h.comp_id,
                comp_local_id=h.comp_local_id, text=h.text,
                score=h.score, source_path="hierarchical",
            ))
        return out

    def _retrieve_norm_scoped_topical(self, plan: SPQueryPlan, nid: str,
                                       top_k: int) -> List[SPRetrievalResult]:
        """Embedding-cosine over active leaves restricted to one Norm.

        This is the "norm is named, no clause" case. We use embedding
        cosine (not Cypher keyword) so the LITERAL synthetic-v2 text — the
        thing the question is actually looking for — ranks at the top.
        Matches the Brazilian flow's `_retrieve_text_search` fallback but
        using cosine, not regex CONTAINS.
        """
        # Find the norm's index in the hierarchical embedding cache.
        norm_idx = self._hier.norm_index_of(nid)
        if norm_idx is None:
            # Norm not in hier index (e.g. fully-superseded). Fall back to
            # Cypher top-N as a last resort.
            return self._cypher_norm_topn(nid, top_k)
        self._note(
            "embedding descent scoped to one norm",
            f"Норматив назван, но без пункта → косинусный поиск по эмбеддингам "
            f"среди активных пунктов ТОЛЬКО норматива {nid}; ранжирование "
            f"boosted = leaf + α·norm + β·section.",
            model="paraphrase-multilingual-MiniLM-L12-v2", norm=nid,
        )
        hits = self._hier.retrieve(plan.original_query, norm_filter_idx=norm_idx)
        out: list[SPRetrievalResult] = []
        for h in hits[:top_k]:
            out.append(SPRetrievalResult(
                norm_id=h.norm_id, comp_id=h.comp_id,
                comp_local_id=h.comp_local_id, text=h.text,
                score=h.score, source_path="hier:norm-scoped",
            ))
        if not out:
            return self._cypher_norm_topn(nid, top_k)
        return out

    def _cypher_norm_topn(self, nid: str, top_k: int) -> List[SPRetrievalResult]:
        drv = _driver()
        try:
            with drv.session() as _raw:
                s = self._tracing(_raw)
                self._step("fallback: first top-K active clauses of the norm")
                cypher = """
                MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
                      -[:HAS_VERSION]->(v:CTV {is_active: true})
                      -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                RETURN n.norm_id      AS norm_id,
                       c.component_id AS comp_id,
                       c.local_id     AS lid,
                       t.full_text    AS text,
                       v.version_number AS vnum,
                       v.is_active    AS active,
                       coalesce(v.synthetic, false) AS synth,
                       toString(v.date_start) AS ds,
                       toString(v.date_end)   AS de
                ORDER BY c.local_id LIMIT $k
                """
                return [self._row(r, "cypher") for r in s.run(
                    cypher, nid=nid, k=top_k)]
        finally:
            drv.close()

    # ── diff / comparison enrichment ──────────────────────────────────────

    def _attach_predecessors(self, rows: List[SPRetrievalResult]) -> None:
        """For each retrieved clause, look up the version that immediately
        preceded its active version and attach its text (mutates rows).

        The predecessor is the most-recent NON-active CTV of the same
        Component (highest version_number below the active one, falling back
        to latest date_start). This is what makes 'how did X change vs the
        previous edition?' answerable: the active text gives the new value,
        the predecessor text gives the old value.
        """
        drv = _driver()
        try:
            with drv.session() as _raw:
                s = self._tracing(_raw)
                for r in rows:
                    if not r.comp_id:
                        continue
                    rec = s.run(
                        """
                        MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
                        WHERE coalesce(v.is_active, false) = false
                        MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                        RETURN t.full_text          AS text,
                               v.version_number     AS vnum,
                               toString(v.date_start) AS ds,
                               toString(v.date_end)   AS de
                        ORDER BY coalesce(v.version_number, 0) DESC,
                                 v.date_start DESC
                        LIMIT 1
                        """,
                        cid=r.comp_id,
                    ).single()
                    prev = (rec["text"] if rec else "") or ""
                    # Only attach a genuine change: skip when the predecessor text
                    # is identical to the active version (a non-substantive prior
                    # CTV from loading would otherwise add noise).
                    if prev.strip() and prev.strip() != (r.text or "").strip():
                        r.prev_text = prev
                        end = rec["de"]
                        r.prev_version_label = (
                            f"предыдущая редакция (действовала до {end})"
                            if end else "предыдущая редакция"
                        )
        finally:
            drv.close()

    # ── small cypher helpers ──────────────────────────────────────────────

    def _cypher_exact_lookup(self, s, nid: str, lid: str, *,
                              target_date=None,
                              use_active: bool = True) -> List[SPRetrievalResult]:
        if target_date and not use_active:
            ts = target_date.isoformat()
            cypher = """
            MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
                  -[:HAS_VERSION]->(v:CTV)
            WHERE v.date_start <= date($td) AND (v.date_end IS NULL OR v.date_end > date($td))
            MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            RETURN n.norm_id      AS norm_id,
                   c.component_id AS comp_id,
                   c.local_id     AS lid,
                   t.full_text    AS text,
                   v.version_number AS vnum,
                   v.is_active    AS active,
                   coalesce(v.synthetic, false) AS synth,
                   toString(v.date_start) AS ds,
                   toString(v.date_end)   AS de
            LIMIT 3
            """
            return [self._row(r, "cypher") for r in s.run(
                cypher, nid=nid, lid=lid, td=ts)]
        # Active-only
        cypher = """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
              -[:HAS_VERSION]->(v:CTV {is_active: true})
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        RETURN n.norm_id      AS norm_id,
               c.component_id AS comp_id,
               c.local_id     AS lid,
               t.full_text    AS text,
               v.version_number AS vnum,
               v.is_active    AS active,
               coalesce(v.synthetic, false) AS synth,
               toString(v.date_start) AS ds,
               toString(v.date_end)   AS de
        LIMIT 3
        """
        return [self._row(r, "cypher") for r in s.run(cypher, nid=nid, lid=lid)]

    def _cypher_clause_fuzzy(self, s, nid: str, lid: str, *,
                              target_date=None,
                              use_active: bool = True) -> List[SPRetrievalResult]:
        """ENDS WITH search on local_id when exact match failed (handles
        cases where the question says 'пункт 5' but Neo4j has '5.1.1')."""
        cypher = """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
              -[:HAS_VERSION]->(v:CTV {is_active: true})
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE c.local_id = $lid OR c.local_id STARTS WITH ($lid + '.')
        RETURN n.norm_id      AS norm_id,
               c.component_id AS comp_id,
               c.local_id     AS lid,
               t.full_text    AS text,
               v.version_number AS vnum,
               v.is_active    AS active,
               coalesce(v.synthetic, false) AS synth,
               toString(v.date_start) AS ds,
               toString(v.date_end)   AS de
        ORDER BY c.local_id LIMIT 5
        """
        return [self._row(r, "cypher") for r in s.run(cypher, nid=nid, lid=lid)]

    def _cypher_clause_anywhere(self, s, lid: str, *,
                                 target_date=None,
                                 use_active: bool = True) -> List[SPRetrievalResult]:
        cypher = """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
              -[:HAS_VERSION]->(v:CTV {is_active: true})
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE NOT coalesce(n.external, false)
        RETURN n.norm_id      AS norm_id,
               c.component_id AS comp_id,
               c.local_id     AS lid,
               t.full_text    AS text,
               v.version_number AS vnum,
               v.is_active    AS active,
               coalesce(v.synthetic, false) AS synth,
               toString(v.date_start) AS ds,
               toString(v.date_end)   AS de
        LIMIT 5
        """
        return [self._row(r, "cypher") for r in s.run(cypher, lid=lid)]

    # ── utilities ──────────────────────────────────────────────────────────

    @staticmethod
    def _row(neo4j_record, source_path: str) -> SPRetrievalResult:
        r = neo4j_record
        return SPRetrievalResult(
            norm_id=r["norm_id"],
            comp_id=r["comp_id"],
            comp_local_id=r["lid"],
            text=r["text"] or "",
            version_num=r.get("vnum"),
            date_start=r.get("ds"),
            date_end=r.get("de"),
            is_active=bool(r.get("active", True)),
            is_synthetic=bool(r.get("synth", False)),
            source_path=source_path,
        )

    @staticmethod
    def _tokens_for_search(plan: SPQueryPlan) -> List[str]:
        """Russian-aware tokenization for keyword Cypher filter."""
        STOP = {"и", "в", "на", "с", "по", "что", "как", "к", "это", "то",
                "о", "об", "из", "от", "для", "не", "при", "если", "или",
                "а", "но", "же", "тот", "этот", "эта", "эти", "до", "после",
                "над", "под", "со", "ко", "есть", "быть", "был", "была",
                "были", "будет", "какие", "какой", "какая", "каких", "каким",
                "каков", "когда", "где", "почему", "зачем", "пункт", "пункте",
                "разделе", "раздел", "подраздел", "подразделы", "статья",
                "статье", "сп", "снип", "гост", "изменение", "изменения",
                "изм", "документ", "документы", "документов", "редакция",
                "редакции", "норматив", "нормативе", "норме"}
        q = (plan.semantic_query or plan.original_query).lower()
        toks = [t for t in re.findall(r"[\w\-]+", q) if len(t) > 2]
        return [t for t in toks if t not in STOP and not t.isdigit()][:8]
