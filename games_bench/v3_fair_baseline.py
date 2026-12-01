#!/usr/bin/env python3
"""FAIR version-aware tier-2 baseline for Games v3 (the spec §0 comparator).

WHY THIS EXISTS
---------------
Two A* judges rejected the v3 result because the comparator was a date-BLIND
flat dense STRAWMAN (te3-small over ACTIVE-only leaves). That is the spec's
*tier 1* (version-blind), NOT the *tier 2* (fair, version-aware) baseline the
contribution question requires (tier 3 vs tier 2, never tier 3 vs tier 1).

This module builds the GENUINELY FAIR non-graph baseline that has the SAME
information OURS has — nothing withheld — and differs from OURS in exactly ONE
thing: the *structural/graph traversal* step. Specifically it has:

  * the SAME ENCODER OURS's hierarchical path uses
    (paraphrase-multilingual-MiniLM-L12-v2), so the encoder is held constant
    across OURS and tier-2 (fixes the judges' encoder-confound finding F8 — the
    old strawman used te3-small, a different encoder);
  * an index over the FULL CTV text history (EVERY (clause,version) text,
    NOT active-only), exactly the historical text OURS's full-history index
    sees — so a repealed clause's text is locatable;
  * the SAME validity intervals OURS reads (CTV date_start / date_end /
    is_active) for VERSION-FILTERING;
  * the SAME __REMOVED__ sentinel + the SAME removal rule (no covering CTV at
    the asked date / no active CTV for a date-less query -> removed).

It is NOT a graph database: it does plain dense cosine to LOCATE the topic's
clause, then applies the version-filter / removal rule by reading the located
component's CTV intervals. The ONLY difference from OURS is that OURS LOCATES
the clause by hierarchical graph descent (3-level §-label tree) whereas tier-2
locates it by flat dense over the full-history index. Everything downstream
(interval filter, removal sentinel) is identical. So if OURS beats tier-2, it
is the *structural location* that helped; if they tie, the graph added nothing
on that category. That is the honest contrast the spec demands.

It reads ONLY the ingested CTV/interval/text data — the same data both systems
get. No gold log, no extra metadata.

This is an ADDITIVE module; it does not touch core.py / freeze.py / src/*.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Optional

_DATA = Path(__file__).resolve().parent / "data"

# Same removal sentinel OURS emits (kept in sync with v3_real_method).
REMOVED_SENTINEL = "__REMOVED__"

# Same encoder OURS's hierarchical path uses — held constant to kill the
# encoder confound (F8). Both OURS and tier-2 locate clauses with THIS model.
ENCODER_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class FairVersionAwareBaseline:
    """Non-graph, version-aware tier-2 baseline (spec §0 tier 2).

    Build once from Neo4j: every (component, CTV) text + that CTV's validity
    interval (date_start, date_end, is_active) + the component local_id, scoped
    by game (norm). Locate by dense cosine over the FULL history; version-filter
    + removal by reading the located component's intervals — the SAME rule OURS
    uses, the SAME sentinel OURS emits.
    """

    def __init__(self, drv):
        self.drv = drv
        self._built = False

    # ── build the full-history index (parity of information with OURS) ────────
    def _build(self):
        from sentence_transformers import SentenceTransformer
        import numpy as np
        self._np = np
        self.model = SentenceTransformer(ENCODER_NAME)
        with self.drv.session() as s:
            rows = list(s.run(
                """
                MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
                      -[:HAS_VERSION]->(v:CTV)
                      -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                WHERE NOT coalesce(n.is_izm, false)
                RETURN n.norm_id AS norm, c.component_id AS cid, c.local_id AS lid,
                       t.full_text AS text, v.version_number AS vnum,
                       toString(v.date_start) AS ds, toString(v.date_end) AS de,
                       coalesce(v.is_active, false) AS act
                """))
        # One row per (component, version-text), INCLUDING repealed clauses'
        # historical text (the active-only index would omit these). This is the
        # FULL CTV text history — exactly what OURS's HistoricalTopicIndex sees.
        self.meta = [{"norm": r["norm"], "cid": r["cid"], "lid": r["lid"],
                      "text": r["text"], "vnum": r["vnum"],
                      "ds": r["ds"], "de": r["de"], "act": bool(r["act"])}
                     for r in rows]
        self.emb = self.model.encode(
            [m["text"] for m in self.meta], batch_size=64,
            convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False).astype(np.float32)
        self._built = True

    # ── locate the topic's clause by dense cosine (the NON-graph step) ───────
    def _best_component(self, query: str, game: Optional[str]) -> Optional[dict]:
        """Best-matching COMPONENT for the topic across the full history,
        scoped to the named game. Mirrors OURS's full-history topical match —
        same encoder, same full-history corpus — so the ONLY difference from
        OURS is that OURS descends the §-label hierarchy instead."""
        if not self._built:
            self._build()
        np = self._np
        q = self.model.encode([query], convert_to_numpy=True,
                              normalize_embeddings=True).astype(np.float32)[0]
        scores = self.emb @ q
        order = np.argsort(-scores)
        for i in order:
            m = self.meta[int(i)]
            if game is None or m["norm"] == game:
                return {"cid": m["cid"], "lid": m["lid"],
                        "score": float(scores[int(i)]), "vnum": m["vnum"]}
        return None

    # ── version-filter / removal using the SAME intervals OURS reads ─────────
    def _ctv_at_date(self, comp_id: str, target_date: date) -> Optional[dict]:
        """The CTV in force at the date: date_start <= d AND (date_end IS NULL
        OR date_end > d). SAME predicate sp_retriever uses (and OURS's
        asof_text_for_component)."""
        with self.drv.session() as s:
            r = s.run(
                """
                MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
                WHERE v.date_start <= date($td) AND (v.date_end IS NULL OR v.date_end > date($td))
                MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                RETURN t.full_text AS text, v.version_number AS vnum,
                       toString(v.date_start) AS ds, toString(v.date_end) AS de
                LIMIT 1
                """, cid=comp_id, td=target_date.isoformat()).single()
            if not r:
                return None
            return {"text": r["text"], "vnum": r["vnum"], "ds": r["ds"], "de": r["de"]}

    def _active_ctv(self, comp_id: str) -> Optional[dict]:
        """The active (latest-edition) CTV for a date-less 'current' query.
        A repealed clause has NONE -> removed."""
        with self.drv.session() as s:
            r = s.run(
                """
                MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV {is_active: true})
                MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
                RETURN t.full_text AS text, v.version_number AS vnum,
                       toString(v.date_start) AS ds, toString(v.date_end) AS de
                LIMIT 1
                """, cid=comp_id).single()
            if not r:
                return None
            return {"text": r["text"], "vnum": r["vnum"], "ds": r["ds"], "de": r["de"]}

    def _repeal_year(self, comp_id: str) -> Optional[int]:
        """The edition year a (repealed) clause stopped being in force = latest
        date_end across its CTV chain, IFF it has no active CTV. SAME rule as
        OURS's clause_repeal_year."""
        with self.drv.session() as s:
            if self._active_ctv(comp_id) is not None:
                return None
            r = s.run(
                """
                MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
                WHERE v.date_end IS NOT NULL
                RETURN toString(max(v.date_end)) AS de
                """, cid=comp_id).single()
            if not r or not r["de"]:
                return None
            return int(r["de"][:4])

    # ── public retrieval API (mirrors OURS's decision flow) ──────────────────
    def retrieve(self, query: str, game: Optional[str],
                 target_date: Optional[date]) -> dict:
        """Return {text, lid, removed, repeal_year, located_cid, score, vnum}.

        Decision flow — identical to OURS except the LOCATE step is flat dense:
          1. LOCATE the topic clause by dense cosine over the full history.
          2. VERSION-FILTER: as-of date -> CTV with date_start<=d<date_end;
             date-less -> the active CTV.
          3. REMOVAL: if no covering CTV (as-of) / no active CTV (date-less)
             -> emit the SAME __REMOVED__ sentinel + the repeal edition year.
        """
        loc = self._best_component(query, game)
        if loc is None:
            return {"text": "", "lid": None, "removed": False,
                    "repeal_year": None, "located_cid": None, "score": None,
                    "vnum": None}
        cid, lid = loc["cid"], loc["lid"]

        if target_date is not None:
            ctv = self._ctv_at_date(cid, target_date)
            if ctv is None:                                    # repealed by then
                ry = self._repeal_year(cid)
                txt = (f"{REMOVED_SENTINEL}: no such rule in force"
                       + (f" (repealed in the {ry} edition)" if ry else ""))
                return {"text": txt, "lid": lid, "removed": True,
                        "repeal_year": ry, "located_cid": cid,
                        "score": loc["score"], "vnum": None}
            return {"text": f"[§{lid}] {ctv['text']}", "lid": lid,
                    "removed": False, "repeal_year": None, "located_cid": cid,
                    "score": loc["score"], "vnum": ctv["vnum"]}

        # date-less "current" query -> active CTV (or removed if none active).
        ctv = self._active_ctv(cid)
        if ctv is None:
            ry = self._repeal_year(cid)
            txt = (f"{REMOVED_SENTINEL}: no such rule in force"
                   + (f" (repealed in the {ry} edition)" if ry else ""))
            return {"text": txt, "lid": lid, "removed": True,
                    "repeal_year": ry, "located_cid": cid,
                    "score": loc["score"], "vnum": None}
        return {"text": f"[§{lid}] {ctv['text']}", "lid": lid, "removed": False,
                "repeal_year": None, "located_cid": cid, "score": loc["score"],
                "vnum": ctv["vnum"]}

    def change_text(self, query: str, game: Optional[str],
                    target_local_id: Optional[str] = None) -> dict:
        """CHANGE category for the fair baseline. A "what did Amendment No. N
        of YEAR change about X" question's gold is the POST-amendment text. In
        this corpus the post-amendment text is the clause's ACTIVE (latest) CTV
        — the amendment year falls between editions, so a date-filter on it
        returns the OLD text; the amended text only takes force at the next
        edition (verified). The fair baseline therefore: locate the topic clause
        by dense over the full history, then return its ACTIVE CTV text. It uses
        only the ingested active flag + text (no graph amendment walk, no gold).
        Honest parity: OURS uses a graph amendment walk; this uses dense-locate +
        the active version — the ONLY difference is the location step."""
        # If a §-label is supplied, prefer the dense match but require it to be
        # the right component is NOT allowed (that would leak gold). We locate by
        # content only — same as OURS's location must, for fairness.
        loc = self._best_component(query, game)
        if loc is None:
            return {"text": "", "lid": None, "located_cid": None, "score": None}
        ctv = self._active_ctv(loc["cid"])
        if ctv is None:
            return {"text": "", "lid": loc["lid"], "located_cid": loc["cid"],
                    "score": loc["score"]}
        return {"text": f"[§{loc['lid']}] {ctv['text']}", "lid": loc["lid"],
                "located_cid": loc["cid"], "score": loc["score"],
                "vnum": ctv["vnum"]}

    # ── amendment records the baseline has (number/year/changed_labels) ──────
    _amend_records = None

    @classmethod
    def _amendments(cls) -> dict:
        """The SAME ingested amendment records OURS's graph carries (each amendment's
        number, year, changed_labels). Loaded once from v3_amendments.json — this is
        not a graph traversal, just the parsed amendment metadata the baseline has."""
        if cls._amend_records is None:
            cls._amend_records = json.loads((_DATA / "v3_amendments.json").read_text())
        return cls._amend_records

    def amendment_id(self, query: str, game: Optional[str]) -> dict:
        """AMENDMENT-IDENTIFICATION ("which amendment changed X") for tier2_fair —
        the INVERSE of change_text. (1) LOCATE the topic's clause by dense cosine
        over the full history (the SAME non-graph locate). (2) From the parsed
        amendment records, find the amendment(s) whose changed_labels include the
        located clause's local_id; report the EARLIEST (gold convention) as
        "Amendment No. N of YYYY". Only the LOCATE step differs from OURS (which
        walks the graph), so this is expected to TIE OURS.
        Returns {text, lid, located_cid, score, candidates}."""
        loc = self._best_component(query, game)
        if loc is None:
            return {"text": "", "lid": None, "located_cid": None, "score": None,
                    "candidates": []}
        lid = loc["lid"]
        recs = self._amendments().get(game, [])
        hits = [a for a in recs if lid in a.get("changed_labels", [])]
        hits = sorted(hits, key=lambda a: (a["year"], a["number"]))
        cands = [f"No. {a['number']} of {a['year']}" for a in hits]
        if not hits:
            return {"text": "", "lid": lid, "located_cid": loc["cid"],
                    "score": loc["score"], "candidates": cands}
        am = hits[0]
        return {"text": f"Amendment No. {am['number']} of {am['year']}", "lid": lid,
                "located_cid": loc["cid"], "score": loc["score"], "candidates": cands}

    def first_appearance_year(self, query: str, game: Optional[str]) -> Optional[int]:
        """PROVENANCE for the fair baseline: locate the topic clause by dense,
        then read the date_start of its EARLIEST CTV. This is metadata the
        baseline legitimately has (the intervals are ingested) — it is NOT a
        graph traversal, just reading the located component's own CTV chain.
        Parity with OURS, whose provenance walks the same first CTV."""
        loc = self._best_component(query, game)
        if loc is None:
            return None
        with self.drv.session() as s:
            r = s.run(
                """
                MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
                RETURN toString(v.date_start) AS ds
                ORDER BY v.version_number ASC LIMIT 1
                """, cid=loc["cid"]).single()
            if not r or not r["ds"]:
                return None
            return int(r["ds"][:4])

    # ─────────────────────────────────────────────────────────────────────────
    # RAG-UPGRADE (v3_rag) — the FAIR side of the upgraded pipeline.
    #
    # The upgraded pipeline replaces the v1.5 MiniLM-dense LOCATE with the SHARED
    # te3-large + BM25 (RRF) HYBRID locate, and adds a Qwen READER over the top-K
    # date-resolved candidates. To keep the OURS-vs-fair comparison honest, the
    # fair baseline gets the IDENTICAL retrieve+read stack — the ONLY difference
    # remaining is the structural locate step: the fair baseline uses the FLAT
    # hybrid locate (no §-label graph tree, no graph amendment walk); OURS layers
    # the structural graph step (hierarchical descent / inverse amendment walk)
    # on top of the same te3-large+hybrid+reader.
    #
    # These methods take the SHARED Te3LargeUnitIndex (built once in the runner)
    # so the fair baseline and OURS share the SAME dense index — only the
    # selection logic differs.
    # ─────────────────────────────────────────────────────────────────────────

    def _resolve_at_date(self, cid: str, lid: str, target_date):
        """Resolve a located component to a reader candidate at the target date
        (or active if date-less). Returns {label, year, text, removed, repeal_year}.
        SAME interval/removal logic as `retrieve` — reused for the reader."""
        if target_date is not None:
            ctv = self._ctv_at_date(cid, target_date)
            if ctv is None:
                ry = self._repeal_year(cid)
                return {"label": lid, "year": (ry or target_date.year),
                        "text": (f"This rule has been REMOVED / repealed; no "
                                 f"such rule is in force"
                                 + (f" (repealed in the {ry} edition)." if ry else ".")),
                        "removed": True, "repeal_year": ry}
            return {"label": lid, "year": int(ctv["ds"][:4]) if ctv["ds"] else None,
                    "text": ctv["text"], "removed": False, "repeal_year": None}
        ctv = self._active_ctv(cid)
        if ctv is None:
            ry = self._repeal_year(cid)
            return {"label": lid, "year": ry,
                    "text": (f"This rule has been REMOVED / repealed; no such "
                             f"rule is in force"
                             + (f" (repealed in the {ry} edition)." if ry else ".")),
                    "removed": True, "repeal_year": ry}
        return {"label": lid, "year": int(ctv["ds"][:4]) if ctv["ds"] else None,
                "text": ctv["text"], "removed": False, "repeal_year": None}

    def rag_candidates(self, index, query: str, game, target_date, k: int = 5):
        """FLAT hybrid locate (te3-large + BM25 RRF, NO graph), then resolve each
        of the top-K DISTINCT components to its in-force version at target_date.
        Returns (located_topk_lids, reader_candidates)."""
        from games_bench.v3_rag import hybrid_locate
        topk = hybrid_locate(index, query, game, k=k)
        cands = [self._resolve_at_date(c["cid"], c["lid"], target_date) for c in topk]
        return [c["lid"] for c in topk], cands

    def rag_amendment_candidates(self, index, query: str, game, k: int = 5):
        """AMENDMENT-ID for the fair side: FLAT hybrid locate, then for EACH of
        the top-K located clauses look up (from the parsed amendment records — the
        SAME records OURS's graph carries) which amendment(s) changed it. Build
        reader candidates labelled with the amendment string. No graph walk — the
        ONLY difference from OURS is the flat (vs graph) locate of the clause."""
        from games_bench.v3_rag import hybrid_locate
        topk = hybrid_locate(index, query, game, k=k)
        recs = self._amendments().get(game, [])
        cands, lids = [], []
        for c in topk:
            lids.append(c["lid"])
            hits = sorted([a for a in recs if c["lid"] in a.get("changed_labels", [])],
                          key=lambda a: (a["year"], a["number"]))
            if hits:
                am = hits[0]
                cands.append({"label": c["lid"], "year": am["year"],
                              "text": f"Amendment No. {am['number']} of {am['year']} "
                                      f"changed §{c['lid']}."})
            else:
                cands.append({"label": c["lid"], "year": None,
                              "text": f"§{c['lid']}: no amendment on record changed "
                                      f"this clause."})
        return lids, cands

    def rag_provenance_candidates(self, index, query: str, game, k: int = 5):
        """PROVENANCE for the fair side: FLAT hybrid locate, then for each top-K
        clause read the date_start of its earliest CTV (ingested interval, not a
        graph walk). Reader candidates labelled with the first-appearance year."""
        from games_bench.v3_rag import hybrid_locate
        topk = hybrid_locate(index, query, game, k=k)
        cands, lids = [], []
        with self.drv.session() as s:
            for c in topk:
                lids.append(c["lid"])
                r = s.run(
                    """
                    MATCH (cc:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
                    RETURN toString(v.date_start) AS ds
                    ORDER BY v.version_number ASC LIMIT 1
                    """, cid=c["cid"]).single()
                yr = int(r["ds"][:4]) if (r and r["ds"]) else None
                cands.append({"label": c["lid"], "year": yr,
                              "text": f"§{c['lid']} was first introduced in the "
                                      f"{yr} edition." if yr else f"§{c['lid']}: "
                                      f"first-appearance year unknown."})
        return lids, cands

    def rag_change_candidates(self, index, query: str, game,
                              amendment_number, k: int = 5):
        """CHANGE for tier2_fair — SYMMETRIC with OURS (reviewer-mandated fix).

        The PREVIOUS fair change path returned the clause's ACTIVE text
        (rag_candidates with target_date=None). That was a hidden handicap: a
        "what did Amendment N change about X" question's gold is the version the
        amendment PRODUCED, and OURS was handed exactly that (via its graph
        amendment-walk) while the fair reader got only the active text and a
        "how did it change" prompt — so it hallucinated a wrong before/after.

        Now the fair baseline FLAT-hybrid-locates the topic clause and resolves
        THAT clause to the text the named amendment produced, using the SAME
        ingested amendment record + CTV chain OURS's graph walk yields (this is
        ingested metadata both systems hold, not a graph traversal). The located
        clause is surfaced FIRST, exactly as OURS. The ONLY remaining difference
        from OURS is the LOCATE step (flat hybrid vs OURS's amendment graph-walk).
        If a located clause was NOT touched by the amendment, it falls back to
        that clause's active text (no free lunch)."""
        from games_bench.v3_rag import hybrid_locate
        from games_bench.v3_real_method import amendment_produced_text
        topk = hybrid_locate(index, query, game, k=k)
        rows = (amendment_produced_text(self.drv, game, amendment_number)
                if amendment_number else [])
        by_lid = {r["lid"]: r for r in rows}
        cands, lids = [], []
        for c in topk:
            lids.append(c["lid"])
            if c["lid"] in by_lid:
                r = by_lid[c["lid"]]
                cands.append({"label": r["lid"],
                              "year": int(r["ds"][:4]) if r["ds"] else None,
                              "text": r["text"]})
            else:
                res = self._resolve_at_date(c["cid"], c["lid"], None)
                cands.append({"label": res["label"], "year": res["year"],
                              "text": res["text"]})
        return lids, cands
