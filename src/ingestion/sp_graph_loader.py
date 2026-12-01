"""Load parsed СП (Свод правил) documents into Neo4j with the LRMoo schema.

Each `.mmd` file produced by SberOCR → parsed by `src/parser/sp_parser.py` →
becomes a Norm + Component tree + CTV/CLV/TextUnit chain. Izm files become
Action nodes with RESULTED_IN edges to the components they amend.

Target schema (same as Brazilian Constitution, see src/graph/schema.py):

    Norm (norm_id, official_id, title, approval_date, supersedes_id)
      └─[:HAS_COMPONENT]→ Component (component_id, type, title, level, ...)
                            └─[:HAS_CHILD]→ Component (recursive)
                            └─[:HAS_VERSION]→ CTV (ctv_id, version_number,
                                                    date_start, date_end,
                                                    is_active, change_type)
                                                └─[:EXPRESSED_IN]→ CLV (clv_id, language)
                                                                    └─[:HAS_TEXT]→ TextUnit (text_id, full_text)
    Norm ──[:REFERENCES]──→ Norm                 # cross-doc citation
    Action (action_id, amendment_number, amendment_date, description, source_norm_id)
      └─[:RESULTED_IN]→ CTV                       # amendment outcome edge

Two corpus-specific decisions:
1. Every Component gets exactly one CTV (the active one) unless an Izm modifies
   it. Active version's date_start = norm.approval_date.
2. Izm operations that target a clause we *don't have* (because the OCR'd
   SP-54 is the 2022 edition and Izm files target the 2016 edition) become
   Action nodes with `target_resolved=false` and no RESULTED_IN edge — they're
   visible in the graph as honest "orphan amendments" rather than silently
   dropped.

Usage::

    from src.ingestion.sp_graph_loader import load_sp_corpus

    # Connection is read from the environment (NEO4J_URI / NEO4J_USER /
    # NEO4J_PASSWORD) when not passed explicitly; see .env.example.
    load_sp_corpus(ocr_dir="Construction_Documents/ocr", wipe=True)
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from datetime import date
from pathlib import Path
from typing import Optional

from neo4j import GraphDatabase, Session

from src.parser.sp_parser import (
    AmendmentOp,
    Component,
    CrossRef,
    NormMetadata,
    ParsedDocument,
    parse_sp_corpus,
)

logger = logging.getLogger(__name__)


def _norm_id(official_id: Optional[str], filename_stem: str) -> str:
    """Stable, slug-style id for a Norm.

    Falls back to filename_stem when official_id is unknown (rare).

    For Izm files we use the filename stem directly (e.g. 'izm1_k_sp_54')
    rather than the target Norm's id — otherwise all three Izm files for the
    same target collapse to one Norm.
    """
    is_izm = "izm" in filename_stem.lower()
    src = filename_stem if is_izm else (official_id or filename_stem)
    # Slugify: 'СП 54.13330.2022' → 'sp_54_13330_2022'
    s = src.lower().replace("сп", "sp").replace("снип", "snip").replace("гост", "gost")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown_norm"


def _component_id(norm_id: str, comp_local_id: str) -> str:
    """Compose a globally unique component_id within a Norm.

    'sp_54_13330_2022' + '5.4.2' → 'sp_54_13330_2022__5_4_2'
    """
    local = re.sub(r"[^A-Za-zА-Яа-я0-9]+", "_", comp_local_id).strip("_")
    return f"{norm_id}__{local}"


def _ctv_id(component_id: str, version: int = 1) -> str:
    return f"{component_id}__v{version}"


def _clv_id(ctv_id: str, lang: str = "ru") -> str:
    return f"{ctv_id}__{lang}"


def _text_id(clv_id: str, text: str) -> str:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{clv_id}__{h}"


def _action_id(source_norm_id: str, izm_n: Optional[int], op_idx: int) -> str:
    n = izm_n if izm_n is not None else 0
    return f"{source_norm_id}__izm_{n}__op_{op_idx}"


def _date_to_iso(d: Optional[date]) -> Optional[str]:
    return d.isoformat() if d else None


# ─────────────────────────────────────────────────────────────────────────────
# Per-document load
# ─────────────────────────────────────────────────────────────────────────────

def _flatten_components(tree: list[Component]) -> list[Component]:
    """Pre-order traversal of the component tree."""
    out: list[Component] = []

    def visit(c: Component) -> None:
        out.append(c)
        for ch in c.children:
            visit(ch)

    for c in tree:
        visit(c)
    return out


def _load_norm(session: Session, parsed: ParsedDocument) -> str:
    """Create the Norm node + return its norm_id.

    Izm files get a self-identifying official_id (e.g. "Изменение № 2 к
    СП 54.13330.2016") rather than the target Norm's id — so the sidebar
    can distinguish three different Izm files that all amend the same base.
    """
    nid = _norm_id(parsed.norm.official_id, parsed.file.stem)
    # Build a self-identifying official_id for Izm Norms so they don't all
    # display as their target document.
    if parsed.norm.is_izm:
        izm_n = parsed.norm.izm_number or "?"
        official_id = f"Изменение № {izm_n} к {parsed.norm.izm_targets}"
    else:
        official_id = parsed.norm.official_id or ""
    session.run(
        """
        MERGE (n:Norm {norm_id: $nid})
        SET n.official_id   = $official_id,
            n.title          = $title,
            n.approval_date  = $approval_date,
            n.supersedes_id  = $supersedes,
            n.is_izm         = $is_izm,
            n.izm_number     = $izm_number,
            n.izm_targets    = $izm_targets,
            n.source_file    = $source_file
        """,
        nid=nid,
        official_id=official_id,
        title=parsed.norm.title or "",
        approval_date=_date_to_iso(parsed.norm.approval_date),
        supersedes=parsed.norm.supersedes or "",
        is_izm=parsed.norm.is_izm,
        izm_number=parsed.norm.izm_number,
        izm_targets=parsed.norm.izm_targets or "",
        source_file=str(parsed.file.name),
    )
    return nid


def _load_components(session: Session, parsed: ParsedDocument, norm_id: str) -> int:
    """Create Component nodes, HAS_COMPONENT/HAS_CHILD edges, and CTV/CLV/TextUnit chain.

    Returns total component count.
    """
    if parsed.norm.is_izm:
        return 0  # Izm files don't contribute their own hierarchy

    all_comps = _flatten_components(parsed.tree)
    approval = _date_to_iso(parsed.norm.approval_date)

    for c in all_comps:
        cid = _component_id(norm_id, c.id)
        vid = _ctv_id(cid)
        lid = _clv_id(vid)
        # Body text. Single-line clauses (e.g. "4.13 Типологические группы …
        # даны в приложении Б.") are captured entirely as the heading `title`
        # by the parser, leaving `text` empty. In that case the title IS the
        # clause content, so fall back to it — otherwise ~half the document
        # would have empty TextUnits and be invisible to retrieval.
        body_text = c.text if (c.text or "").strip() else (c.title or "")
        tid = _text_id(lid, body_text)
        # Determine type. Simple: by level (1-2=section, 3+=clause)
        ctype = (
            "razdel" if c.level == 1
            else "podrazdel" if c.level == 2
            else "punkt" if c.level == 3
            else "podpunkt"
        )
        if c.is_appendix:
            ctype = "prilozhenie"
        session.run(
            """
            MATCH (n:Norm {norm_id: $nid})
            MERGE (c:Component {component_id: $cid})
              ON CREATE SET c.local_id     = $local_id,
                            c.title         = $title,
                            c.component_type = $ctype,
                            c.level          = $level,
                            c.page           = $page,
                            c.is_appendix    = $is_appendix
            MERGE (n)-[:HAS_COMPONENT]->(c)

            MERGE (v:CTV {ctv_id: $vid})
              ON CREATE SET v.version_number = 1,
                            v.date_start     = $approval,
                            v.date_end       = NULL,
                            v.is_active      = true,
                            v.change_type    = 'original'
            MERGE (c)-[:HAS_VERSION]->(v)

            MERGE (l:CLV {clv_id: $lid})
              ON CREATE SET l.language = 'ru'
            MERGE (v)-[:EXPRESSED_IN]->(l)

            MERGE (t:TextUnit {text_id: $tid})
              ON CREATE SET t.full_text = $text,
                            t.length     = $tlen
            MERGE (l)-[:HAS_TEXT]->(t)
            """,
            nid=norm_id, cid=cid, local_id=c.id, title=c.title, ctype=ctype,
            level=c.level, page=c.page, is_appendix=c.is_appendix,
            vid=vid, approval=approval,
            lid=lid, tid=tid, text=body_text, tlen=len(body_text),
        )
        # Parent edge
        if c.parent_id:
            parent_cid = _component_id(norm_id, c.parent_id)
            session.run(
                """
                MATCH (p:Component {component_id: $parent}),
                      (c:Component {component_id: $cid})
                MERGE (p)-[:HAS_CHILD]->(c)
                """,
                parent=parent_cid, cid=cid,
            )

    return len(all_comps)


def _resolve_cross_ref_target(
    session: Session,
    raw_id: str,
) -> Optional[str]:
    """If the cross-ref target exists as a Norm in the graph, return its norm_id.

    Match strategy: official_id starts with raw_id, OR norm_id matches the
    slugified raw_id.
    """
    if not raw_id:
        return None
    slug = _norm_id(raw_id, raw_id)
    # Exact slug match first
    res = session.run(
        "MATCH (n:Norm) WHERE n.norm_id = $slug OR n.official_id STARTS WITH $raw RETURN n.norm_id AS id LIMIT 1",
        slug=slug, raw=raw_id,
    ).single()
    return res["id"] if res else None


def _load_cross_refs(session: Session, parsed: ParsedDocument, norm_id: str) -> tuple[int, int]:
    """Create REFERENCES edges from this Norm to cross-doc citations.

    Returns (total_refs, resolved_refs). Refs targeting a Norm we don't have
    in the graph still get recorded as a REFERENCES edge to a phantom Norm
    node (label :Norm with `external=true`).
    """
    total = len(parsed.refs)
    resolved = 0
    for r in parsed.refs:
        if not r.target_id:
            continue
        resolved_id = _resolve_cross_ref_target(session, r.target_id)
        if resolved_id:
            resolved += 1
            target_id = resolved_id
        else:
            target_id = _norm_id(r.target_id, r.target_id)
            # Create a phantom Norm so the edge has somewhere to land
            session.run(
                """
                MERGE (n:Norm {norm_id: $tid})
                ON CREATE SET n.official_id = $official, n.external = true
                """,
                tid=target_id, official=r.target_id,
            )
        session.run(
            """
            MATCH (a:Norm {norm_id: $src}), (b:Norm {norm_id: $dst})
            MERGE (a)-[ref:REFERENCES]->(b)
            ON CREATE SET ref.raw = $raw,
                          ref.year = $year,
                          ref.has_amendments = $has_amend
            """,
            src=norm_id, dst=target_id, raw=r.raw,
            year=r.year, has_amend=r.has_amendments,
        )
    return total, resolved


def _load_izm_actions(session: Session, parsed: ParsedDocument, norm_id: str) -> tuple[int, int]:
    """For an Izm file, create Action nodes and try to attach RESULTED_IN.

    Returns (total_actions, resolved_actions). An action is "resolved" if its
    target Component exists in the graph; otherwise it's a known orphan.
    """
    if not parsed.norm.is_izm or not parsed.izm_ops:
        return 0, 0

    target_norm_slug = _norm_id(parsed.norm.izm_targets, parsed.norm.izm_targets or "")
    total = len(parsed.izm_ops)
    resolved = 0
    izm_date = _date_to_iso(parsed.norm.approval_date)

    # Cross-edition Izm linking is DISABLED (see ADR / data-quality note below).
    #
    # Previously we tried to link an Izm that targets СП 54.13330.2016 onto the
    # СП 54.13330.2022 re-issue, assuming "most clause ids survived renumbering".
    # They did NOT: e.g. Изм №1 amends clause 4.13 of the 2016 edition (about
    # evacuation), but clause 4.13 of the 2022 edition is about typological
    # groups — a completely different clause. Layering the 2016 amendment onto
    # the 2022 component produced active versions whose text was the raw
    # amendment directive, dated 2019 (older than the 2022 base), and blanked
    # the real 2022 text on ~half the document.
    #
    # The honest model: a re-issue (СП ...2022) already incorporates prior
    # amendments. We record the Izm as a historical Action (target_resolved =
    # false when its own edition isn't in the corpus) but NEVER layer it onto a
    # different edition's active version chain. To restore cross-edition
    # linking you must load the Izm's OWN target edition.
    successor_norm_ids: list[str] = []

    for idx, op in enumerate(parsed.izm_ops):
        aid = _action_id(norm_id, parsed.norm.izm_number, idx)
        # Build full description: target_clause + op verb + first 200 chars of new text
        desc_text = f"{op.target_clause}: {op.op}"
        if op.new_text:
            desc_text += f" — {op.new_text[:160]}"

        target_local_id = op.target_component_id or ""
        # ── Resolve target Component ─────────────────────────────────
        # 1st try: exact target Norm (e.g. СП 54.2016 — not in corpus → miss)
        # 2nd try: successor Norm (e.g. СП 54.2022 — in corpus → hit, marked
        #          as linked-via-supersedes so users know it's a best-effort
        #          link across editions)
        primary_target_cid: Optional[str] = (
            _component_id(target_norm_slug, target_local_id) if target_local_id else None
        )
        primary_found = False
        if primary_target_cid:
            res = session.run(
                "MATCH (c:Component {component_id: $cid}) RETURN c.component_id AS id LIMIT 1",
                cid=primary_target_cid,
            ).single()
            primary_found = res is not None

        successor_target_cid: Optional[str] = None
        linked_via_supersedes = False
        if not primary_found and target_local_id and successor_norm_ids:
            for succ_nid in successor_norm_ids:
                cand = _component_id(succ_nid, target_local_id)
                res = session.run(
                    "MATCH (c:Component {component_id: $cid}) RETURN c.component_id AS id LIMIT 1",
                    cid=cand,
                ).single()
                if res:
                    successor_target_cid = cand
                    linked_via_supersedes = True
                    break

        resolved_cid = primary_target_cid if primary_found else successor_target_cid
        target_found = primary_found or (successor_target_cid is not None)

        session.run(
            """
            MERGE (a:Action {action_id: $aid})
            ON CREATE SET a.amendment_number    = $izm_n,
                          a.amendment_date      = $izm_date,
                          a.op_type              = $op_type,
                          a.target_clause        = $target_clause,
                          a.target_local_id      = $target_local_id,
                          a.target_component_id  = $target_cid,
                          a.target_resolved      = $resolved,
                          a.linked_via_supersedes = $via_super,
                          a.description          = $desc,
                          a.new_text             = $new_text,
                          a.old_text             = $old_text,
                          a.source_norm_id       = $src_nid
            """,
            aid=aid, izm_n=parsed.norm.izm_number, izm_date=izm_date,
            op_type=op.op, target_clause=op.target_clause,
            target_local_id=target_local_id,
            target_cid=resolved_cid or "",
            resolved=target_found,
            via_super=linked_via_supersedes,
            desc=desc_text, new_text=op.new_text[:2000], old_text=op.old_text[:500],
            src_nid=norm_id,
        )
        # Edge: source Norm → Action (this Izm produced this Action)
        session.run(
            """
            MATCH (n:Norm {norm_id: $nid}), (a:Action {action_id: $aid})
            MERGE (n)-[:HAS_ACTION]->(a)
            """,
            nid=norm_id, aid=aid,
        )

        if target_found and resolved_cid:
            resolved += 1
            # ── Real LRMoo temporal versioning ──────────────────────────
            #
            # Before this Action: Component──HAS_VERSION──CTV(v1, active)
            # After:               Component──HAS_VERSION──CTV(v1, inactive, date_end=izm_date)
            #                                └─HAS_VERSION──CTV(v2, active, date_start=izm_date)
            #                                                ▲
            #                                  Action───RESULTED_IN──┘
            #                                  Action───TERMINATED──CTV(v1)
            #                                  CTV(v2)──SUPERSEDES──CTV(v1)
            #
            # The Action's `new_text` (if non-empty) becomes the v2 TextUnit.
            # If `new_text` is empty (e.g. delete or replace_words op without
            # a new full clause), we still chain CTVs but the v2 TextUnit
            # carries a marker indicating the op type.
            v2_text = op.new_text or f"[{op.op}: {op.target_clause}]"
            session.run(
                """
                MATCH (a:Action {action_id: $aid}),
                      (c:Component {component_id: $cid})
                            -[:HAS_VERSION]->(v1:CTV {is_active: true})
                // Determine the next version number for this Component
                WITH a, c, v1
                OPTIONAL MATCH (c)-[:HAS_VERSION]->(other:CTV)
                WITH a, c, v1, max(other.version_number) AS max_v
                WITH a, c, v1, coalesce(max_v, 1) + 1 AS new_v

                // Build the new CTV / CLV / TextUnit chain
                MERGE (v2:CTV {ctv_id: $cid + '__v' + new_v})
                  ON CREATE SET v2.version_number = new_v,
                                v2.date_start     = $izm_date,
                                v2.date_end       = NULL,
                                v2.is_active      = true,
                                v2.change_type    = $op_type
                MERGE (c)-[:HAS_VERSION]->(v2)

                MERGE (lv2:CLV {clv_id: v2.ctv_id + '__ru'})
                  ON CREATE SET lv2.language = 'ru'
                MERGE (v2)-[:EXPRESSED_IN]->(lv2)

                MERGE (tv2:TextUnit {text_id: lv2.clv_id + '__izm'})
                  ON CREATE SET tv2.full_text = $v2_text,
                                tv2.length    = size($v2_text),
                                tv2.from_amendment = true
                MERGE (lv2)-[:HAS_TEXT]->(tv2)

                // Terminate v1: flip active flag + set date_end
                SET v1.is_active = false,
                    v1.date_end  = $izm_date

                // SUPERSEDES chain + Action edges
                MERGE (v2)-[:SUPERSEDES]->(v1)
                MERGE (a)-[:RESULTED_IN]->(v2)
                MERGE (a)-[:TERMINATED]->(v1)
                """,
                aid=aid, cid=resolved_cid,
                izm_date=izm_date, op_type=op.op,
                v2_text=v2_text[:8000],
            )

    return total, resolved


def _wipe_database(session: Session) -> None:
    session.run("MATCH (n) DETACH DELETE n")
    logger.info("Wiped all nodes + edges.")


# ─────────────────────────────────────────────────────────────────────────────
# Public entry points
# ─────────────────────────────────────────────────────────────────────────────

def load_sp_corpus(
    ocr_dir: str | Path,
    bolt_uri: str | None = None,
    auth: tuple[str, str] | None = None,
    *,
    wipe: bool = True,
    detailed_logging: bool = True,
) -> dict:
    """Parse and load all .mmd files in ``ocr_dir`` into the Neo4j graph.

    Returns a stats dict:
        { 'norms': N, 'components': N, 'ctvs': N, 'refs_total': N,
          'refs_resolved': N, 'actions_total': N, 'actions_resolved': N }
    """
    if detailed_logging:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )

    # Resolve connection from the environment when not passed explicitly.
    # Fallbacks are local-dev convenience only — set NEO4J_PASSWORD in .env for
    # any shared/non-localhost deployment.
    bolt_uri = bolt_uri or os.environ.get("NEO4J_URI", "bolt://localhost:7688")
    auth = auth or (os.environ.get("NEO4J_USER", "neo4j"),
                    os.environ.get("NEO4J_PASSWORD", "construction123"))

    parsed_by_stem = parse_sp_corpus(ocr_dir)
    logger.info(f"Parsed {len(parsed_by_stem)} document(s) from {ocr_dir}")

    driver = GraphDatabase.driver(bolt_uri, auth=auth)
    try:
        with driver.session() as session:
            if wipe:
                _wipe_database(session)

            # Pass 1: load all Norm + Component + CTV + CLV + TextUnit
            # (no cross-doc refs or Izm actions yet — those need all Norms in place).
            for stem, parsed in parsed_by_stem.items():
                nid = _load_norm(session, parsed)
                n_comps = _load_components(session, parsed, nid)
                logger.info(f"[{stem}] norm={nid}  components={n_comps}")

            # Pass 2: cross-references between Norms (now that all Norms exist)
            for stem, parsed in parsed_by_stem.items():
                nid = _norm_id(parsed.norm.official_id, parsed.file.stem)
                tot, res = _load_cross_refs(session, parsed, nid)
                if tot:
                    logger.info(f"[{stem}] refs: {res}/{tot} resolved to corpus Norms")

            # Pass 3: Izm Action nodes + RESULTED_IN edges (needs Components from Pass 1)
            for stem, parsed in parsed_by_stem.items():
                if not parsed.norm.is_izm:
                    continue
                nid = _norm_id(parsed.norm.official_id, parsed.file.stem)
                tot, res = _load_izm_actions(session, parsed, nid)
                logger.info(f"[{stem}] actions: {res}/{tot} resolved targets")

            # Stats
            stats = {}
            for label in ["Norm", "Component", "CTV", "CLV", "TextUnit", "Action"]:
                r = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()
                stats[label.lower() + "s"] = r["c"]
            r = session.run("MATCH ()-[r:REFERENCES]->() RETURN count(r) AS c").single()
            stats["refs"] = r["c"]
            r = session.run("MATCH ()-[r:RESULTED_IN]->() RETURN count(r) AS c").single()
            stats["resulted_in_edges"] = r["c"]
            r = session.run("MATCH ()-[r:HAS_CHILD]->() RETURN count(r) AS c").single()
            stats["has_child_edges"] = r["c"]

            logger.info(f"=== load complete: {stats} ===")
            return stats
    finally:
        driver.close()
