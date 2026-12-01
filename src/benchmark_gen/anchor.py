"""Real-data anchor.

Pulls questions from the existing real СП Изм pairs in the Neo4j
construction graph. These rows are *not* synthetic and serve as a
calibration set: if TAPIR aces synthetics but fails real anchor
questions, the synthetics are too easy.
"""
from __future__ import annotations
import os
from src.benchmark_gen.schemas import BenchmarkRow, WrongAnswer


def _pretty_norm(norm_id: str) -> str:
    """sp_54_13330_2022 → 'СП 54.13330.2022'.  izm1_k_sp_54 → 'Изм. № 1 к СП 54'."""
    s = norm_id.lower()
    if s.startswith("sp_"):
        return "СП " + ".".join(s.split("_")[1:])
    if s.startswith("izm"):
        # e.g. izm1_k_sp_54 → "Изм. № 1 к СП 54"
        m = s.split("_")
        if len(m) >= 4 and m[1] == "k" and m[2] == "sp":
            izm_num = m[0][3:] or "?"
            return f"Изм. № {izm_num} к СП " + ".".join(m[3:])
    return norm_id


def _query_real_amendments() -> list[dict]:
    """Query Neo4j for (v1, v2) pairs across all Izm Actions in the corpus.

    Returns: list of dicts with norm_id, izm_norm_id, clause, v1_text,
             v2_text, verb.
    """
    from neo4j import GraphDatabase
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7688")
    user = os.environ.get("NEO4J_USER", "neo4j")
    pwd = os.environ.get("NEO4J_PASSWORD", "construction123")
    drv = GraphDatabase.driver(uri, auth=(user, pwd))
    out: list[dict] = []
    with drv.session() as s:
        # Schema (from sp_graph_loader.py):
        #   Norm-[:HAS_COMPONENT]->Component-[:HAS_VERSION]->CTV-[:EXPRESSED_IN]->CLV-[:HAS_TEXT]->TextUnit
        #   Izm-Norm-[:HAS_ACTION]->Action
        #   Action-[:RESULTED_IN]->v2:CTV ; Action-[:TERMINATED]->v1:CTV ; v2-[:SUPERSEDES]->v1
        #   CTV.is_active (bool), TextUnit.full_text, Action.op_type
        q = """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
        MATCH (c)-[:HAS_VERSION]->(v1:CTV) WHERE v1.is_active = false
        MATCH (c)-[:HAS_VERSION]->(v2:CTV) WHERE v2.is_active = true
        MATCH (v1)<-[:TERMINATED]-(a:Action)-[:RESULTED_IN]->(v2)
        MATCH (izm:Norm)-[:HAS_ACTION]->(a)
        MATCH (v1)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t1:TextUnit)
        MATCH (v2)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t2:TextUnit)
        RETURN n.norm_id     AS norm_id,
               izm.norm_id   AS izm_norm_id,
               c.local_id    AS clause,
               t1.full_text  AS v1_text,
               t2.full_text  AS v2_text,
               a.op_type     AS verb
        LIMIT 50
        """
        for r in s.run(q):
            out.append(dict(r))
    drv.close()
    return out


def build_anchor_rows() -> list[BenchmarkRow]:
    pairs = _query_real_amendments()
    rows: list[BenchmarkRow] = []
    for i, p in enumerate(pairs):
        # Render norm_id as Russian-style display: "sp_54_13330_2022" → "СП 54.13330.2022"
        pretty = _pretty_norm(p["norm_id"])
        q = (f"Какова действующая редакция пункта {p['clause']} в {pretty}?")
        gold_id = f"{p['norm_id']}#{p['clause']}_v2"
        row = BenchmarkRow(
            row_id=f"anchor_{i:03d}",
            change_id=f"real_{p['izm_norm_id']}_{p['clause']}",
            question=q,
            question_type="temporal",
            gold_clause_id=gold_id,
            gold_answer=p["v2_text"][:500],
            wrong_answers=[
                WrongAnswer(text=p["v1_text"][:500],
                            reason="superseded by " + p["izm_norm_id"],
                            label="wrong:outdated"),
            ],
            source_norm=p["norm_id"],
            generator_chain_version="anchor_v1",
            notes=f"verb={p['verb']}",
        )
        rows.append(row)
    return rows
