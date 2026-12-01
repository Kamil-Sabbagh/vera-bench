#!/usr/bin/env python3
"""Load the Games v3 benchmark corpus into Neo4j using the REAL SAT-Graph
LRMoo schema (the one src/benchmark/sp_retriever.py queries).

This is an ADDITIVE file. It does NOT modify core.py / freeze.py / src/*.
It reuses games_bench/core.py to replay the event-sourced corpus and derive,
for each leaf article, the temporal chain of distinct texts it held across the
five editions. Each distinct text becomes one CTV (Component Temporal Version),
exactly as the Russian-SP loader does, so the same Cypher in sp_retriever works
unchanged on Games data.

Schema produced (mirrors src/ingestion/sp_graph_loader.py):

    (Norm {norm_id, official_id, title})
      -[:HAS_COMPONENT]-> (Component {component_id, local_id, title, ctype,
                                      level})
    (Component)-[:HAS_CHILD]->(Component)              # parent -> child
    (Component)-[:HAS_VERSION]->(CTV {ctv_id, version_number, date_start,
                                      date_end, is_active, change_type})
    (CTV)-[:EXPRESSED_IN]->(CLV {clv_id, language})
    (CLV)-[:HAS_TEXT]->(TextUnit {text_id, full_text, length})
    # amendments:
    (Izm:Norm {norm_id, izm_number, year, is_izm:true})
      -[:HAS_ACTION]->(Action {action_id, amendment_number, amendment_date, ...})
      -[:RESULTED_IN]->(CTV)            # the version this amendment produced
    (CTV)-[:SUPERSEDES]->(CTV)          # v_n -> v_{n-1}

Date convention (matches sp_retriever._cypher_exact_lookup, which compares with
Cypher `date()`): all CTV date_start / date_end are stored as Neo4j `date`
values built from 'YYYY-01-01' strings. The YEAR is the EDITION year (from
v3_dates.json) at which the leaf took that text — which is also the year the
benchmark's "as of YEAR" questions ask about.

Usage:
    NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=satgraphrag123 \
        .venv/bin/python3 games_bench/v3_neo4j_loader.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

# games_bench/ on path so we can import core.py
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from core import load_corpus, Corpus  # noqa: E402

from neo4j import GraphDatabase  # noqa: E402

DATA = _HERE / "data"
CORPUS_PATH = DATA / "v3_corpus.json"
DATES_PATH = DATA / "v3_dates.json"
AMENDMENTS_PATH = DATA / "v3_amendments.json"


# ── id helpers (same slug style as sp_graph_loader) ──────────────────────────

def _component_id(norm_id: str, local_id: str) -> str:
    """'tessellan' + '3.2.1' -> 'tessellan__3_2_1' (mirrors SP loader)."""
    local = re.sub(r"[^A-Za-z0-9]+", "_", local_id).strip("_")
    return f"{norm_id}__{local}"


def _ctv_id(component_id: str, version: int) -> str:
    return f"{component_id}__v{version}"


def _clv_id(ctv_id: str) -> str:
    return f"{ctv_id}__en"


def _text_id(clv_id: str, text: str) -> str:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{clv_id}__{h}"


def _year_iso(year) -> str:
    """Edition year -> 'YYYY-01-01' so Cypher date() parses it."""
    return f"{int(year):04d}-01-01"


def _ctype_for_kind(kind: str) -> str:
    return {"chapter": "razdel", "section": "podrazdel",
            "article": "punkt"}.get(kind, "punkt")


def _level_for_label(label: str) -> int:
    """'3' -> 1, '3.2' -> 2, '3.2.1' -> 3 (mirrors level semantics)."""
    return label.count(".") + 1


# ── temporal-chain derivation from the event-sourced log ─────────────────────

def _leaf_text_chain(corpus: Corpus, uid: str, years: list[str]) -> list[dict]:
    """For a LEAF article uid, return the chain of DISTINCT texts it held,
    one entry per distinct text, with edition-year start/end dates.

    Returns a list of dicts ordered oldest->newest:
        {version_number, date_start, date_end (or None), is_active,
         text, start_v, change_type}
    `start_v` is the corpus version index where the text first appeared
    (used to wire amendments to the right CTV).
    """
    chain: list[dict] = []
    prev_text: Optional[str] = None
    max_v = corpus.max_v
    last_live_v: Optional[int] = None
    for v in range(0, max_v + 1):
        snap = corpus.at(v)
        if uid not in snap.nodes:
            continue
        last_live_v = v
        text = snap.render(uid)
        if text != prev_text:
            # New distinct text -> open a new CTV. Close the previous one at
            # the year BEFORE this edition (date_end = year-1-01-01).
            if chain:
                chain[-1]["date_end"] = _year_iso(int(years[v]))
                chain[-1]["is_active"] = False
            chain.append({
                "version_number": len(chain) + 1,
                "date_start": _year_iso(int(years[v])),
                "date_end": None,
                "is_active": True,
                "text": text,
                "start_v": v,
                "change_type": "original" if v == corpus.node_first_appearance(uid)
                               else "amendment",
            })
            prev_text = text
    # REPEAL handling: if the leaf is NOT live at the last edition (max_v) but
    # WAS live earlier, it was repealed. Close its final CTV at the repeal
    # edition (the first edition AFTER it was last live) and mark it INACTIVE,
    # so a repealed leaf has NO active CTV and no validity past the repeal date.
    # This makes the gold log-derived: a repealed uid is absent from later
    # snapshots, and its CTV interval ends at exactly the repeal edition's year.
    if chain and last_live_v is not None and last_live_v < max_v:
        repeal_v = last_live_v + 1            # first edition where the leaf is gone
        chain[-1]["date_end"] = _year_iso(int(years[repeal_v]))
        chain[-1]["is_active"] = False
        chain[-1]["change_type"] = "repealed"
    return chain


def _is_leaf(corpus: Corpus, uid: str) -> bool:
    """A leaf = no other node names it as parent across the whole log."""
    return uid not in _PARENTS_WITH_CHILDREN.get(id(corpus), set())


_PARENTS_WITH_CHILDREN: dict = {}


def _index_parents(corpus: Corpus) -> set:
    parents = set()
    for o in corpus.log:
        if o.op == "INSERT" and o.parent:
            parents.add(o.parent)
    _PARENTS_WITH_CHILDREN[id(corpus)] = parents
    return parents


# ── main load ────────────────────────────────────────────────────────────────

def load(driver) -> dict:
    corpus = load_corpus(str(CORPUS_PATH))
    dates = json.loads(DATES_PATH.read_text())
    amendments = json.loads(AMENDMENTS_PATH.read_text())
    _index_parents(corpus)

    # Final snapshot tells us every node + its label/kind/parent (labels are
    # stable in v3 — only INSERT/REPLACE_TEXT, no RENUMBER/SPLIT/MERGE).
    final = corpus.at(corpus.max_v)

    with driver.session() as s:
        # --- clear our DB ---
        s.run("MATCH (n) DETACH DELETE n")

        # --- one Norm per game ---
        for game in corpus.games:
            s.run(
                """
                MERGE (n:Norm {norm_id: $nid})
                SET n.official_id = $oid, n.title = $title, n.is_izm = false
                """,
                nid=game, oid=game.capitalize(),
                title=f"Official Rules of {game.capitalize()}",
            )

        # --- components (every live node at any version) + HAS_COMPONENT/HAS_CHILD ---
        # Collect the union of all nodes that ever existed (INSERT targets) with
        # their stable label/kind/parent. v3 never renumbers, so the label is
        # the uid suffix and is constant.
        node_meta: dict[str, dict] = {}
        for o in corpus.log:
            if o.op == "INSERT":
                node_meta[o.uid] = {
                    "game": o.game, "label": o.label, "kind": o.kind,
                    "parent": o.parent, "topic": o.topic,
                }

        comp_count = 0
        for uid, m in node_meta.items():
            game = m["game"]
            cid = _component_id(game, m["label"])
            s.run(
                """
                MATCH (n:Norm {norm_id: $nid})
                MERGE (c:Component {component_id: $cid})
                  ON CREATE SET c.local_id = $local_id,
                                c.title = $title,
                                c.component_type = $ctype,
                                c.ctype = $ctype,
                                c.level = $level,
                                c.uid = $uid
                MERGE (n)-[:HAS_COMPONENT]->(c)
                """,
                nid=game, cid=cid, local_id=m["label"],
                title=m["topic"] or m["label"],
                ctype=_ctype_for_kind(m["kind"]),
                level=_level_for_label(m["label"]), uid=uid,
            )
            comp_count += 1
            if m["parent"] and m["parent"] in node_meta:
                pcid = _component_id(game, node_meta[m["parent"]]["label"])
                s.run(
                    """
                    MATCH (p:Component {component_id: $p}),
                          (c:Component {component_id: $c})
                    MERGE (p)-[:HAS_CHILD]->(c)
                    """,
                    p=pcid, c=cid,
                )

        # --- CTV chains for LEAF articles ---
        # A leaf = an INSERTed node that is never a parent. (Chapters/sections
        # are containers; only articles carry text the questions ask about.
        # We build CTVs for any leaf, regardless of kind, to be safe.)
        leaves = [uid for uid in node_meta if _is_leaf(corpus, uid)]
        ctv_by_uid_startv: dict[tuple[str, int], str] = {}  # (uid, start_v) -> ctv_id
        ctv_count = 0
        for uid in leaves:
            game = node_meta[uid]["label"]  # placeholder; recompute below
            game = node_meta[uid]["game"]
            label = node_meta[uid]["label"]
            cid = _component_id(game, label)
            chain = _leaf_text_chain(corpus, uid, dates[game])
            prev_ctv_id: Optional[str] = None
            for entry in chain:
                vid = _ctv_id(cid, entry["version_number"])
                lid = _clv_id(vid)
                tid = _text_id(lid, entry["text"])
                s.run(
                    """
                    MATCH (c:Component {component_id: $cid})
                    MERGE (v:CTV {ctv_id: $vid})
                      ON CREATE SET v.version_number = $vn,
                                    v.date_start = date($ds),
                                    v.date_end   = CASE WHEN $de IS NULL THEN NULL ELSE date($de) END,
                                    v.is_active  = $active,
                                    v.change_type = $ct
                    MERGE (c)-[:HAS_VERSION]->(v)
                    MERGE (l:CLV {clv_id: $lid}) ON CREATE SET l.language = 'en'
                    MERGE (v)-[:EXPRESSED_IN]->(l)
                    MERGE (t:TextUnit {text_id: $tid})
                      ON CREATE SET t.full_text = $text, t.length = $len
                    MERGE (l)-[:HAS_TEXT]->(t)
                    """,
                    cid=cid, vid=vid, vn=entry["version_number"],
                    ds=entry["date_start"], de=entry["date_end"],
                    active=entry["is_active"], ct=entry["change_type"],
                    lid=lid, tid=tid, text=entry["text"], len=len(entry["text"]),
                )
                # SUPERSEDES chain
                if prev_ctv_id is not None:
                    s.run(
                        """
                        MATCH (v2:CTV {ctv_id: $v2}), (v1:CTV {ctv_id: $v1})
                        MERGE (v2)-[:SUPERSEDES]->(v1)
                        """,
                        v2=vid, v1=prev_ctv_id,
                    )
                ctv_by_uid_startv[(uid, entry["start_v"])] = vid
                prev_ctv_id = vid
                ctv_count += 1

        # --- amendments: Izm Norm -> Action -> RESULTED_IN CTV ---
        action_count = 0
        resulted_in_count = 0
        for game, amds in amendments.items():
            for a in amds:
                izm_nid = f"{game}_izm_{a['number']}"
                izm_year = a["year"]
                s.run(
                    """
                    MERGE (izm:Norm {norm_id: $nid})
                    SET izm.izm_number = $num, izm.year = $year,
                        izm.is_izm = true,
                        izm.official_id = $oid,
                        izm.izm_targets = $tgt
                    """,
                    nid=izm_nid, num=a["number"], year=izm_year,
                    oid=f"Amendment No. {a['number']} ({izm_year}) to {game.capitalize()}",
                    tgt=game,
                )
                ver = a["version"]  # corpus version at which the change took effect
                for li, label in enumerate(a["changed_labels"]):
                    # Find the leaf uid for this label in this game.
                    uid = next((u for u, m in node_meta.items()
                                if m["game"] == game and m["label"] == label), None)
                    if uid is None:
                        continue
                    aid = f"{izm_nid}__op_{li}"
                    op_type = a["ops"][li] if li < len(a.get("ops", [])) else "REPLACE_TEXT"
                    s.run(
                        """
                        MERGE (a:Action {action_id: $aid})
                        ON CREATE SET a.amendment_number = $num,
                                      a.amendment_date = date($adate),
                                      a.op_type = $op,
                                      a.target_local_id = $lid,
                                      a.target_resolved = true,
                                      a.source_norm_id = $src
                        WITH a
                        MATCH (izm:Norm {norm_id: $izm})
                        MERGE (izm)-[:HAS_ACTION]->(a)
                        """,
                        aid=aid, num=a["number"], adate=_year_iso(izm_year),
                        op=op_type, lid=label, src=izm_nid, izm=izm_nid,
                    )
                    action_count += 1
                    # Link Action -> the CTV created at this corpus version.
                    ctv_id = ctv_by_uid_startv.get((uid, ver))
                    if ctv_id is not None:
                        s.run(
                            """
                            MATCH (a:Action {action_id: $aid}), (v:CTV {ctv_id: $vid})
                            MERGE (a)-[:RESULTED_IN]->(v)
                            """,
                            aid=aid, vid=ctv_id,
                        )
                        resulted_in_count += 1

        # --- counts ---
        stats: dict = {}
        for label in ["Norm", "Component", "CTV", "CLV", "TextUnit", "Action"]:
            stats[label] = s.run(
                f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
        for rel in ["HAS_COMPONENT", "HAS_CHILD", "HAS_VERSION", "EXPRESSED_IN",
                    "HAS_TEXT", "HAS_ACTION", "RESULTED_IN", "SUPERSEDES"]:
            stats[rel] = s.run(
                f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c").single()["c"]
        stats["_leaves"] = len(leaves)
        stats["_actions_linked"] = resulted_in_count
        return stats


def _driver():
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "satgraphrag123")))


def main() -> int:
    # Force OUR db if not already set.
    os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
    os.environ.setdefault("NEO4J_USER", "neo4j")
    os.environ.setdefault("NEO4J_PASSWORD", "satgraphrag123")
    drv = _driver()
    try:
        stats = load(drv)
    finally:
        drv.close()
    print("=== Games v3 -> Neo4j load complete ===")
    print("Nodes:")
    for k in ["Norm", "Component", "CTV", "CLV", "TextUnit", "Action"]:
        print(f"  {k:10s} {stats[k]}")
    print("Edges:")
    for k in ["HAS_COMPONENT", "HAS_CHILD", "HAS_VERSION", "EXPRESSED_IN",
              "HAS_TEXT", "HAS_ACTION", "RESULTED_IN", "SUPERSEDES"]:
        print(f"  {k:14s} {stats[k]}")
    print(f"Leaves with CTV chains: {stats['_leaves']}")
    print(f"Amendment actions linked to a CTV (RESULTED_IN): {stats['_actions_linked']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
