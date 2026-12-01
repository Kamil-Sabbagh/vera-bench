"""Build a NetworkX graph cache for the Russian SP corpus, suitable for
PPRMDLSystem and the baselines that share its graph format.

Reads from Neo4j (port 7688, db: construction). Writes:
    data/graphs/sp_construction_graph.pkl
    data/graphs/sp_construction_embeddings.npz

Schema mapping (Neo4j → networkx for PPRMDLSystem):
    Norm                  → Document   doc:<norm_id>
    Norm (one synthetic)  → Version    version:<norm_id>:1
    Component             → Entity     entity:<norm_id>:<local_id>
    CTV                   → EntityVersion ev:<norm_id>:<local_id>:v<version_number>
    Action                → Change     change:<norm_id>:<target_local_id>:<action_id>

Edges:
    Document → Version          : HAS_VERSION
    Document → Entity           : HAS_CHILD
    Entity   → EntityVersion    : HAS_VERSION
    Version  → EntityVersion    : AGGREGATES
    EVnew    → EVold            : SUPERSEDES   (from CTV-SUPERSEDES-CTV)
    Change   → EntityVersion v2 : RESULTED_IN

The EntityVersion node carries .text (full clause text) — what TAPIR's
SeedSelector embeds and what PPR walks.

Usage:
    .venv/bin/python3 scripts/build_sp_networkx_cache.py
"""
from __future__ import annotations
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
log = logging.getLogger("build_cache")

DATASET = "sp_construction"


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))


def build_graph():
    import networkx as nx
    g = nx.DiGraph()
    drv = _driver()
    with drv.session() as s:
        # 1. Norms (Documents + their single Version)
        norms = list(s.run("""
            MATCH (n:Norm)
            WHERE NOT coalesce(n.external, false)
            RETURN n.norm_id AS nid, n.official_id AS oid, n.is_izm AS izm
        """))
        for r in norms:
            nid = r["nid"]; oid = r["oid"] or nid
            doc_node = f"doc:{nid}"
            ver_node = f"version:{nid}:1"
            g.add_node(doc_node, node_type="Document", doc_id=nid, label=oid)
            g.add_node(ver_node, node_type="Version", doc_id=nid,
                       version="1", label=f"{oid} v1")
            g.add_edge(doc_node, ver_node, edge_type="HAS_VERSION")

        # 2. Components → Entities
        comps = list(s.run("""
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
            WHERE NOT coalesce(n.external, false)
            RETURN n.norm_id AS nid, c.component_id AS cid,
                   c.local_id AS lid, c.title AS title, c.level AS lvl
        """))
        for r in comps:
            nid = r["nid"]
            entity_node = f"entity:{nid}:{r['lid']}"
            g.add_node(entity_node, node_type="Entity", doc_id=nid,
                       entity_id=r["lid"], name=r["title"] or r["lid"],
                       entity_type="clause", label=r["title"] or r["lid"])
            g.add_edge(f"doc:{nid}", entity_node, edge_type="HAS_CHILD")

        # 3. CTVs → EntityVersions (incl. synthetic v2)
        ctvs = list(s.run("""
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)-[:HAS_VERSION]->(v:CTV)
                  -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            WHERE NOT coalesce(n.external, false)
            RETURN n.norm_id AS nid, c.local_id AS lid,
                   v.ctv_id AS vid, v.version_number AS vnum,
                   v.is_active AS active, coalesce(v.synthetic,false) AS synth,
                   v.change_type AS chg, t.full_text AS text
        """))
        for r in ctvs:
            nid = r["nid"]
            entity_node = f"entity:{nid}:{r['lid']}"
            ev_node = f"ev:{nid}:{r['lid']}:v{r['vnum']}"
            g.add_node(ev_node, node_type="EntityVersion", doc_id=nid,
                       entity_id=r["lid"], version=str(r["vnum"]),
                       entity_type="clause", text=r["text"] or "",
                       is_active=bool(r["active"]),
                       is_synthetic=bool(r["synth"]),
                       change_type=r["chg"] or "",
                       label=f"{r['lid']}@v{r['vnum']}")
            g.add_edge(entity_node, ev_node, edge_type="HAS_VERSION")
            g.add_edge(f"version:{nid}:1", ev_node, edge_type="AGGREGATES")

        # 4. SUPERSEDES chain
        sup = list(s.run("""
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)-[:HAS_VERSION]->(vnew:CTV)
                  -[:SUPERSEDES]->(vold:CTV)
            WHERE NOT coalesce(n.external, false)
            RETURN n.norm_id AS nid, c.local_id AS lid,
                   vnew.version_number AS new_vnum,
                   vold.version_number AS old_vnum
        """))
        for r in sup:
            nid = r["nid"]
            new_ev = f"ev:{nid}:{r['lid']}:v{r['new_vnum']}"
            old_ev = f"ev:{nid}:{r['lid']}:v{r['old_vnum']}"
            if g.has_node(new_ev) and g.has_node(old_ev):
                g.add_edge(new_ev, old_ev, edge_type="SUPERSEDES")

        # 5. Actions → Change nodes + RESULTED_IN
        acts = list(s.run("""
            MATCH (a:Action)-[:RESULTED_IN]->(v2:CTV)<-[:HAS_VERSION]-(c:Component)<-[:HAS_COMPONENT]-(n:Norm)
            WHERE NOT coalesce(n.external, false)
            RETURN a.action_id AS aid, a.op_type AS op,
                   a.description AS desc,
                   coalesce(a.synthetic, false) AS synth,
                   n.norm_id AS nid, c.local_id AS lid,
                   v2.version_number AS vnum
        """))
        for r in acts:
            nid = r["nid"]
            ev_node = f"ev:{nid}:{r['lid']}:v{r['vnum']}"
            chg_node = f"change:{nid}:{r['lid']}:{r['aid']}"
            g.add_node(chg_node, node_type="Change", doc_id=nid,
                       entity_id=r["lid"], version=str(r["vnum"]),
                       change_type=r["op"] or "",
                       description=(r["desc"] or "")[:500],
                       is_synthetic=bool(r["synth"]),
                       label=f"{r['op']}@{r['lid']}")
            if g.has_node(ev_node):
                g.add_edge(chg_node, ev_node, edge_type="RESULTED_IN")

    drv.close()
    return g


def main() -> int:
    log.info("Building NetworkX graph from Neo4j (port 7688)…")
    g = build_graph()
    log.info(f"  Nodes: {g.number_of_nodes()}  Edges: {g.number_of_edges()}")
    from collections import Counter
    types = Counter(g.nodes[n].get("node_type") for n in g.nodes)
    log.info(f"  Node types: {dict(types)}")
    n_synth_ev = sum(1 for n in g.nodes
                     if g.nodes[n].get("node_type") == "EntityVersion"
                     and g.nodes[n].get("is_synthetic"))
    log.info(f"  Synthetic EntityVersions: {n_synth_ev}")

    # Build embeddings
    log.info("Encoding EntityVersion texts with paraphrase-multilingual-MiniLM-L12-v2…")
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    ev_nodes = [n for n in g.nodes
                if g.nodes[n].get("node_type") == "EntityVersion"]
    texts = []
    for n in ev_nodes:
        nd = g.nodes[n]
        label = nd.get("label", n)
        text = nd.get("text", "")
        texts.append(f"{label}: {text[:1500]}")
    log.info(f"  Encoding {len(texts)} EntityVersions…")
    embs = model.encode(texts, show_progress_bar=True, batch_size=32,
                        convert_to_numpy=True, normalize_embeddings=True)

    # Save
    from src.ingestion.graph_cache import GraphCache
    cache = GraphCache()
    cache.save(DATASET, g, ev_nodes, embs.astype(np.float32))
    log.info(f"✓ Cache saved as '{DATASET}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
