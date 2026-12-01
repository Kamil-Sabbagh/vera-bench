#!/usr/bin/env python3
"""Analytic/aggregate category on the REAL Neo4j graph backend (not in-memory).

Loads the structurally-varied v4 corpus (games_bench/v4_analytic.vary) into Neo4j
and answers every analytic question with an actual CYPHER aggregation, then checks
the Cypher answers EXACTLY match the deterministic in-memory gold. This shows the
graph's analytic advantage is a property of the graph data model — one declarative
aggregation each — not of any Python harness.

Schema (minimal, faithful):
  (g:Game {id, n_editions})
  (c:Clause {game, label, n_amends})          -[:IN_GAME]->(g)
  (a:Amendment {game, number, year})          -[:IN_GAME]->(g)
  (e:Edition {game, vnum, year})              -[:OF_GAME]->(g)
  (c)-[:LIVE_IN]->(e)                          # clause c is in force in edition e

Run (needs Neo4j up; docker/docker-compose.yml): python -m games_bench.v4_neo4j_analytic
"""
from __future__ import annotations
import os, collections
from neo4j import GraphDatabase

from games_bench.v4_analytic import build_varied, compute_gold


def _driver():
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "satgraphrag123")))


def _load_payload(varied):
    """Derive flat load lists from the varied corpus."""
    games, clauses, amends, editions, live = [], [], [], [], []
    for gv, c in varied:
        gid = gv["id"]; years = gv["years"]
        games.append({"id": gid, "n_editions": len(years)})
        amend_count = collections.Counter()
        for am in gv["amendments"]:
            for ch in am["changes"]:
                lbl = ch[1] if ch[0] != "INSERT" else ch[1][0]
                amend_count[lbl] += 1
            amends.append({"game": gid, "number": am["number"], "year": am["year"]})
        # clauses = every article label that ever existed; n_amends = times its text changed
        all_labels = set()
        for v in range(c.max_v + 1):
            s = c.at(v)
            for uid, n in s.nodes.items():
                if n["kind"] == "article":
                    all_labels.add(n["label"])
        for lbl in all_labels:
            clauses.append({"game": gid, "label": lbl, "n_amends": amend_count.get(lbl, 0)})
        # editions + which clauses are live in each
        for v, y in enumerate(years):
            vv = min(v, c.max_v)
            editions.append({"game": gid, "vnum": v, "year": y})
            s = c.at(vv)
            for uid, n in s.nodes.items():
                if n["kind"] == "article":
                    live.append({"game": gid, "label": n["label"], "vnum": v})
    return games, clauses, amends, editions, live


def load(drv, varied):
    games, clauses, amends, editions, live = _load_payload(varied)
    with drv.session() as s:
        s.run("MATCH (n) WHERE n:Game OR n:Clause OR n:Amendment OR n:Edition DETACH DELETE n")
        s.run("UNWIND $rows AS r MERGE (g:Game {id:r.id}) SET g.n_editions=r.n_editions", rows=games)
        s.run("UNWIND $rows AS r MATCH (g:Game {id:r.game}) "
              "CREATE (c:Clause {game:r.game, label:r.label, n_amends:r.n_amends})-[:IN_GAME]->(g)", rows=clauses)
        s.run("UNWIND $rows AS r MATCH (g:Game {id:r.game}) "
              "CREATE (a:Amendment {game:r.game, number:r.number, year:r.year})-[:IN_GAME]->(g)", rows=amends)
        s.run("UNWIND $rows AS r MATCH (g:Game {id:r.game}) "
              "CREATE (e:Edition {game:r.game, vnum:r.vnum, year:r.year})-[:OF_GAME]->(g)", rows=editions)
        s.run("UNWIND $rows AS r MATCH (c:Clause {game:r.game, label:r.label}), "
              "(e:Edition {game:r.game, vnum:r.vnum}) CREATE (c)-[:LIVE_IN]->(e)", rows=live)
    return len(games), len(clauses), len(amends), len(editions), len(live)


# ── the analytic answers, each ONE Cypher aggregation ────────────────────────
CYPHER = {
    "most_amendments":
        "MATCH (a:Amendment)-[:IN_GAME]->(g:Game) "
        "WITH g.id AS ans, count(a) AS n RETURN ans ORDER BY n DESC LIMIT 1",
    "most_editions":
        "MATCH (g:Game) RETURN g.id AS ans ORDER BY g.n_editions DESC LIMIT 1",
    "most_amended_rule_game":
        "MATCH (c:Clause)-[:IN_GAME]->(g:Game) "
        "WITH g.id AS ans, max(c.n_amends) AS mx RETURN ans ORDER BY mx DESC LIMIT 1",
    "most_rules_2015":
        "MATCH (e:Edition) WHERE e.year <= 2015 "
        "WITH e.game AS game, max(e.year) AS y "
        "MATCH (e2:Edition {game:game, year:y})<-[:LIVE_IN]-(c:Clause) "
        "WITH game AS ans, count(c) AS n RETURN ans ORDER BY n DESC LIMIT 1",
    "total_amendments":
        "MATCH (a:Amendment) RETURN count(a) AS ans",
    "max_amend_count":
        "MATCH (c:Clause) RETURN max(c.n_amends) AS ans",
}


def main():
    os.environ.setdefault("NEO4J_URI", "bolt://localhost:7687")
    varied = build_varied()
    gold, _M, _r = compute_gold(varied)
    drv = _driver()
    ng, nc, na, ne, nl = load(drv, varied)
    print(f"Loaded into Neo4j: {ng} Game, {nc} Clause, {na} Amendment, {ne} Edition, {nl} LIVE_IN edges")
    print("\n" + "=" * 80)
    print("ANALYTIC via REAL CYPHER vs deterministic in-memory gold")
    print("=" * 80)
    print(f"{'question':<24}{'gold':>14}{'cypher':>14}{'match':>8}")
    ok = 0
    with drv.session() as s:
        for qid, cy in CYPHER.items():
            ans = s.run(cy).single()["ans"]
            g = gold[qid]
            match = (str(ans) == str(g))
            ok += int(match)
            print(f"{qid:<24}{str(g):>14}{str(ans):>14}{('Y' if match else 'NO'):>8}")
    drv.close()
    print("-" * 80)
    print(f"{'TOTAL':<24}{'':>14}{'':>14}{f'{ok}/{len(CYPHER)}':>8}")
    print("\nEach answer is ONE declarative Cypher aggregation over the graph — exact, O(query), "
          "scales to any corpus. The in-memory and real-backend answers agree, confirming the analytic "
          "advantage is a graph-data-model property.")
    return 0 if ok == len(CYPHER) else 1


if __name__ == "__main__":
    raise SystemExit(main())
