"""Inject each synthetic ChangeSpec as a v2 CTV chain in Neo4j.

Without this, TAPIR cannot retrieve the synthetic new_text and every
temporal-class benchmark row trivially scores 0. After this script,
TAPIR retrievals will surface the synthetic v2 text alongside (and as
supersession of) the real v1.

For each spec at data/benchmark_synth/change_specs/*.json:
  - Find Component by (norm_id, local_id)
  - If found:
      Create CTV {ctv_id: '<component_id>__synth_v_<change_id>'}
      Chain CTV → CLV → TextUnit (full_text = spec.new_text_snippet)
      Mark v1 as is_active=false (consistent with real Izm pipeline)
      v2 -[:SUPERSEDES]-> v1
      Create Action node, RESULTED_IN/TERMINATED edges
  - If not found, log & skip

Usage:
    .venv/bin/python3 scripts/ingest_synthetic_changes.py            # ingest
    .venv/bin/python3 scripts/ingest_synthetic_changes.py --dry-run  # plan only
    .venv/bin/python3 scripts/ingest_synthetic_changes.py --remove   # remove all synth nodes
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
log = logging.getLogger("synth_ingest")
log.setLevel(logging.INFO)

CHANGE_SPECS_DIR = REPO / "data" / "benchmark_synth" / "change_specs"


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))


def find_component(session, norm_id: str, local_id: str) -> str | None:
    """Return component_id if a matching Component exists, else None."""
    q = """
    MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
    RETURN c.component_id AS cid LIMIT 1
    """
    r = session.run(q, nid=norm_id, lid=local_id).single()
    return r["cid"] if r else None


def ingest_spec(session, spec: dict) -> tuple[bool, str]:
    """Return (ok, reason)."""
    cid = find_component(session, spec["target_norm"], spec["target_clause"])
    if not cid:
        return False, f"Component({spec['target_norm']}/{spec['target_clause']}) not found"

    # Collision guard: never stack a 2nd synthetic version on a clause that
    # already has one. Two synthetic amendments on the same clause make the
    # earlier one's gold unreachable (it gets superseded). One synth per clause.
    already = session.run(
        """
        MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v:CTV)
        WHERE coalesce(v.synthetic, false) = true
        RETURN count(v) AS n
        """,
        cid=cid,
    ).single()
    if already and already["n"] > 0:
        return False, f"clause {spec['target_clause']} already has a synthetic version — skipped (collision guard)"

    aid = f"synth__{spec['change_id']}"
    v2_text = spec.get("new_text_snippet", "") or "[synthetic empty]"

    session.run(
        """
        // Find current active v1 for this Component
        MATCH (c:Component {component_id: $cid})-[:HAS_VERSION]->(v1:CTV {is_active: true})
        WITH c, v1
        OPTIONAL MATCH (c)-[:HAS_VERSION]->(o:CTV)
        WITH c, v1, max(o.version_number) AS max_v
        WITH c, v1, coalesce(max_v, 1) + 1 AS new_v

        // Build the synthetic v2 chain
        MERGE (v2:CTV {ctv_id: $cid + '__synth__' + $change_id})
          ON CREATE SET v2.version_number = new_v,
                        v2.date_start     = date('2025-01-01'),
                        v2.date_end       = NULL,
                        v2.is_active      = true,
                        v2.change_type    = $change_type,
                        v2.synthetic      = true
        MERGE (c)-[:HAS_VERSION]->(v2)

        MERGE (lv2:CLV {clv_id: v2.ctv_id + '__ru'})
          ON CREATE SET lv2.language = 'ru', lv2.synthetic = true
        MERGE (v2)-[:EXPRESSED_IN]->(lv2)

        MERGE (tv2:TextUnit {text_id: lv2.clv_id + '__txt'})
          ON CREATE SET tv2.full_text = $v2_text,
                        tv2.length    = size($v2_text),
                        tv2.synthetic = true
        MERGE (lv2)-[:HAS_TEXT]->(tv2)

        // Terminate the original v1
        SET v1.is_active = false,
            v1.date_end  = date('2025-01-01')

        // Create the synthetic Action node + edges
        MERGE (a:Action {action_id: $aid})
          ON CREATE SET a.op_type        = $change_type,
                        a.target_clause  = $clause,
                        a.target_local_id = $clause,
                        a.target_component_id = $cid,
                        a.target_resolved = true,
                        a.description     = $rationale,
                        a.new_text        = $v2_text,
                        a.old_text        = $old_text,
                        a.source_norm_id  = $synth_src,
                        a.synthetic       = true

        MERGE (v2)-[:SUPERSEDES]->(v1)
        MERGE (a)-[:RESULTED_IN]->(v2)
        MERGE (a)-[:TERMINATED]->(v1)
        """,
        cid=cid, change_id=spec["change_id"], v2_text=v2_text[:8000],
        change_type=spec["change_type"], aid=aid,
        clause=spec["target_clause"],
        rationale=spec.get("rationale", "")[:1000],
        old_text=spec.get("old_text_snippet", "")[:1000],
        synth_src=f"synth__{spec['change_id']}",
    )
    return True, cid


def remove_all_synth(session) -> dict:
    """Delete all synthetic nodes/edges. Returns counts."""
    counts = {}
    q1 = """
    MATCH (n) WHERE n.synthetic = true
    DETACH DELETE n
    RETURN count(n) AS deleted
    """
    counts["nodes_deleted"] = session.run(q1).single()["deleted"]
    # Restore is_active=true on all CTVs that had a synthetic supersessor
    # (we can't easily reverse this without tracking; for now we restore
    # any CTV that has no remaining active sibling)
    q2 = """
    MATCH (c:Component)-[:HAS_VERSION]->(v:CTV)
    WHERE v.is_active = false AND v.date_end = date('2025-01-01')
    SET v.is_active = true, v.date_end = NULL
    RETURN count(v) AS restored
    """
    counts["v1_restored"] = session.run(q2).single()["restored"]
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--remove", action="store_true",
                     help="Delete all previously-ingested synthetic nodes.")
    args = ap.parse_args()

    drv = _driver()

    if args.remove:
        with drv.session() as s:
            counts = remove_all_synth(s)
        log.info("removed: %s", counts)
        drv.close()
        return 0

    spec_files = sorted(CHANGE_SPECS_DIR.glob("*.json"))
    log.info(f"Found {len(spec_files)} change_specs to ingest")
    ok_n = skip_n = 0
    with drv.session() as s:
        for sf in spec_files:
            spec = json.loads(sf.read_text(encoding="utf-8"))
            if args.dry_run:
                cid = find_component(s, spec["target_norm"], spec["target_clause"])
                msg = f"would_ingest cid={cid}" if cid else f"SKIP no Component"
                log.info(f"{spec['change_id']:14s} → {msg}")
                if cid:
                    ok_n += 1
                else:
                    skip_n += 1
                continue
            ok, reason = ingest_spec(s, spec)
            status = "✓" if ok else "✗"
            log.info(f"  {status} {spec['change_id']:14s} {reason}")
            if ok:
                ok_n += 1
            else:
                skip_n += 1

    drv.close()
    print(f"\nDone: {ok_n} ingested, {skip_n} skipped (no matching Component)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
