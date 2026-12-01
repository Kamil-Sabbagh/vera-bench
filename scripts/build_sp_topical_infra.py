"""Build the topical-retrieval infrastructure SATGraphRAGSystem needs for
Russian SP — analogous to the Brazilian Constitution's data/graphs/topics.json
+ cross_refs_cache.json, but built from the construction Neo4j (port 7688).

Outputs:
  data/graphs/sp_construction_topics.json
      {
        "topics":           ["пожарная безопасность", "вентиляция", ...],
        "by_article":       {"sp_54_13330_2022__5_8": ["топик1", "топик2"], ...},
        "by_topic":         {"топик1": ["sp_..._5_8", "sp_..._5_9"], ...},
        "schema_version":   "1",
        "generated_at":     "<iso ts>"
      }

  data/graphs/sp_construction_cross_refs_cache.json
      {
        "generated_at": "<iso ts>",
        "by_component": {
            "sp_54_13330_2022__5_8": {
                "semantic_neighbors": [{"target_cid": "...", "score": 0.74}, ...],
                "topics": ["...", "..."],
                "referenced_by": [],
                "explicit_refs_to": [],
                "internal_refs": []
            },
            ...
        }
      }

Pipeline:
  1. Pull every Component from Neo4j + its aggregated active TextUnit text.
  2. Embed each Component's text (paraphrase-multilingual-MiniLM-L12-v2).
  3. K-means cluster into N_TOPICS clusters.
  4. Sample representative clauses per cluster and ask qwen_instruct to
     propose 1-2 Russian construction-domain topic tags per cluster.
  5. Compute semantic_neighbors per Component (cosine top-K, threshold).
  6. Write both JSON files.

Usage:
  .venv/bin/python3 scripts/build_sp_topical_infra.py
  .venv/bin/python3 scripts/build_sp_topical_infra.py --n-topics 30
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
log = logging.getLogger("topical_infra")

OUT_TOPICS = REPO / "data" / "graphs" / "sp_construction_topics.json"
OUT_CROSS  = REPO / "data" / "graphs" / "sp_construction_cross_refs_cache.json"


def _driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")))


def fetch_components_with_text() -> list[dict]:
    """One row per active leaf Component. Aggregate over its descendants if it's an internal node."""
    drv = _driver()
    rows: list[dict] = []
    with drv.session() as s:
        # First pass: every Component + its OWN active TextUnit if present
        for r in s.run("""
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
            WHERE NOT coalesce(n.external, false)
            OPTIONAL MATCH (c)-[:HAS_VERSION]->(v:CTV {is_active: true})
                  -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            RETURN c.component_id AS cid,
                   c.local_id     AS local_id,
                   c.title        AS title,
                   n.norm_id      AS norm_id,
                   coalesce(t.full_text, '') AS text
        """):
            rows.append({
                "cid":      r["cid"],
                "local_id": r["local_id"],
                "title":    r["title"] or "",
                "norm_id":  r["norm_id"],
                "text":     r["text"] or "",
            })
    drv.close()
    return rows


def aggregate_empty_components(rows: list[dict]) -> list[dict]:
    """For Components with no direct TextUnit (internal hierarchy nodes),
    aggregate the concatenated text of all child Components that DO have text.
    Falls back to the title if nothing aggregates.
    """
    # group by norm_id
    by_norm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_norm[r["norm_id"]].append(r)

    # Sort components within each norm by local_id so prefix-match works.
    out = []
    for nid, lst in by_norm.items():
        lst.sort(key=lambda r: r["local_id"])
        for r in lst:
            if r["text"].strip():
                out.append(r)
                continue
            prefix = r["local_id"]
            kids_text = [
                x["text"] for x in lst
                if x["local_id"] != prefix
                and x["local_id"].startswith(prefix + ".")
                and x["text"].strip()
            ]
            agg = " ".join(kids_text)[:3000]
            out.append({**r, "text": (r["title"] + " " + agg).strip()})
    return out


def embed_all(rows: list[dict]):
    """Encode each row's text into a 384-dim vector."""
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    texts = [
        (r["title"] + " " + r["text"])[:1500] if r["text"] else r["title"] or r["local_id"]
        for r in rows
    ]
    embs = model.encode(texts, batch_size=64, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=True)
    return embs.astype(np.float32)


def kmeans_cluster(embs, n_clusters: int):
    """Return cluster label per row + cluster centers."""
    from sklearn.cluster import KMeans
    import numpy as np
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = km.fit_predict(embs)
    centers = km.cluster_centers_
    return labels, centers


def label_clusters(rows: list[dict], labels, n_clusters: int) -> list[str]:
    """Use qwen_instruct to propose Russian topic tags per cluster.

    For each cluster, sample 6 representative clauses (highest text length)
    and ask the LLM to propose 1-2 short Russian construction-domain topics.
    """
    from src.llm_client import call_llm
    topics: list[str] = []
    for k in range(n_clusters):
        members = [r for r, lbl in zip(rows, labels) if int(lbl) == k]
        if not members:
            topics.append(f"unlabeled_cluster_{k}")
            continue
        members.sort(key=lambda r: -len(r["text"]))
        sample = members[:6]
        block = "\n---\n".join(
            f"[{r['norm_id']} · {r['local_id']}] {r['title'][:60]}\n{r['text'][:240]}"
            for r in sample
        )
        prompt = (
            "Ниже шесть пунктов из российских строительных сводов правил, "
            "относящихся к одной тематической группе. "
            "Предложите ОДНУ короткую (1-3 слова) тематическую метку на русском "
            "языке для этой группы. Используйте характерную для строительной "
            "области терминологию: 'пожарная безопасность', 'вентиляция', "
            "'фундаменты', 'освещение', 'теплозащита', 'эвакуация', "
            "'доступность маломобильных групп', 'инженерные сети' и т.д.\n\n"
            f"{block}\n\n"
            "Верните СТРОГО JSON: {\"topic\": \"<короткая метка>\"}."
        )
        try:
            raw = call_llm(
                prompt,
                system_prompt="Вы — эксперт по российским сводам правил.",
                max_tokens=200, temperature=0.0, model_key="qwen_8b",
            )
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                obj = json.loads(m.group(0))
                t = (obj.get("topic") or "").strip().lower()
                topics.append(t or f"cluster_{k}")
            else:
                topics.append(f"cluster_{k}")
        except Exception as e:
            log.warning(f"  cluster {k}: LLM label failed ({e})")
            topics.append(f"cluster_{k}")
        log.info(f"  cluster {k:2d}  n={len(members):3d}  → {topics[-1]!r}")
    return topics


def merge_duplicate_topics(topics: list[str]) -> dict[int, int]:
    """Some clusters may produce the same Russian label. Return a map
    {original_cluster_idx: canonical_cluster_idx} so we can dedupe."""
    first_seen: dict[str, int] = {}
    remap: dict[int, int] = {}
    for i, t in enumerate(topics):
        if t in first_seen:
            remap[i] = first_seen[t]
        else:
            first_seen[t] = i
            remap[i] = i
    return remap


def build_semantic_neighbors(rows: list[dict], embs, *,
                              k: int = 10, threshold: float = 0.55):
    """For each Component, find top-k similar Components by cosine."""
    import numpy as np
    # sims = embs @ embs.T but only need top-k per row
    cids = [r["cid"] for r in rows]
    out: dict[str, list[dict]] = {}
    log.info(f"Computing semantic neighbors for {len(rows)} components (k={k}, thr={threshold})…")
    for i in range(len(rows)):
        scores = embs[i] @ embs.T
        scores[i] = -1.0  # exclude self
        order = np.argsort(-scores)[:k]
        nbrs = []
        for j in order:
            j = int(j)
            sc = float(scores[j])
            if sc < threshold:
                break
            nbrs.append({"target_cid": cids[j], "score": round(sc, 4)})
        out[cids[i]] = nbrs
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-topics", type=int, default=30,
                     help="Number of k-means clusters / topics (default 30).")
    ap.add_argument("--neighbor-k", type=int, default=10,
                     help="Max semantic neighbors per Component (default 10).")
    ap.add_argument("--neighbor-thr", type=float, default=0.55,
                     help="Min cosine threshold for a SEMANTIC_REF edge.")
    args = ap.parse_args()

    log.info("Step 1/6: fetching components from Neo4j…")
    rows = fetch_components_with_text()
    log.info(f"  pulled {len(rows)} components")

    log.info("Step 2/6: aggregating text for internal-hierarchy nodes…")
    rows = aggregate_empty_components(rows)
    rows = [r for r in rows if (r["text"] or r["title"]).strip()]
    log.info(f"  {len(rows)} components have text after aggregation")

    log.info("Step 3/6: embedding components…")
    embs = embed_all(rows)
    log.info(f"  embeddings shape: {embs.shape}")

    log.info(f"Step 4/6: clustering into {args.n_topics} topics…")
    labels, _ = kmeans_cluster(embs, n_clusters=args.n_topics)

    log.info("Step 5/6: LLM-labeling clusters with Russian topic tags…")
    topic_names = label_clusters(rows, labels, args.n_topics)
    remap = merge_duplicate_topics(topic_names)
    # Apply dedupe — collapse onto canonical clusters
    labels = [remap[int(l)] for l in labels]
    canonical_topic_names = sorted({topic_names[i] for i in set(remap.values())})

    log.info(f"  → {len(canonical_topic_names)} canonical topics after dedupe")

    log.info(f"Step 6/6: building semantic-neighbor cache (k={args.neighbor_k})…")
    neighbors = build_semantic_neighbors(
        rows, embs, k=args.neighbor_k, threshold=args.neighbor_thr)

    # ── Build topics.json ────────────────────────────────────────────────
    by_article: dict[str, list[str]] = {}
    by_topic: dict[str, list[str]] = defaultdict(list)
    for r, lbl in zip(rows, labels):
        topic = topic_names[int(lbl)]
        by_article[r["cid"]] = [topic]
        by_topic[topic].append(r["cid"])

    topics_doc = {
        "topics":         canonical_topic_names,
        "by_article":     by_article,
        "by_topic":       dict(by_topic),
        "schema_version": "1",
        "generated_at":   datetime.now(timezone.utc).isoformat(),
        "n_clusters":     args.n_topics,
    }
    OUT_TOPICS.write_text(json.dumps(topics_doc, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    log.info(f"✓ wrote {OUT_TOPICS}  ({len(canonical_topic_names)} topics, {len(by_article)} components tagged)")

    # ── Build cross_refs_cache.json ──────────────────────────────────────
    by_component: dict[str, dict] = {}
    for r in rows:
        cid = r["cid"]
        by_component[cid] = {
            "semantic_neighbors": neighbors.get(cid, []),
            "topics":             by_article.get(cid, []),
            "referenced_by":      [],
            "explicit_refs_to":   [],
            "internal_refs":      [],
        }
    cross_doc = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "by_component": by_component,
    }
    OUT_CROSS.write_text(json.dumps(cross_doc, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    log.info(f"✓ wrote {OUT_CROSS}  ({len(by_component)} entries)")

    # Stats
    n_with_nbrs = sum(1 for cid, e in by_component.items() if e["semantic_neighbors"])
    avg_nbrs = (sum(len(e["semantic_neighbors"]) for e in by_component.values())
                / max(1, len(by_component)))
    log.info(f"  {n_with_nbrs}/{len(by_component)} components have ≥1 semantic_neighbor "
              f"(avg {avg_nbrs:.1f}/component)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
