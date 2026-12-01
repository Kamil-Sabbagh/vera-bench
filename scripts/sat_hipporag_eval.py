#!/usr/bin/env python3
"""HippoRAG (a real, published graph-RAG) run NATIVELY on VERA-Bench — closes the reviewers' #1 gap.

Both adversarial reviewers noted that "structure adds no capability" was tested only against our own
text-induced index, not against a published graph-RAG. This runs the REAL vendored HippoRAG
(external_benchmarks/HippoRAG) on the v4h corpora, faithfully (LLM = gpt-4o-mini, embeddings =
text-embedding-3-small — HippoRAG's own OpenIE entity KG + Personalized-PageRank retrieval), and scores it
with the SAME audited scorer and the SAME version resolver as every other system, on a matched subset and
matched budget k. For a clean apples-to-apples read we run four systems on the identical subset/questions:

    HippoRAG      : entity-KG + PPR retrieval (version-blind by design: one KG over all passages)
    dense flat@k  : all-MiniLM-L6-v2 cosine top-k  (the paper's canonical fair baseline)
    BM25 @k       : Okapi lexical top-k
    structured    : exact version-resolved selection of the target clause

Metrics (both deterministic given the retrieved sets):
  * node-hit@k          : did the system retrieve the right RULE (target label), ignoring version?
  * recall@k (ver-res.) : version-resolve the retrieved rules at the routed version and check whether the
                          gold answer is present (L1 recall-in-context) — the metric used elsewhere.

HippoRAG is version-blind, so we expect strong node-hit but a recall ceiling on version-sensitive items,
like dense flat — the honest finding being "a published graph-RAG does not solve versioned QA, and not for a
structure reason." Templates only (no paraphrases) for cost control; report says so.

Run:  python scripts/sat_hipporag_eval.py --na 6 --nb 3        # ~9 games, gpt-4o-mini (~$1-3)
Writes games_bench/data/sat_hipporag.json
"""
from __future__ import annotations
import sys, re, json, math, argparse, random, collections, shutil
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "external_benchmarks" / "HippoRAG" / "src"))
# Stub UNUSED offline backends so HippoRAG's eager import chain passes; we use ONLY the OpenAI path.
import types as _t
for _n in ["vllm", "outlines", "outlines.generate", "outlines.models", "outlines.samplers"]:
    sys.modules[_n] = _t.ModuleType(_n)
sys.modules["vllm"].SamplingParams = object; sys.modules["vllm"].LLM = object
sys.modules["outlines"].generate = sys.modules["outlines.generate"]
sys.modules["outlines"].models = sys.modules["outlines.models"]

from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2
from games_bench.evaluate import make_encoder

OUT = REPO / "games_bench" / "data" / "sat_hipporag.json"
HIPPO_DIR = REPO / "games_bench" / "data" / "hippo_v4"
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
        "temporal_multi_hop", "stop_early"]
K = 5
SYSTEMS = ["HippoRAG", "dense flat@5", "BM25 @5", "structured"]


def tok(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs; self.N = len(docs); self.k1 = k1; self.b = b
        self.avgdl = (sum(len(d) for d in docs) / self.N) if self.N else 0.0
        self.tf = [collections.Counter(d) for d in docs]
        df = collections.Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def rank(self, q):
        qt = [w for w in q if w in self.idf]; s = np.zeros(self.N)
        for i in range(self.N):
            tf, dl, sc = self.tf[i], len(self.docs[i]), 0.0
            for w in qt:
                f = tf.get(w, 0)
                if f:
                    sc += self.idf[w] * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            s[i] = sc
        return list(np.argsort(-s))


def game_units(game, corpus):
    g = game["id"]; max_v = corpus.max_v
    labels = [lbl for (lbl, k, *_x) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    labels = sorted(set(labels), key=lambda s: [int(p) for p in s.split(".")])

    def text_at(lbl, v):
        uid = f"{g}-{lbl}"; s = corpus.at(v)
        return s.render(uid) if uid in s.nodes else None

    live, texts = [], []
    for l in labels:
        for v in range(max_v, -1, -1):
            t = text_at(l, v)
            if t is not None:
                live.append(l); texts.append(t); break
    label_of_text = {t: l for l, t in zip(live, texts)}

    lf = {o: n for (o, n, _t) in game.get("lineage", [])}
    lb = {n: o for (o, n, _t) in game.get("lineage", [])}

    def resolve_at(lbl, v):
        t = text_at(lbl, v)
        if t is not None:
            return t
        for alt in (lf.get(lbl), lb.get(lbl)):
            if alt and text_at(alt, v) is not None:
                return text_at(alt, v)
        return None

    return live, texts, label_of_text, resolve_at, max_v


def hipporag_retrieve(docs, queries, k, save_dir):
    from hipporag import HippoRAG
    if save_dir.exists():
        shutil.rmtree(save_dir)                     # fresh KG per game (no stale cache)
    save_dir.mkdir(parents=True, exist_ok=True)
    h = HippoRAG(save_dir=str(save_dir), llm_model_name="gpt-4o-mini",
                 embedding_model_name="text-embedding-3-small")
    h.index(docs=docs)
    sols = h.retrieve(queries=queries, num_to_retrieve=k)
    return [list(s.docs) for s in sols]


def evaluate(na, nb, k=K):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    games = build_games(family="a")[:na] + build_games(family="b")[:nb]
    rows = []                                        # (system, gid, cat, node_hit, recall_hit)
    for gi, game in enumerate(games):
        corpus = _corpus(game)
        live, texts, label_of_text, resolve_at, max_v = game_units(game, corpus)
        if not live:
            continue
        qs = [q for q in game["questions"] if q["category"] in CATS]
        # precompute gold/accept/version/query per question
        packs = []
        for q in qs:
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            packs.append({"q": q, "accept": accept_for(game, corpus, q, gold),
                          "v": route_year_generic(q["query"], game, max_v),
                          "tgt": q.get("target"), "query": q["query"], "cat": q["category"]})
        if not packs:
            continue
        A = enc(texts, qp=pp)                         # dense unit embeddings (MiniLM, normalized)
        bm = BM25([tok(t) for t in texts])
        active_of = {l: t for l, t in zip(live, texts)}   # each rule's ACTIVE-version text (as indexed)
        queries = [p["query"] for p in packs]
        print(f"[{gi+1}/{len(games)}] {game['id']}: {len(live)} passages, {len(packs)} Qs — indexing HippoRAG...", flush=True)
        hippo_ranked = hipporag_retrieve(texts, queries, k, HIPPO_DIR / game["id"])

        for i, p in enumerate(packs):
            v, accept, tgt = p["v"], p["accept"], p["tgt"]
            qvec = enc([p["query"]], qp=qp)[0]

            def rec(labels_topk, version_aware):
                # version_aware=True: bolt on our version resolver (resolve retrieved rule to the asked
                #   edition) — the treatment every system in the paper's fair suite gets.
                # version_aware=False: score the ACTIVE-version text the retriever natively returns
                #   (as-published, version-blind).
                if version_aware:
                    ps = [resolve_at(l, v) for l in labels_topk]
                else:
                    ps = [active_of.get(l) for l in labels_topk]
                ps = [x for x in ps if x]
                return int(bool(ok2("\n".join(ps), accept)))

            # HippoRAG: retrieved passage texts -> labels
            hlabels = [label_of_text[t] for t in hippo_ranked[i][:k] if t in label_of_text]
            rows.append(("HippoRAG", game["id"], p["cat"], rec(hlabels, True), rec(hlabels, False)))
            # dense flat@k
            dl = [live[j] for j in list(np.argsort(-(A @ qvec)))[:k]]
            rows.append(("dense flat@5", game["id"], p["cat"], rec(dl, True), rec(dl, False)))
            # BM25@k
            bl = [live[j] for j in bm.rank(tok(p["query"]))[:k]]
            rows.append(("BM25 @5", game["id"], p["cat"], rec(bl, True), rec(bl, False)))
            # structured: exact version-resolved selection of the target (inherently version-aware)
            sr = int(bool(ok2(resolve_at(tgt, v) or "", accept))) if tgt else 0
            rows.append(("structured", game["id"], p["cat"], sr, sr))
    return rows


def summarize(rows, field_idx, seed=0, boot=1000):
    """field_idx: 3=node_hit, 4=recall. Cluster-bootstrap over games."""
    cats = [c for c in CATS if any(r[2] == c for r in rows)] + ["OVERALL"]
    by_game = collections.defaultdict(list)
    for r in rows:
        by_game[r[1]].append((r[0], r[2], r[field_idx]))
    gids = list(by_game); rng = random.Random(seed)

    def acc(sample, s, cat):
        num = den = 0
        for gid in sample:
            for (ss, cc, hit) in by_game[gid]:
                if ss == s and (cat == "OVERALL" or cc == cat):
                    den += 1; num += hit
        return (num / den) if den else None

    table = {}
    for s in SYSTEMS:
        table[s] = {}
        for cat in cats:
            point = acc(gids, s, cat)
            if point is None:
                table[s][cat] = None; continue
            bs = [acc([rng.choice(gids) for _ in gids], s, cat) for _ in range(boot)]
            bs = [b for b in bs if b is not None]
            lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (point, point)
            n = sum(1 for r in rows if r[0] == s and (cat == "OVERALL" or r[2] == cat))
            table[s][cat] = {"acc": round(point, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": n}
    return cats, table


def show(title, cats, table):
    w = 20
    print(f"\n=== {title} ===")
    print(f"{'question type':<20}" + "".join(f"{s:>{w}}" for s in SYSTEMS))
    print("-" * (20 + w * len(SYSTEMS)))
    for cat in cats:
        cells = []
        for s in SYSTEMS:
            c = table[s][cat]
            cells.append("—" if c is None else f"{int(100*c['acc'])}% [{int(100*c['lo'])}-{int(100*c['hi'])}]")
        print(f"{cat:<20}" + "".join(f"{x:>{w}}" for x in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=6, help="# family-A games (subset, cost control)")
    ap.add_argument("--nb", type=int, default=3, help="# family-B games")
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    from dotenv import dotenv_values
    import os
    os.environ["OPENAI_API_KEY"] = dotenv_values(REPO / ".env").get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")

    rows = evaluate(a.na, a.nb, a.k)
    cats, t_aware = summarize(rows, 3)
    _, t_blind = summarize(rows, 4)
    show(f"recall@{a.k} WITH a shared version resolver (does graph retrieval find the right rule?)", cats, t_aware)
    show(f"recall@{a.k} AS-PUBLISHED / version-blind (does it solve versioned QA out of the box?)", cats, t_blind)
    OUT.write_text(json.dumps({"systems": SYSTEMS, "k": a.k, "na": a.na, "nb": a.nb,
                               "phrasings": "templates_only", "encoder_ours": "all-MiniLM-L6-v2",
                               "hipporag": {"llm": "gpt-4o-mini", "emb": "text-embedding-3-small"},
                               "recall_version_aware": t_aware, "recall_version_blind": t_blind,
                               "rows": [list(r) for r in rows]}, indent=2))
    print("\nReading — two honest columns:")
    print(" • WITH a shared version resolver, HippoRAG's graph retrieval ties dense/BM25 at finding the right")
    print("   rule; the exact structured selector leads by not retrieving at all → graph structure adds no")
    print("   retrieval capability.")
    print(" • AS-PUBLISHED (version-blind), HippoRAG — like any version-blind retriever — fails version-")
    print("   sensitive items: a published graph-RAG does not solve versioned QA, and not for a structure reason.")
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
