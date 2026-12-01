#!/usr/bin/env python3
"""BM25 baseline on VERA-Bench — the canonical LEXICAL IR baseline reviewers expect.

Motivation: our fair-baseline suite so far uses a DENSE retriever (all-MiniLM-L6-v2). A classic
lexical baseline (Okapi BM25) is the standard reference point in information retrieval, and a
benchmark that omits it invites the question "does the negative result just reflect one encoder?".
This adds BM25 as a first-class fair baseline, measured with the SAME recall-in-context (L1) metric
and the SAME audited scorer as everything else, so it is directly comparable to dense flat@k and to
the structured index.

Method (deterministic, NO LLM, NO embedding model):
  * retrieval units = each game's live clauses at their active version (same units the dense
    baseline embeds), tokenised by lowercase word/number;
  * rank clauses by Okapi BM25 (k1=1.5, b=0.75) against the query tokens;
  * take top-k, version-resolve each clause at the routed version, and check whether the gold answer
    is present (L1 recall), scored by the audited containment scorer (accept_for / ok2);
  * cluster-bootstrap 95% CIs over games (resample games), exactly as the dense harness.

Run:  python scripts/sat_bm25_eval.py [--na 24 --nb 24 --no-para]
Writes games_bench/data/sat_bm25.json and prints BM25 next to dense flat@5 / structured (from the
existing sat_fair_rag.pergame.json artifact, if present).
"""
from __future__ import annotations
import sys, re, json, math, argparse, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import route_year_generic
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "games_bench" / "data" / "sat_bm25.json"
FAIR = REPO / "games_bench" / "data" / "sat_fair_rag.pergame.json"   # dense/structured, for comparison
CATS = ["as_of_multi", "change_multi", "cross_ref", "temporal_cross_ref",
        "temporal_multi_hop", "stop_early"]
K = 5


def tok(s: str):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


class BM25:
    """Okapi BM25 (k1, b) over a fixed set of documents."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs; self.N = len(docs); self.k1 = k1; self.b = b
        self.avgdl = (sum(len(d) for d in docs) / self.N) if self.N else 0.0
        self.tf = [collections.Counter(d) for d in docs]
        df = collections.Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def rank(self, q):
        qt = [w for w in q if w in self.idf]
        scores = np.zeros(self.N)
        for i in range(self.N):
            tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
            for w in qt:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores[i] = s
        return list(np.argsort(-scores))


def game_units(game, corpus):
    """Live clauses at their active version + a version-resolver with lineage fallback
    (mirrors v4h_eval.game_view exactly, but with no embedding model)."""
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

    return live, texts, resolve_at, max_v


def evaluate(n_a=24, n_b=24, use_para=True):
    games = build_games(family="a")[:n_a] + build_games(family="b")[:n_b]
    rows = []                                            # (system, gid, cat, hit)
    for game in games:
        corpus = _corpus(game)
        live, texts, resolve_at, max_v = game_units(game, corpus)
        if not live:
            continue
        bm = BM25([tok(t) for t in texts])
        for q in game["questions"]:
            if q["category"] not in CATS:
                continue
            try:
                _gv, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            accept = accept_for(game, corpus, q, gold)
            phrasings = [q["query"]] + (list(q.get("paraphrases") or []) if use_para else [])
            for query in phrasings:
                v = route_year_generic(query, game, max_v)
                order = bm.rank(tok(query))
                for sysname, k in (("bm25@1", 1), (f"bm25@{K}", K)):
                    ctx = [live[i] for i in order[:k]]
                    ps = [resolve_at(lbl, v) for lbl in ctx]
                    ps = [p for p in ps if p]
                    hit = int(bool(ok2("\n".join(ps), accept)))
                    rows.append((sysname, game["id"], q["category"], hit))
    return rows


def summarize(rows, seed=0, boot=1000):
    systems = ["bm25@1", f"bm25@{K}"]
    cats = [c for c in CATS if any(r[2] == c for r in rows)] + ["OVERALL"]
    by_game = collections.defaultdict(list)
    for s, gid, cat, hit in rows:
        by_game[gid].append((s, cat, hit))
    gids = list(by_game); rng = random.Random(seed)

    def acc(sample, s, cat):
        num = den = 0
        for gid in sample:
            for (ss, cc, hit) in by_game[gid]:
                if ss == s and (cat == "OVERALL" or cc == cat):
                    den += 1; num += hit
        return (num / den) if den else None

    table = {}
    for s in systems:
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
    return systems, cats, table


def _cell(c):
    return "—" if c is None else f"{int(100*c['acc'])}% [{int(100*c['lo'])}-{int(100*c['hi'])}]"


def show(systems, cats, table):
    # dense flat@5 + structured for side-by-side comparison, if the fair-RAG artifact exists
    comp = {}
    if FAIR.exists():
        L = json.load(open(FAIR))["L1"]
        comp = {"dense flat@5": L.get(f"sim@{K}", {}), "structured (induced)": L.get(f"graph-induced@{K}", {})}
    cols = systems + list(comp)
    w = 20
    print(f"\n=== BM25 recall-in-context (L1) vs dense flat@{K} / structured — families A+B, k={K} ===")
    print(f"{'question type':<20}" + "".join(f"{c:>{w}}" for c in cols))
    print("-" * (20 + w * len(cols)))
    for cat in cats:
        cells = [_cell(table[s][cat]) for s in systems]
        for name in comp:
            cc = comp[name].get(cat)
            cells.append("—" if not cc else f"{int(100*cc['acc'])}% [{int(100*cc['lo'])}-{int(100*cc['hi'])}]")
        print(f"{cat:<20}" + "".join(f"{x:>{w}}" for x in cells))
    print("\nReading: if BM25@5 ≈ dense flat@5 ≈ structured on OVERALL recall, the negative result is not an")
    print("artifact of the dense encoder — a classic lexical IR baseline keeps up too. Gaps (e.g. cross_ref)")
    print("are reported honestly.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=24)
    ap.add_argument("--nb", type=int, default=24)
    ap.add_argument("--no-para", action="store_true")
    a = ap.parse_args()
    rows = evaluate(n_a=a.na, n_b=a.nb, use_para=not a.no_para)
    systems, cats, table = summarize(rows)
    show(systems, cats, table)
    OUT.write_text(json.dumps({"systems": systems, "k": K, "metric": "L1_recall_in_context",
                               "bm25": {"k1": 1.5, "b": 0.75}, "table": table,
                               "rows": [list(r) for r in rows]}, indent=2))
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
