#!/usr/bin/env python3
"""Games benchmark — RETRIEVER SWEEP (Axis 1: base-retrieval quality, fair & open).

Runs multiple open retrievers through the IDENTICAL pipeline (same corpus/questions/gold/metric),
each in BOTH modes:
  - flat   = version-blind dense/lexical retrieval (ranks across all versions of the game)
  - routed = version-aware (scope to the asked version) — the technique under test, retriever-agnostic

Decisive question: does a STRONGER retriever close the version gap without version-awareness?
(Prediction: no — near-duplicate versions cap every version-blind retriever.)

Retrievers (100% open): BM25 (rank_bm25), MiniLM, e5-large-v2, BGE-large-v1.5, te3-small (our standard).
Metric: point_in_time-IMPLICIT exact (uid,version) acc@1 (pure content retrieval — embedder-sensitive),
and change_explicit exact-unit acc@1. Bootstrap 95% CIs on the routed−flat contrast.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
from games_bench.core import load_corpus
from games_bench.evaluate import build_units, make_encoder, boot_ci, paired_ci

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "games_bench" / "data"

DENSE = {  # name -> sentence-transformer id (or te3-{small,large} via API)
    "MiniLM (weak)": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "e5-large-v2": "intfloat/e5-large-v2",
    "BGE-large-v1.5": "BAAI/bge-large-en-v1.5",
    "te3-small (ours)": "te3-small",
    "te3-large (strongest)": "te3-large",
}


def dense_unit_emb(name, model_id, units, chash):
    ecache = CACHE / f"_units_{name.split()[0]}_{chash}.npy"
    if ecache.exists():
        return np.load(ecache)
    enc, (qp, pp) = make_encoder(model_id if model_id != "te3-small" else "te3-small")
    U = enc([u["text"] for u in units], qp=pp); np.save(ecache, U)
    return U


def dense_query_emb(name, model_id, queries):
    enc, (qp, pp) = make_encoder(model_id if model_id != "te3-small" else "te3-small")
    return enc(queries, qp=qp)


def score_retriever(rank_flat, rank_routed, items, idxs):
    f = [1.0 if rank_flat(qi)[0] in g else 0.0 for qi, g in idxs]
    r = [1.0 if rank_routed(qi)[0] in g else 0.0 for qi, g in idxs]
    return f, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--only", default="", help="comma-substr filter of retriever names")
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    items = json.loads((REPO / args.questions).read_text())
    units = build_units(corpus); chash = corpus.content_hash()
    by_game = {}
    for i, u in enumerate(units):
        by_game.setdefault(u["game"], []).append(i)

    # the two embedder-sensitive slices
    pit_impl = [(qi, {tuple(x) for x in it["gold_units"]}) for qi, it in enumerate(items)
                if it["gtype"] == "point_in_time" and it["anchor"] == "implicit"]
    chg = [(qi, {tuple(x) for x in it["gold_units"]}) for qi, it in enumerate(items)
           if it["gtype"] == "change_explicit"]
    print(f"corpus {chash}: {len(units)} units · point-in-time-implicit n={len(pit_impl)} · change_explicit n={len(chg)}\n")

    rows = []  # (name, slice, flatmean, routedmean, dmean, dlo, dhi)

    def eval_dense(name, U, Q):
        def flat(qi):
            it = items[qi]; cand = np.array(by_game[it["game"]])
            order = cand[np.argsort(-(U[cand] @ Q[qi]))]
            return [(units[i]["uid"], units[i]["version"]) for i in order]
        def routed(qi):
            it = items[qi]; v = it["version"]
            cand = np.array([i for i in by_game[it["game"]] if units[i]["version"] == v])
            if not len(cand): return flat(qi)
            order = cand[np.argsort(-(U[cand] @ Q[qi]))]
            return [(units[i]["uid"], units[i]["version"]) for i in order]
        return flat, routed

    def eval_bm25():
        from rank_bm25 import BM25Okapi
        toks = [re.findall(r"[a-z0-9]+", u["text"].lower()) for u in units]
        bm = BM25Okapi(toks)
        qtok = [re.findall(r"[a-z0-9]+", items[qi]["query"].lower()) for qi in range(len(items))]
        allscores = {}
        def scores(qi):
            if qi not in allscores: allscores[qi] = np.asarray(bm.get_scores(qtok[qi]))
            return allscores[qi]
        def flat(qi):
            it = items[qi]; cand = np.array(by_game[it["game"]]); s = scores(qi)
            order = cand[np.argsort(-s[cand])]
            return [(units[i]["uid"], units[i]["version"]) for i in order]
        def routed(qi):
            it = items[qi]; v = it["version"]
            cand = np.array([i for i in by_game[it["game"]] if units[i]["version"] == v])
            if not len(cand): return flat(qi)
            s = scores(qi); order = cand[np.argsort(-s[cand])]
            return [(units[i]["uid"], units[i]["version"]) for i in order]
        return flat, routed

    retrievers = []
    if not args.only or "bm25" in args.only.lower():
        retrievers.append(("BM25 (lexical)", "bm25"))
    for name, mid in DENSE.items():
        if not args.only or any(o.strip().lower() in name.lower() for o in args.only.split(",")):
            retrievers.append((name, mid))

    for name, mid in retrievers:
        try:
            if mid == "bm25":
                flat, routed = eval_bm25()
            else:
                U = dense_unit_emb(name, mid, units, chash)
                Q = dense_query_emb(name, mid, [it["query"] for it in items])
                flat, routed = eval_dense(name, U, Q)
        except Exception as e:
            print(f"  [skip {name}: {type(e).__name__} {str(e)[:80]}]"); continue
        for slc, label in [(pit_impl, "point_in_time-implicit"), (chg, "change_explicit")]:
            f, r = score_retriever(flat, routed, items, slc)
            dm, dl, dh = paired_ci(r, f)
            rows.append((name, label, 100 * np.mean(f), 100 * np.mean(r), dm, dl, dh))
        print(f"  ✓ {name}", flush=True)

    # ── table ──
    print("\n" + "=" * 96)
    print("AXIS-1 RETRIEVER SWEEP — version-blind (flat) vs version-aware (routed), identical pipeline")
    print("=" * 96)
    for slc_label in ["point_in_time-implicit", "change_explicit"]:
        print(f"\n[{slc_label}]   (exact (uid,version) acc@1)")
        print(f"  {'retriever':<20}{'flat (vblind)':>16}{'routed (vaware)':>18}{'Δ routed−flat (95% CI)':>30}")
        for (name, label, fm, rm, dm, dl, dh) in rows:
            if label != slc_label: continue
            sig = " *" if dl > 0 else ""
            print(f"  {name:<20}{fm:>12.1f}{rm:>16.1f}{dm:>16.1f} [{dl:.1f},{dh:.1f}]{sig}")
    print("\nReading: if FLAT stays low across ALL retrievers (incl. SOTA), the bottleneck is version-blindness,")
    print("not retriever strength — and version-aware routing lifts every retriever (Δ significant). * = CI excludes 0.")


if __name__ == "__main__":
    raise SystemExit(main())
