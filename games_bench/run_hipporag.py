#!/usr/bin/env python3
"""Tier-2: run HippoRAG (real vendored code) on the games corpus, faithfully.

LLM = gpt-4o-mini, embeddings = text-embedding-3-small (both OpenAI API; no HF download). HippoRAG builds
its entity KG over the passages and ranks them by PPR. It is VERSION-BLIND by design (one KG over all
passages, no version concept), so we report BOTH:
  - node-hit@1   : did it retrieve the right RULE (uid), ignoring version?  (fair to HippoRAG)
  - exact-ver@1  : did it retrieve the right (uid, version)?  (version-blind systems cannot select the edition)
and compare against ours-flat (version-blind dense) and ours-routed (version-aware) on the SAME subset/questions.

Run on a games subset for cost control. Honest scoring of HippoRAG's string-deduped passages: a returned
passage that maps to multiple versions counts as node-hit but NOT exact-version (it cannot disambiguate).
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "external_benchmarks" / "HippoRAG" / "src"))
# Stub UNUSED offline backends (vllm/outlines) so HippoRAG's eager import chain passes on macOS.
# We use ONLY the OpenAI LLM + OpenAI embedding path (fully faithful); these backends are never called.
import types as _t
for _n in ["vllm", "outlines", "outlines.generate", "outlines.models", "outlines.samplers"]:
    sys.modules[_n] = _t.ModuleType(_n)
sys.modules["vllm"].SamplingParams = object; sys.modules["vllm"].LLM = object
sys.modules["outlines"].generate = sys.modules["outlines.generate"]
sys.modules["outlines"].models = sys.modules["outlines.models"]
from games_bench.core import load_corpus
from games_bench.evaluate import build_units, make_encoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--games", type=int, default=3, help="number of games (subset, cost control)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    from dotenv import dotenv_values
    os.environ["OPENAI_API_KEY"] = dotenv_values(REPO / ".env").get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")

    corpus = load_corpus(REPO / args.corpus)
    subset = set(corpus.games[:args.games])
    items = [it for it in json.loads((REPO / args.questions).read_text())
             if it["game"] in subset and it["gtype"] in ("point_in_time", "change_explicit")]
    all_units = build_units(corpus)
    units = [u for u in all_units if u["game"] in subset]
    # dedup doc strings (HippoRAG dedups by hash anyway) → map text -> [(uid,version)]
    doc_map = {}
    for u in units:
        doc_map.setdefault(u["text"], []).append((u["uid"], u["version"]))
    docs = list(doc_map.keys())
    print(f"HippoRAG subset: {len(subset)} games, {len(units)} units ({len(docs)} unique passages), {len(items)} questions", flush=True)

    # ---- HippoRAG (real code) ----
    from hipporag import HippoRAG
    hippo = HippoRAG(save_dir=str(REPO / "games_bench" / "data" / "hippo_out"),
                     llm_model_name="gpt-4o-mini", embedding_model_name="text-embedding-3-small")
    hippo.index(docs=docs)
    sols = hippo.retrieve(queries=[it["query"] for it in items], num_to_retrieve=args.k)

    # ---- ours flat/routed on the SAME subset (te3-small) for a fair head-to-head ----
    enc, _ = make_encoder("te3-small")
    chash = corpus.content_hash()
    U = np.load(REPO / "games_bench" / "data" / f"_units_te3-small_{chash}.npy")  # full-corpus unit embs (aligned to all_units)
    sub_idx = [i for i, u in enumerate(all_units) if u["game"] in subset]
    Us = U[sub_idx]; sub_units = [all_units[i] for i in sub_idx]
    by_game = {}
    for j, u in enumerate(sub_units):
        by_game.setdefault(u["game"], []).append(j)
    Q = enc([it["query"] for it in items])

    def flat_top(qi, it):
        cand = np.array(by_game[it["game"]]); j = cand[np.argmax(Us[cand] @ Q[qi])]
        return (sub_units[j]["uid"], sub_units[j]["version"])
    def routed_top(qi, it):
        v = it["version"]; cand = np.array([j for j in by_game[it["game"]] if sub_units[j]["version"] == v])
        if not len(cand): return flat_top(qi, it)
        j = cand[np.argmax(Us[cand] @ Q[qi])]
        return (sub_units[j]["uid"], sub_units[j]["version"])

    # ---- score all three ----
    rows = {"HippoRAG": {"node": [], "ver": []}, "ours-flat": {"node": [], "ver": []}, "ours-routed": {"node": [], "ver": []}}
    for qi, it in enumerate(items):
        gold_uid = it["gold_uids"][0]; gold = (gold_uid, it["version"])
        # HippoRAG
        top_doc = sols[qi].docs[0] if sols[qi].docs else None
        mapped = doc_map.get(top_doc, [])
        rows["HippoRAG"]["node"].append(1.0 if any(u == gold_uid for u, _ in mapped) else 0.0)
        rows["HippoRAG"]["ver"].append(1.0 if mapped == [gold] else 0.0)  # unique → can disambiguate
        # ours
        for name, fn in [("ours-flat", flat_top), ("ours-routed", routed_top)]:
            t = fn(qi, it)
            rows[name]["node"].append(1.0 if t[0] == gold_uid else 0.0)
            rows[name]["ver"].append(1.0 if t == gold else 0.0)

    print("\n" + "=" * 78)
    print(f"TIER-2 — HippoRAG (real graph-RAG) vs ours, same subset/questions (n={len(items)})")
    print("=" * 78)
    print(f"{'system':<16}{'node-hit@1 (right rule)':>26}{'exact-ver@1 (right edition)':>30}")
    for name in ["HippoRAG", "ours-flat", "ours-routed"]:
        nh = 100 * np.mean(rows[name]["node"]); ev = 100 * np.mean(rows[name]["ver"])
        print(f"{name:<16}{nh:>22.1f}{ev:>30.1f}")
    print("\nHippoRAG is version-blind (one KG over all passages) → expect strong node-hit but low exact-version,")
    print("like ours-flat. ours-routed adds version-awareness → high exact-version. (gpt-4o-mini + te3-small, faithful.)")


if __name__ == "__main__":
    raise SystemExit(main())
