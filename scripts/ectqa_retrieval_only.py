#!/usr/bin/env python3
"""Budget-matched RETRIEVAL-ONLY arm on ECT-QA (supervisor review MW4 residual).

The same-ruler table's graph rows are system-level: HippoRAG 2 / LightRAG / TG-RAG run
their native context assembly and generation end-to-end, while the flat arms share one
reader prompt and a 12K-token evidence budget. This script removes that confound:
each graph system contributes ONLY its retrieval; a shared reader (deepseek-chat, T=0,
max_tokens=320, the flat arms' READER_SYS prompt) reads every system's context packed
to the same 12K cl100k-token budget, and the same judge scores all answers. Differences
between these rows and the flat rows now isolate retrieval quality alone.

Arms produced: hipporag-ro, lightrag-ro, tgrag-ro.
(naive / vtext / vaware already use this exact reader+budget+judge; their stored rows in
tgrag_ectqa_*_deepseek_e5-large.json are directly comparable — no rerun needed.)

Requires the existing e5-large/deepseek graph stores in external_benchmarks/_ectqa_cache/
(refuses to rebuild; building is a separate audited step). Checkpoints every 25 questions,
resumes automatically, prints "[n/656]" progress lines.

Run:  python -u scripts/ectqa_retrieval_only.py
Writes games_bench/data/tgrag_ectqa_retrievalonly_deepseek_e5-large.json
"""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# harness: reuse the same-ruler evaluator's chunker/reader/judge/tokenizer verbatim
ee = _load("ee", REPO / "scripts" / "tgrag_ectqa_eval.py")
ee.EMB_MODEL = "e5-large"
ee.READER_MODEL = "deepseek-chat"
ee.JUDGE_MODEL = "deepseek-chat"
ENC, BUDGET, CACHE = ee.ENC, ee.NAIVE_BUDGET, ee.CACHE
OUT = REPO / "games_bench" / "data" / "tgrag_ectqa_retrievalonly_deepseek_e5-large.json"
CKPT = CACHE / "partial_retrievalonly.json"
SYSTEMS = ["hipporag-ro", "lightrag-ro", "tgrag-ro"]


def cap_tokens(text: str, budget: int = BUDGET):
    ids = ENC.encode(text or "")
    return ENC.decode(ids[:budget]), min(len(ids), budget)


def pack_passages(passages, budget: int = BUDGET):
    out, tok = [], 0
    for p in passages:
        n = len(ENC.encode(p))
        if tok + n > budget:
            continue
        out.append(p)
        tok += n
        if tok >= budget:
            break
    return "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(out)), tok


def main():
    os.environ["TGRAG_EMBEDDER"] = ee._LOCAL_EMB["e5-large"]
    docs = ee._ectqa_docs_for_tgrag()

    wd_t = CACHE / "tgrag_ectqa_graph_e5-large_deepseek"
    wd_h = CACHE / "hipporag_ectqa_graph_e5-large"
    wd_l = CACHE / "lightrag_ectqa_graph_e5-large"
    for wd in (wd_t, wd_h, wd_l):
        if not wd.exists():
            sys.exit(f"graph store missing: {wd} — build it with tgrag_ectqa_eval.py first")

    tr = _load("tr", REPO / "scripts" / "tgrag_run.py")
    tgrag_g = tr.make_graph(wd_t, backend="deepseek")
    tr.QUERY_PHASE = True
    hp = _load("hp", REPO / "scripts" / "hipporag_run.py")
    h = hp.build(wd_h, docs, fresh=False)
    lr = _load("lr", REPO / "scripts" / "lightrag_run.py")
    rag = lr.build(wd_l, docs, fresh=False)
    print("all three graph stores loaded.", flush=True)

    def context_for(system: str, query: str):
        if system == "tgrag-ro":
            res = tgrag_g.query(query, param=tr.QueryParam(mode="local", only_need_context=True))
            ctx = res[0] if isinstance(res, tuple) else res
            return cap_tokens(str(ctx or ""))
        if system == "hipporag-ro":
            sols = h.retrieve(queries=[query], num_to_retrieve=60)
            return pack_passages(list(sols[0].docs))
        if system == "lightrag-ro":
            ctx = lr._loop().run_until_complete(
                rag.aquery(query, param=lr.QueryParam(mode="hybrid", only_need_context=True)))
            return cap_tokens(str(ctx or ""))
        raise ValueError(system)

    import gzip
    qs = [json.loads(l) for l in gzip.open(ee.QUESTIONS, "rt")] if str(ee.QUESTIONS).endswith(".gz") \
        else [json.loads(l) for l in open(ee.QUESTIONS)]

    rows, agg = [], {s: [] for s in SYSTEMS}
    if CKPT.exists():
        rows = json.loads(CKPT.read_text()).get("rows", [])
        for r in rows:
            for s in SYSTEMS:
                if s in r:
                    agg[s].append(r[s]["correct"])
        print(f"resuming: {len(rows)}/{len(qs)} done", flush=True)
    start = len(rows)

    for qi, q in enumerate(qs):
        if qi < start:
            continue
        query, gold = q["question"], q["answer"]
        rec = {"q": query, "gold": gold, "qtype": q.get("question_type")}
        for s in SYSTEMS:
            try:
                ctx, ntok = context_for(s, query)
            except Exception as e:
                print(f"  {s} retrieve err: {type(e).__name__} {str(e)[:70]}", flush=True)
                continue
            ans = ee._gen(ee.READER_MODEL, ee.READER_SYS.format(content=ctx or "(none)"),
                          query, max_tokens=320)
            sc = ee.judge(query, gold, ans)
            if sc is None:
                continue
            agg[s].append(sc[0])
            rec[s] = {"n_ctx_tokens": ntok, "correct": round(sc[0], 3), "refusal": round(sc[1], 3),
                      "incorrect": round(sc[2], 3), "ans": str(ans),
                      "ans_sha256": hashlib.sha256(str(ans).encode()).hexdigest()}
        rows.append(rec)
        if (qi + 1) % 10 == 0:
            line = "  ".join(f"{s}: C={sum(agg[s])/len(agg[s]):.3f}" for s in SYSTEMS if agg[s])
            print(f"[{qi+1}/{len(qs)}] {line}", flush=True)
        if (qi + 1) % 25 == 0:
            CKPT.write_text(json.dumps({"done": qi + 1, "rows": rows}))

    res = {"benchmark": "ECT-QA local_base — RETRIEVAL-ONLY arms (shared reader/prompt/12K budget/judge)",
           "n": len(qs), "reader": ee.READER_MODEL, "judge": ee.JUDGE_MODEL, "embedder": ee.EMB_MODEL,
           "budget_tokens": BUDGET,
           "note": "graph systems contribute retrieval only; generation confound removed (MW4)",
           "results": {s: {"correct": round(sum(agg[s]) / len(agg[s]), 3), "n": len(agg[s])}
                       for s in SYSTEMS if agg[s]},
           "rows": rows}
    OUT.write_text(json.dumps(res, indent=1))
    print("\n=== retrieval-only (shared reader) ===")
    for s in SYSTEMS:
        if agg[s]:
            print(f"{s:14s} correct={sum(agg[s])/len(agg[s]):.3f}  n={len(agg[s])}")
    print("flat arms for comparison (stored, same reader/budget/judge): naive 0.489, vtext 0.555, vaware 0.729")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
