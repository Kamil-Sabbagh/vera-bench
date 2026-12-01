#!/usr/bin/env python3
"""Cross-eval Direction A: the MISSING fair baseline on TG-RAG's own ECT-QA benchmark.

TG-RAG (Han et al., 2025, arXiv 2510.13590) reports temporal-graph 0.599 vs NaiveRAG 0.385 on ECT-QA, and
their own ablation shows the gain is ~temporal-filtering, ~2pts graph (PPR). But they never test a
version-AWARE *non-graph* baseline. We add it, on their data, with their setup:
  * their chunking (1200/100), their embedder (text-embedding-3-small), their reader prompt
    (naive_rag_response), their reader model (gpt-4o-mini), their fact-level LLM judge (appendix).
Two systems, identical except retrieval:
  * naive       : version-BLIND flat top-chunks by cosine, up to their 12K-token budget  (reproduces ~0.385).
  * vaware       : TG-RAG's OWN query-time temporal identification (extract company+time scope from the
                   question via an LLM), FILTER chunks to that (company, year, quarter), then flat top-chunks
                   to 12K. = TG-RAG's time step + flat retrieval, no graph. Isolates the graph's contribution.
If vaware ~ 0.599, the graph adds nothing beyond temporal identification -> confirms our thesis on their data.

Run:  python scripts/tgrag_ectqa_eval.py --limit 40 --modes naive,vaware      # smoke
      python scripts/tgrag_ectqa_eval.py --modes naive,vaware                 # full 656 local_base
Writes games_bench/data/tgrag_ectqa.json
"""
from __future__ import annotations
import os, sys, json, gzip, re, argparse, hashlib, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from dotenv import dotenv_values
_env = dotenv_values(REPO / ".env")
os.environ["OPENAI_API_KEY"] = _env.get("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")

import tiktoken
from openai import OpenAI
CLIENT = OpenAI()
ENC = tiktoken.get_encoding("cl100k_base")

TG = REPO / "external_benchmarks" / "Temporal-GraphRAG"
CORPUS = TG / "ect-qa" / "corpus" / "base.jsonl.gz"
QUESTIONS = TG / "ect-qa" / "questions" / "local_base.jsonl"
OUT = REPO / "games_bench" / "data" / "tgrag_ectqa.json"
CACHE = REPO / "external_benchmarks" / "_ectqa_cache"
CACHE.mkdir(exist_ok=True)

CHUNK_SIZE, OVERLAP = 1200, 100
NAIVE_BUDGET = 12000                       # naive_max_token_for_text_unit
EMB_MODEL = "text-embedding-3-small"
READER_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o-mini"

READER_SYS = ("You're a helpful assistant. Below is the knowledge you know:\n{content}\n---\n"
              "If you don't know the answer or the provided knowledge does not contain sufficient information, "
              "just say so. Do not make anything up. Do not include information where the supporting evidence "
              "is not provided. Answer concisely.")

# TG-RAG's query-centric time identification (adapted from their temporal-extraction prompt): pull the
# company names and the time scope (year/quarter pairs) the question asks about.
TIME_SYS = (
    "Extract, from the user's question about company earnings, (a) the company name(s) mentioned and "
    "(b) every specific time point the question needs, as year+quarter. Expand ranges and relative phrases "
    "(e.g. 'between Q4 2021 and Q2 2022' -> those quarters; 'in 2022' -> q1..q4 2022). "
    'Return STRICT JSON: {"companies": ["..."], "times": [["2022","q1"], ...]}. '
    "If no company or no specific time is identifiable, use empty lists.")

JUDGE_SYS = (
    "You are a fact-level evaluation assistant. Given a question, the ground-truth answer, and a model "
    "prediction, identify the distinct factual elements required by the ground-truth answer, and classify "
    "the prediction on each element as exactly one of: correct (value matches the gold, allowing obvious "
    "equivalence), refusal (the model explicitly declined / said it lacks evidence for that element), or "
    "incorrect (the model gave a wrong or hallucinated value). If the ground-truth answer is 'unanswerable', "
    "there is 1 element: the model is correct only if it refuses/says unanswerable, else incorrect. "
    "Use exact matching unless meaning is obviously equivalent; do not infer missing values. "
    'Return STRICT JSON: {"correct": <int>, "refusal": <int>, "incorrect": <int>} counting elements; they sum '
    "to the number of gold elements.")


def _chat(model, system, user, max_tokens=400, temp=0.0, retries=4):
    for a in range(retries):
        try:
            r = CLIENT.chat.completions.create(model=model, temperature=temp, max_tokens=max_tokens, timeout=90,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            if a == retries - 1:
                return f"(err {type(e).__name__})"
            time.sleep(2 ** a * 3)


def _reconnect_qwen():
    """Re-establish the SSH tunnel to the Qwen proxy on :4000 (it drops intermittently).
    Site-specific tunnel command comes from the environment (release hygiene: no personal
    endpoints/usernames in code). No-op when unset."""
    import os, subprocess, time
    cmd = os.environ.get("QWEN_TUNNEL_CMD")
    if not cmd:
        print("QWEN_TUNNEL_CMD not set; skipping tunnel reconnect"); return
    subprocess.run("pkill -f 'ssh.*-L 4000:'", shell=True)
    subprocess.run(cmd, shell=True, cwd=str(REPO))
    time.sleep(4)


def _gen(model, system, user, max_tokens=400):
    """Dispatch a chat call: OpenAI direct, else the codebase's unified ask() (deepseek/qwen).
    For qwen, a '(err' sentinel usually means the tunnel dropped -> reconnect and retry so the
    question isn't lost (otherwise it's excluded from the denominator, shrinking n)."""
    if model in ("gpt-4o", "gpt-4o-mini"):
        return _chat(model, system, user, max_tokens)
    from games_bench.v4h_probes import ask
    out = ask(model, system, user, max_tokens)
    if model.startswith("qwen") and isinstance(out, str) and out.startswith("(err"):
        for _ in range(3):
            _reconnect_qwen()
            out = ask(model, system, user, max_tokens)
            if not out.startswith("(err"):
                break
    return out


def _json(s):
    m = re.search(r"\{.*\}", s or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ---------- corpus -> chunks (their 1200/100) ----------
def build_chunks():
    cf = CACHE / "chunks.json"
    if cf.exists():
        return json.loads(cf.read_text())
    chunks = []
    for line in gzip.open(CORPUS, "rt"):
        d = json.loads(line)
        toks = ENC.encode(d["cleaned_content"] or "")
        i = 0
        while i < len(toks):
            piece = toks[i:i + CHUNK_SIZE]
            chunks.append({"text": ENC.decode(piece), "company": d["company_name"],
                           "year": str(d["year"]), "quarter": str(d["quarter"]).lower(),
                           "ntok": len(piece)})
            if i + CHUNK_SIZE >= len(toks):
                break
            i += CHUNK_SIZE - OVERLAP
    cf.write_text(json.dumps(chunks))
    print(f"  built {len(chunks)} chunks from {CORPUS.name}", flush=True)
    return chunks


def _parse_header(raw):
    """Derive (company, year, quarter) from a transcript's OWN header text — NO metadata field.
    Motley Fool format: '... Motley Fool.  <Company> ( <TICKER> ...  Q<N> <YYYY> Earnings Call'."""
    head = (raw or "")[:500]
    m = re.search(r"Q([1-4])\s+(20\d\d)", head)
    year, quarter = (m.group(2), f"q{m.group(1)}") if m else ("", "")
    cm = re.search(r"Motley Fool\.?\s*(.+?)\s*\(\s*[A-Za-z.]{1,6}", head, re.S)
    company = re.sub(r"\s+", " ", cm.group(1)).strip() if cm else ""
    return company, year, quarter


def build_chunks_hdr():
    """Chunks with each transcript's OWN header line prepended to the text (text-only temporal cue,
    no metadata tag). Used by the `vtext` mode: a realistic retriever that must find the right time
    from what's written in the transcript, with NO hard metadata filter."""
    cf = CACHE / "chunks_hdr.json"
    if cf.exists():
        return json.loads(cf.read_text())
    out = []
    for line in gzip.open(CORPUS, "rt"):
        d = json.loads(line)
        comp, yr, qt = _parse_header(d["raw_content"])
        hdr = f"[{comp} {qt.upper()} {yr} earnings call] " if (yr and qt) else ""
        toks = ENC.encode(d["cleaned_content"] or "")
        i = 0
        while i < len(toks):
            piece = toks[i:i + CHUNK_SIZE]
            text = hdr + ENC.decode(piece)
            out.append({"text": text, "ntok": len(ENC.encode(text))})
            if i + CHUNK_SIZE >= len(toks):
                break
            i += CHUNK_SIZE - OVERLAP
    cf.write_text(json.dumps(out))
    print(f"  built {len(out)} header-augmented chunks (text-only temporal cue)", flush=True)
    return out


_MINILM = None                                             # lazily-loaded local encoder (free, no OpenAI)


# local (free) embedders: short name -> HF/sentence-transformers id. e5-large is a strong, fair alternative
# to MiniLM (1024-dim, query:/passage: prefixes) so TG-RAG's graph gets fair seeds in the head-to-head.
_LOCAL_EMB = {"minilm": "all-MiniLM-L6-v2", "e5-large": "intfloat/e5-large-v2"}

def _is_local(): return EMB_MODEL in _LOCAL_EMB
def _emb_tag():  return EMB_MODEL if _is_local() else "te3small"

def _minilm():
    global _MINILM
    if _MINILM is None:
        from games_bench.evaluate import make_encoder
        _MINILM = make_encoder(_LOCAL_EMB[EMB_MODEL])       # (enc, (qp, pp))
    return _MINILM


def embed_chunks(chunks, tag=None):
    ef = CACHE / f"chunk_emb_{tag or _emb_tag()}.npy"
    if ef.exists():
        return np.load(ef)
    if _is_local():                                        # local, free (minilm | e5-large)
        enc, (qp, pp) = _minilm()
        M = np.array(enc([c["text"] for c in chunks], qp=pp), dtype=np.float32)
    else:                                                  # OpenAI te3-small (batched by token budget)
        vecs, i = [], 0
        while i < len(chunks):
            j, tok = i, 0
            while j < len(chunks) and (tok + chunks[j]["ntok"]) < 250_000 and (j - i) < 200:
                tok += chunks[j]["ntok"]; j += 1
            r = CLIENT.embeddings.create(model=EMB_MODEL, input=[c["text"] for c in chunks[i:j]])
            vecs.extend([e.embedding for e in r.data]); print(f"  embedded {j}/{len(chunks)}", flush=True); i = j
        M = np.array(vecs, dtype=np.float32)
    M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    np.save(ef, M)
    return M


def embed_query(q):
    if _is_local():
        enc, (qp, pp) = _minilm()
        v = np.array(enc([q], qp=qp)[0], dtype=np.float32)
    else:
        r = CLIENT.embeddings.create(model=EMB_MODEL, input=[q])
        v = np.array(r.data[0].embedding, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def retrieve(qvec, chunks, M, keep_idx, budget=NAIVE_BUDGET):
    """Top chunks by cosine over the allowed index set, packed to the token budget."""
    if keep_idx is None:
        order = np.argsort(-(M @ qvec))
    else:
        idx = np.array(sorted(keep_idx))
        if len(idx) == 0:
            return []
        sub = M[idx] @ qvec
        order = idx[np.argsort(-sub)]
    out, tok = [], 0
    for j in order:
        c = chunks[int(j)]
        if tok + c["ntok"] > budget:
            continue
        out.append(c["text"]); tok += c["ntok"]
        if tok >= budget:
            break
    return out


def vaware_keep(q, chunks, comp_index):
    """TG-RAG-style time identification -> set of chunk indices matching company+time scope."""
    js = _json(_gen(READER_MODEL, TIME_SYS, q, max_tokens=200))
    if not js:
        return None, js
    comps = [_norm(c) for c in js.get("companies", []) if c]
    times = {(str(y), str(qt).lower()) for y, qt in js.get("times", []) if y}
    keep = set()
    for ci, c in enumerate(chunks):
        cN = _norm(c["company"])
        comp_ok = (not comps) or any(x and (x in cN or cN in x) for x in comps)
        time_ok = (not times) or ((c["year"], c["quarter"]) in times)
        if comp_ok and time_ok:
            keep.add(ci)
    return (keep if (comps or times) else None), js


def judge(q, gold, pred):
    u = f"Question: {q}\nGround-truth answer: {gold}\nModel prediction: {pred}"
    js = _json(_gen(JUDGE_MODEL, JUDGE_SYS, u, max_tokens=120))
    if not js:
        return None
    c, r, i = int(js.get("correct", 0)), int(js.get("refusal", 0)), int(js.get("incorrect", 0))
    tot = c + r + i
    return (c / tot, r / tot, i / tot) if tot else (0.0, 1.0, 0.0)


def _ectqa_docs_for_tgrag(limit=0, companies=None):
    """ECT-QA base corpus as [{title, doc}] for TG-RAG's own indexing (title encodes company+quarter)."""
    docs = []
    for line in gzip.open(CORPUS, "rt"):
        d = json.loads(line)
        if companies and d["company_name"] not in companies:
            continue
        title = f"{d['company_name']} — {d['year']} {str(d['quarter']).upper()} earnings call"
        docs.append({"title": title, "doc": d["cleaned_content"] or ""})
        if limit and len(docs) >= limit:
            break
    return docs


def main():
    global READER_MODEL, JUDGE_MODEL, EMB_MODEL, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", default="naive,vaware")
    ap.add_argument("--reader", default="gpt-4o-mini")
    ap.add_argument("--judge", default=None, help="default: same as reader")
    ap.add_argument("--embedder", default="text-embedding-3-small", help="text-embedding-3-small | minilm | e5-large")
    ap.add_argument("--tgrag-doc-limit", type=int, default=0, help="cap corpus docs for the TG-RAG graph build (0=all; for testing/scoped runs)")
    ap.add_argument("--out", default=None, help="output json basename (default keyed by reader+embedder)")
    a = ap.parse_args()
    modes = [m.strip() for m in a.modes.split(",")]
    READER_MODEL = a.reader
    JUDGE_MODEL = a.judge or a.reader
    EMB_MODEL = a.embedder
    tag = a.out or f"tgrag_ectqa_{READER_MODEL.replace('/', '-')}_{_emb_tag()}.json"
    OUT = REPO / "games_bench" / "data" / tag
    ckpt = CACHE / f"partial_{tag.replace('.json', '').replace('/', '-')}.json"   # per-run (modes/out) checkpoint
    print(f"reader={READER_MODEL} judge={JUDGE_MODEL} embedder={EMB_MODEL} modes={modes} -> {OUT.name}", flush=True)

    chunks = build_chunks()
    M = embed_chunks(chunks)
    chunks_hdr = Mhdr = None
    if "vtext" in modes:                                    # realistic text-only retriever (no metadata filter)
        chunks_hdr = build_chunks_hdr()
        Mhdr = embed_chunks(chunks_hdr, tag=f"{_emb_tag()}_hdr")
    qs = [json.loads(l) for l in open(QUESTIONS)]
    if a.limit:
        qs = qs[:a.limit]

    # THREE-WAY: build/load TG-RAG's ACTUAL graph so naive/vaware/tgrag share one judge, reader, embedder.
    tr = tgrag_g = None
    if "tgrag" in modes:
        # give TG-RAG's graph the SAME embedder as naive/vaware (fair head-to-head). Must be set
        # before importing tr (it reads TGRAG_EMBEDDER at module load to size its EmbeddingFunc).
        if _is_local():
            os.environ["TGRAG_EMBEDDER"] = _LOCAL_EMB[EMB_MODEL]
        import importlib.util as _il
        _sp = _il.spec_from_file_location("tr", str(REPO / "scripts" / "tgrag_run.py"))
        tr = _il.module_from_spec(_sp); _sp.loader.exec_module(tr)
        backend = "deepseek" if READER_MODEL == "deepseek-chat" else "qwen"
        # graph dir keyed by embedder AND backend: an e5-large graph must not reuse the MiniLM store (dim
        # mismatch), and a deepseek-built graph must not collide with a qwen-built one (different extractor).
        _base = f"tgrag_ectqa_graph_{_emb_tag()}_{backend}"
        wd = CACHE / (_base if not a.tgrag_doc_limit else f"{_base}_{a.tgrag_doc_limit}")
        if (wd / "kv_store_text_chunks.json").exists():
            print(f"loading existing TG-RAG graph at {wd.name} (backend={backend})", flush=True)
            tgrag_g = tr.make_graph(wd, backend=backend)
        else:
            docs = _ectqa_docs_for_tgrag(limit=a.tgrag_doc_limit)
            print(f"building TG-RAG graph on {len(docs)} ECT-QA docs (backend={backend}) — one-time...", flush=True)
            tgrag_g = tr.build(wd, docs, backend=backend)
        tr.QUERY_PHASE = True      # query-time embeddings use e5's "query:" prefix (audit fix C4)
        print("TG-RAG graph ready.", flush=True)

    # additional graph-RAG baselines on the SAME ruler (same judge/questions/embedder): hipporag, lightrag.
    # Each driver exposes build(wd, docs)/query(g, q) and reads TGRAG_EMBEDDER for its local embedder.
    gb = {}                                                 # mode -> (driver_module, graph_obj)
    for gm, drv in (("hipporag", "hipporag_run.py"), ("lightrag", "lightrag_run.py")):
        if gm not in modes:
            continue
        if _is_local():
            os.environ["TGRAG_EMBEDDER"] = _LOCAL_EMB[EMB_MODEL]
        import importlib.util as _il
        _sp = _il.spec_from_file_location(gm, str(REPO / "scripts" / drv))
        mod = _il.module_from_spec(_sp); _sp.loader.exec_module(mod)
        wd = CACHE / f"{gm}_ectqa_graph_{_emb_tag()}"
        built = (wd / "kv_store_text_chunks.json").exists() or (wd / "openie_results_ner.json").exists() \
            or any(wd.glob("*.json")) if wd.exists() else False
        docs = _ectqa_docs_for_tgrag(limit=a.tgrag_doc_limit)
        print(f"{gm}: {'loading' if built else 'building'} index on {len(docs)} docs...", flush=True)
        g = mod.build(wd, docs, fresh=not built)
        gb[gm] = (mod, g)
        print(f"{gm} index ready.", flush=True)

    agg = {m: {"correct": [], "refusal": [], "incorrect": []} for m in modes}
    rows = []
    start = 0
    if ckpt.exists():                                       # RESUME from checkpoint (continue an interrupted run)
        rows = json.loads(ckpt.read_text()).get("rows", [])
        for r in rows:
            for m in modes:
                if m in r:
                    agg[m]["correct"].append(r[m]["correct"])
                    agg[m]["refusal"].append(r[m].get("refusal", 0.0))
                    agg[m]["incorrect"].append(r[m].get("incorrect", 0.0))
        start = len(rows)
        print(f"resuming from checkpoint: {start}/{len(qs)} already done", flush=True)

    for qi, q in enumerate(qs):
        if qi < start:                                      # skip already-scored questions
            continue
        query, gold = q["question"], q["answer"]
        qvec = embed_query(query)
        keep = {"naive": None}
        if "vaware" in modes:
            kv, route_js = vaware_keep(query, chunks, None)
            keep["vaware"] = kv
            rec_route = {"route": route_js, "n_kept": (len(kv) if kv is not None else None),
                         "fallback_unfiltered": kv is None}
        rec = {"q": query, "gold": gold, "qtype": q.get("question_type")}
        if "vaware" in modes:
            rec["vaware_routing"] = rec_route
        for m in modes:
            if m == "tgrag":                                # TG-RAG's actual full pipeline (temporal graph -> its generator)
                try:
                    _res = tr.query(tgrag_g, query, mode="local")
                    # local mode returns (response, retrieval_details) — judge the
                    # RESPONSE only (supervisor review MW1: str() of the tuple fed
                    # the serialized trace to the judge for all 656 questions)
                    ans = str(_res[0] if isinstance(_res, tuple) else _res)
                except Exception as e:
                    print(f"  tgrag query err: {type(e).__name__} {str(e)[:70]}"); continue
                n_ctx = -1
            elif m in gb:                                    # hipporag / lightrag — their own pipeline, shared judge
                try:
                    ans = str(gb[m][0].query(gb[m][1], query))
                except Exception as e:
                    print(f"  {m} query err: {type(e).__name__} {str(e)[:70]}"); continue
                n_ctx = -1
            elif m == "vtext":                              # realistic TEXT-ONLY: header-in-chunk, plain retrieval, NO filter
                ps = retrieve(qvec, chunks_hdr, Mhdr, None)
                ans = _gen(READER_MODEL, READER_SYS.format(content="\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(ps)) or "(none)"),
                           query, max_tokens=320)
                n_ctx = len(ps)
            else:                                           # flat retrieval (naive/vaware) -> shared reader
                ps = retrieve(qvec, chunks, M, keep.get(m))
                ans = _gen(READER_MODEL, READER_SYS.format(content="\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(ps)) or "(none)"),
                           query, max_tokens=320)
                n_ctx = len(ps)
            sc = judge(query, gold, ans)                    # SAME judge for all modes -> one ruler
            if sc is None:
                continue
            agg[m]["correct"].append(sc[0]); agg[m]["refusal"].append(sc[1]); agg[m]["incorrect"].append(sc[2])
            import hashlib as _hl
            rec[m] = {"n_ctx": n_ctx, "correct": round(sc[0], 3), "refusal": round(sc[1], 3), "incorrect": round(sc[2], 3),
                      "ans": str(ans),          # COMPLETE canonical answer (supervisor MW1: no truncation;
                                                # the judge and any re-judge must see identical bytes)
                      "ans_sha256": _hl.sha256(str(ans).encode()).hexdigest()}
        rows.append(rec)
        if (qi + 1) % 20 == 0:
            line = "  ".join(f"{m}: C={np.mean(agg[m]['correct']):.3f}" for m in modes if agg[m]["correct"])
            print(f"[{qi+1}/{len(qs)}] {line}", flush=True)
        if (qi + 1) % 50 == 0:                              # checkpoint (long run safety)
            ckpt.write_text(json.dumps({"done": qi + 1, "rows": rows}))

    res = {"benchmark": "ECT-QA local_base", "n": len(qs), "reader": READER_MODEL, "embedder": EMB_MODEL,
           "reference": {"NaiveRAG": 0.385, "TG-RAG": 0.599, "source": "Han et al. 2025 Table III"},
           "results": {m: {"correct": round(float(np.mean(agg[m]["correct"])), 3),
                           "refusal": round(float(np.mean(agg[m]["refusal"])), 3),
                           "incorrect": round(float(np.mean(agg[m]["incorrect"])), 3),
                           "n": len(agg[m]["correct"])} for m in modes if agg[m]["correct"]}}
    OUT.write_text(json.dumps({**res, "rows": rows}, indent=2))
    print("\n=== ECT-QA (local_base) — Correct / Refusal / Incorrect ===")
    print(f"{'system':<26}{'Correct':>9}{'Refusal':>9}{'Incorrect':>11}{'n':>6}")
    for m in modes:
        if m in res["results"]:
            r = res["results"][m]
            print(f"{m:<26}{r['correct']:>9}{r['refusal']:>9}{r['incorrect']:>11}{r['n']:>6}")
    print(f"{'(their NaiveRAG)':<26}{0.385:>9}")
    print(f"{'(their TG-RAG graph)':<26}{0.599:>9}")
    print(f"\nwrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
