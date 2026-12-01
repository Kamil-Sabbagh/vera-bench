#!/usr/bin/env python3
"""Graph + hard temporal filter on ECT-QA: the 2x2 factorial reviewers R1/R3/R4 asked for.

                     no scope            same hard scope
  flat (cosine)      flat                flat+filter      (= naive / vaware)
  graph (HippoRAG 2) graph               graph+filter     (graph = hipporag-ro; graph+filter is NEW)

Every cell shares: the reader, READER_SYS prompt, 12K cl100k budget, max_tokens=320, the judge, and
the e5-large embedder. Both filtered cells use the SAME per-question scope: the routes stored by the
paper's vaware run (tgrag_ectqa_vaware_telemetry.json), so no router call is made here and the
scope cannot differ between the flat and graph rows. Only the ranking inside the scope differs
(cosine vs HippoRAG's fact-rerank + PPR).

All four cells are (re)run under ONE reader revision, because the provider's `deepseek-chat` alias
no longer serves the model the paper's stored rows were read with.

Keys come from environment variables only (--key-env names the variable).

  python -u scripts/ectqa_graph_filter.py --stats-only --limit 8        # no reader/judge calls
  python -u scripts/ectqa_graph_filter.py --limit 20 --tag smoke        # small paid smoke
  python -u scripts/ectqa_graph_filter.py --tag deepseek                # full 656
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# "titled" flat cells prepend the same "<company> — <year> <Q> earnings call" line that every HippoRAG
# passage carries, so the graph cells and their flat counterparts differ in RANKING only.
ARMS = ["flat", "flat+filter", "flat-titled", "flat-titled+filter", "graph", "graph+filter"]
TITLE = re.compile(r"^(.*?) — (20\d\d) (Q[1-4]) earnings call")


def _load(name):
    sp = importlib.util.spec_from_file_location(name, str(REPO / "scripts" / f"{name}.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def scope_ok(route, company, year, quarter, norm):
    """Same predicate as tgrag_ectqa_eval.vaware_keep, applied to one (company, year, quarter)."""
    comps = [norm(c) for c in route.get("companies", []) if c]
    times = {(str(y), str(q).lower()) for y, q in route.get("times", []) if y}
    cn = norm(company)
    return ((not comps) or any(x and (x in cn or cn in x) for x in comps)) and \
           ((not times) or ((str(year), str(quarter).lower()) in times))


def route_is_scoped(route):
    return bool(route) and bool(route.get("companies") or route.get("times"))


def demo():
    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    r = {"companies": ["Crocs"], "times": [["2020", "q1"]]}
    assert scope_ok(r, "Crocs, Inc.", "2020", "Q1", norm)
    assert not scope_ok(r, "Crocs, Inc.", "2021", "q1", norm)
    assert not scope_ok(r, "Nomura Holdings", "2020", "q1", norm)
    assert scope_ok({"companies": [], "times": [["2020", "q1"]]}, "Anyone", 2020, "q1", norm)
    assert TITLE.match("Crocs, Inc. — 2020 Q1 earnings call\nbody").groups() == ("Crocs, Inc.", "2020", "Q1")
    assert not route_is_scoped({"companies": [], "times": []}) and not route_is_scoped(None)
    print("demo ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="deepseek")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--stats-only", action="store_true", help="retrieval + scope statistics, no reader/judge")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()

    ee = _load("tgrag_ectqa_eval")
    ro = _load("ectqa_retrieval_only")            # pack_passages (12K budget packing), reused verbatim
    ee.EMB_MODEL = "e5-large"
    os.environ["TGRAG_EMBEDDER"] = ee._LOCAL_EMB["e5-large"]

    served = set()
    if not a.stats_only:
        key = os.environ.get(a.key_env)
        if not key:
            sys.exit(f"{a.key_env} is not set in the environment")
        from openai import OpenAI
        cli = OpenAI(api_key=key, base_url=a.base_url)

        def gen(model, system, user, max_tokens=400):   # replaces ee._gen: reader AND judge use this client
            for i in range(5):
                try:
                    r = cli.chat.completions.create(
                        model=a.model, temperature=0.0, max_tokens=max_tokens, timeout=120,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                    served.add(r.model)
                    return (r.choices[0].message.content or "").strip()
                except Exception as e:
                    if i == 4:
                        return f"(err {type(e).__name__})"
                    time.sleep(3 * 2 ** i)
        ee._gen = gen

    routes = {r["q"]: r["vaware_routing"] for r in
              json.loads((REPO / "games_bench/data/tgrag_ectqa_vaware_telemetry.json").read_text())["rows"]}
    chunks = ee.build_chunks()
    M = ee.embed_chunks(chunks)
    wd_h = ee.CACHE / "hipporag_ectqa_graph_e5-large"
    if not wd_h.exists():
        sys.exit(f"graph store missing: {wd_h}")
    hp = _load("hipporag_run")
    h = hp.build(wd_h, ee._ectqa_docs_for_tgrag(), fresh=False)
    n_pass = 10 ** 6                              # retrieve() slices, so this means 'rank every passage'
    print(f"HippoRAG store loaded; flat index: {len(chunks)} chunks", flush=True)

    qs = [json.loads(l) for l in open(ee.QUESTIONS)]
    if a.limit:
        qs = qs[:a.limit]
    out = REPO / "games_bench" / "data" / f"ectqa_graph_filter_{a.tag}.json"
    ckpt = ee.CACHE / f"partial_ectqa_graph_filter_{a.tag}.json"
    rows = json.loads(ckpt.read_text())["rows"] if (ckpt.exists() and not a.stats_only) else []
    if rows:
        print(f"resuming: {len(rows)}/{len(qs)}", flush=True)

    for qi, q in enumerate(qs):
        if qi < len(rows):
            continue
        query, gold = q["question"], q["answer"]
        rt = routes[query]
        route = rt["route"] if (not rt["fallback_unfiltered"] and route_is_scoped(rt["route"])) else None

        qvec = ee.embed_query(query)
        keep = None if route is None else {i for i, c in enumerate(chunks)
                                           if scope_ok(route, c["company"], c["year"], c["quarter"], ee._norm)}
        ranked = list(h.retrieve(queries=[query], num_to_retrieve=n_pass)[0].docs)   # full graph ranking
        in_scope = ranked if route is None else [
            p for p in ranked if (m := TITLE.match(p)) and scope_ok(route, *m.groups(), ee._norm)]
        order = [int(j) for j in (-(M @ qvec)).argsort()]            # cosine ranking over all chunks
        titled = lambda idx: [f"{chunks[j]['company']} — {chunks[j]['year']} {chunks[j]['quarter'].upper()} earnings call\n{chunks[j]['text']}" for j in idx]
        ctx = {
            "flat": ee.retrieve(qvec, chunks, M, None),
            "flat+filter": ee.retrieve(qvec, chunks, M, keep),
            "flat-titled": titled(order[:60]),
            "flat-titled+filter": titled(order if keep is None else [j for j in order if j in keep]),
            "graph": ranked[:60],                                  # identical to hipporag-ro
            "graph+filter": in_scope,
        }
        rec = {"q": query, "gold": gold, "qtype": q.get("question_type"),
               "scoped": route is not None, "n_flat_in_scope": None if keep is None else len(keep),
               "n_graph_in_scope": len(in_scope), "graph_top60_in_scope": sum(p in set(in_scope) for p in ranked[:60])}
        def run_arm(arm):
                if arm in ("flat", "flat+filter"):
                    content = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(ctx[arm]))
                    ntok = len(ee.ENC.encode(content))
                else:
                    content, ntok = ro.pack_passages(ctx[arm])
                rec[arm] = {"n_ctx_tokens": ntok}
                if a.stats_only:
                    return
                ans = ee._gen(None, ee.READER_SYS.format(content=content or "(none)"), query, max_tokens=320)
                sc = ee.judge(query, gold, ans)
                if sc is None:
                    return
                rec[arm].update(correct=round(sc[0], 3), refusal=round(sc[1], 3), incorrect=round(sc[2], 3),
                                ans=str(ans), ans_sha256=hashlib.sha256(str(ans).encode()).hexdigest())
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(ARMS)) as ex:
            list(ex.map(run_arm, ARMS))
        rows.append(rec)
        if a.stats_only:
            print(f"[{qi+1}] scoped={rec['scoped']} flat_in_scope={rec['n_flat_in_scope']} "
                  f"graph_in_scope={rec['n_graph_in_scope']} top60_in_scope={rec['graph_top60_in_scope']} "
                  f"tokens={ {k: rec[k]['n_ctx_tokens'] for k in ARMS} }", flush=True)
            continue
        if (qi + 1) % 10 == 0:
            print(f"[{qi+1}/{len(qs)}] " + "  ".join(
                f"{k}={sum(r[k]['correct'] for r in rows if 'correct' in r[k]) / max(1, sum('correct' in r[k] for r in rows)):.3f}"
                for k in ARMS), flush=True)
        if (qi + 1) % 25 == 0:
            ckpt.write_text(json.dumps({"rows": rows}))

    if a.stats_only:
        return
    res = {k: {"correct": round(sum(r[k]["correct"] for r in rows if "correct" in r[k]) /
                                max(1, sum("correct" in r[k] for r in rows)), 3),
               "n": sum("correct" in r[k] for r in rows)} for k in ARMS}
    out.write_text(json.dumps({
        "benchmark": "ECT-QA local_base — flat/graph x no-scope/hard-scope factorial (shared reader/prompt/12K/judge)",
        "n": len(qs), "requested_model": a.model, "served_models": sorted(served), "base_url": a.base_url,
        "embedder": "e5-large", "budget_tokens": ee.NAIVE_BUDGET, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_source": "stored vaware routes (tgrag_ectqa_vaware_telemetry.json); no router call in this run",
        "results": res, "rows": rows}, indent=1))
    print("\n" + "\n".join(f"{k:14s} correct={v['correct']:.3f} n={v['n']}" for k, v in res.items()))
    print(f"served by: {sorted(served)}\nwrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
