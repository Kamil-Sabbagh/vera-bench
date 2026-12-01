#!/usr/bin/env python3
"""Evaluate version-aware routing on the Python-stdlib versioned corpus (2nd benchmark).

Generalization test for the VersionQA finding. Embedder=te3-small, answerer=DeepSeek-V3.
Scoring is mostly DETERMINISTIC (no LLM judge): available→yes/no match, added/deprecated→
gold version string present; only 'changed' uses the GPT-4o judge. Compares flat (version-blind)
vs routed (scope retrieval to the named module+version) — the same contrast as VersionQA.

Usage: .venv/bin/python3 scripts/pyver_eval.py [--n N] [--kinds available added deprecated changed]
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
_EXT_ROOT = Path(os.environ.get("SAT_BENCH_EXT_ROOT", str(Path(__file__).resolve().parent.parent / "external_benchmarks/sat-benchmarks")))
EXT = _EXT_ROOT / "datasets/pyver"
EMB = _EXT_ROOT / "embeddings"
JUDGE_MODEL = "gpt-4o"

def _key():
    from dotenv import dotenv_values
    v = dotenv_values(REPO / ".env")
    return v.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") or (open(REPO/"openai_key").read().strip() if (REPO/"openai_key").exists() else None), v.get("DEEPSEEK_API_KEY")

OK, DK = _key()
from openai import OpenAI
_oa = OpenAI(api_key=OK)
_ds = OpenAI(api_key=DK, base_url="https://api.deepseek.com")

def embed(texts):
    out = []
    for i in range(0, len(texts), 256):
        b = [t.replace("\n", " ")[:8000] for t in texts[i:i+256]]
        r = _oa.embeddings.create(model="text-embedding-3-small", input=b); out += [d.embedding for d in r.data]
    a = np.asarray(out, np.float32); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12); return a

def answer(q, ctx):
    r = _ds.chat.completions.create(model="deepseek-chat", max_tokens=200, temperature=0,
        messages=[{"role":"system","content":"Answer using ONLY the provided context about a specific Python version. If the feature is not in the context, it is not available in that version."},
                  {"role":"user","content":f"CONTEXT:\n{ctx[:7000]}\n\nQUESTION: {q}\nANSWER:"}])
    return r.choices[0].message.content or ""

_jc_p = EXT / "_judge_cache.json"; _jc = json.loads(_jc_p.read_text()) if _jc_p.exists() else {}
def judge_changed(q, gold, ans):
    h = hashlib.sha1((q+gold+ans).encode()).hexdigest()
    if h in _jc: return _jc[h]
    r = _oa.chat.completions.create(model=JUDGE_MODEL, max_tokens=2, temperature=0,
        messages=[{"role":"user","content":f"QUESTION: {q}\nREFERENCE (the actual change): {gold}\nCANDIDATE: {ans}\nDoes the candidate convey the same change as the reference? Reply 1 or 0."}])
    s = 1 if r.choices[0].message.content.strip().startswith("1") else 0
    _jc[h]=s; _jc_p.write_text(json.dumps(_jc)); return s

def score(q, ans):
    a = ans.lower()
    if q["kind"] == "available":
        # first yes/no token
        m = re.search(r"\b(yes|no)\b", a)
        pred = m.group(1) if m else ("no" if "not available" in a or "not present" in a else "")
        return int(pred == q["gold_short"].lower())
    if q["kind"] in ("added", "deprecated"):
        gv = q["version"]
        # correct iff the gold version appears AND no other 3.x version is asserted instead
        others = [v for v in ["3.8","3.9","3.10","3.11","3.12","3.13"] if v != gv]
        return int(gv in ans and not any(o in ans for o in others if o != gv))
    return judge_changed(q["q"], q["gold"], ans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="cap questions (0=all)")
    ap.add_argument("--kinds", nargs="+", default=["available","added","deprecated","changed"])
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    corpus = json.loads((EXT/"corpus.json").read_text())
    qs = [q for q in json.loads((EXT/"questions.json").read_text()) if q["kind"] in args.kinds]
    if args.n: qs = qs[:args.n]
    ctext = [f"[{c['module']} {c['version']}] {c['anchor']}\n{c['text']}" for c in corpus]
    c_mod = np.array([c["module"] for c in corpus]); c_ver = np.array([c["version"] for c in corpus])

    ec = EMB / "pyver_te3small.npy"
    E = np.load(ec) if ec.exists() else None
    if E is None or len(E) != len(corpus):
        print(f"embedding {len(corpus)} sections (te3-small)…", flush=True); E = embed(ctext); np.save(ec, E)
    Q = embed([q["q"] for q in qs])
    print(f"{len(qs)} questions, {len(corpus)} sections", flush=True)

    res = {"flat": defaultdict(list), "routed": defaultdict(list)}
    for qi, q in enumerate(qs):
        qv = Q[qi]
        for mode in ("flat", "routed"):
            if mode == "flat":
                cand = np.arange(len(corpus))
            else:
                cand = np.where((c_mod == q["module"]) & (c_ver == q["version"]))[0]
                if len(cand) == 0: cand = np.where(c_mod == q["module"])[0]
            top = cand[np.argsort(-(E[cand] @ qv))[:args.k]]
            ctx = "\n\n".join(ctext[int(i)][:1200] for i in top)
            res[mode][q["kind"]].append(score(q, answer(q["q"], ctx)))
        if (qi+1) % 25 == 0: print(f"  {qi+1}/{len(qs)}", flush=True)

    kinds = args.kinds + ["OVERALL"]
    def acc(mode, k):
        v = res[mode][k] if k!="OVERALL" else [x for kk in res[mode] for x in res[mode][kk]]
        return 100*sum(v)/len(v) if v else float("nan")
    print("\n" + "="*60)
    print("Python-stdlib versioned benchmark — flat vs version-routed (te3-small, DeepSeek-V3)")
    print("="*60)
    print(f"{'kind':<14}{'n':>4}{'flat':>9}{'routed':>9}{'Δ':>7}")
    for k in kinds:
        n = len(res['routed'].get(k, [])) if k!="OVERALL" else sum(len(x) for x in res['routed'].values())
        print(f"{k:<14}{n:>4}{acc('flat',k):>9.1f}{acc('routed',k):>9.1f}{acc('routed',k)-acc('flat',k):>+7.1f}")
    # dump for CI
    dump = [{"category": q["kind"], "q": q["q"],
             "systems": {"ours-flat": {"score": res["flat"][q["kind"]][i] if i < len(res["flat"][q["kind"]]) else 0},
                         "ours-routed": {"score": res["routed"][q["kind"]][i] if i < len(res["routed"][q["kind"]]) else 0}}}
            for q in []]  # (CI uses per-kind lists below)
    out = {"flat": {k: res["flat"][k] for k in res["flat"]}, "routed": {k: res["routed"][k] for k in res["routed"]}}
    (EXT/"results.json").write_text(json.dumps(out))
    print("\nNote: available/added/deprecated scored deterministically (no LLM judge); 'changed' via GPT-4o.")
    print(f"saved → {EXT}/results.json")

if __name__ == "__main__":
    raise SystemExit(main())
