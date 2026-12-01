#!/usr/bin/env python3
"""LegalSearch-R1 / LAR — second version-selection benchmark (Chinese legal, cross-domain).

Task (Legal Article Recitation): given a law + article + DATE, recite the article text as in
effect at that date. Gold = the version's exact text; metric = char-level ROUGE-L. This is a
near-pure version-SELECTION retrieval test, and it has a STRONG incumbent to compare against
(their RL agent: 96.73 LAR ROUGE-L; DeepSeek-V3 baseline 63.30) — not just flat.

We compare, under one setup (embedder=te3-small, answerer=deepseek-chat):
  - closed-book (no retrieval)         ~ tests parametric recall
  - ours-flat   (version-blind top-k)  ~ retrieves any version
  - ours-routed (date-scoped top-k)    ~ scope to versions valid at the query date
Corpus: law_chunks.jsonl (13,267 article-version chunks with valid_from/valid_to).

Usage: .venv/bin/python3 scripts/legalsearch_eval.py [--n N] [--train-extra K]
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# external-benchmark data root comes from the environment (release hygiene: no
# machine-specific paths in code); the script errors clearly if sources are absent.
_EXT = Path(os.environ.get("SAT_BENCH_EXT_ROOT", str(REPO / "external_benchmarks/sat-benchmarks")))
LS = _EXT / "datasets/LegalSearch-R1"
EMB = _EXT / "embeddings"
from dotenv import dotenv_values
_v = dotenv_values(REPO / ".env")
OK = _v.get("OPENAI_API_KEY") or (open(REPO/"openai_key").read().strip() if (REPO/"openai_key").exists() else None)
DK = _v.get("DEEPSEEK_API_KEY")
from openai import OpenAI
_oa = OpenAI(api_key=OK); _ds = OpenAI(api_key=DK, base_url="https://api.deepseek.com")

CN = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,"百":100,"零":0}
def cn2int(s):
    if s.isdigit(): return int(s)
    # simple Chinese numeral parse for article numbers (handles up to 千 roughly)
    total, unit, num = 0, 1, 0
    for ch in reversed(s):
        if ch in "零0": continue
        if ch == "十" and num == 0: num = 1
        v = CN.get(ch)
        if v is None: continue
        if v >= 10:
            if v > unit: unit = v;
            total += num * v if num else v; num = 0; unit = v
        else:
            num = v
    total += num
    return total

def parse_date(q):
    y = re.search(r"(\d{4})年", q); m = re.search(r"\d{4}年\s*(\d{1,2})月", q); d = re.search(r"月\s*(\d{1,2})日", q)
    if not y: return None
    return (int(y.group(1)), int(m.group(1)) if m else 7, int(d.group(1)) if d else 1)

def parse_date_str(s):  # "2010.07.01"
    try:
        p = [int(x) for x in s.replace("-", ".").split(".")]; return (p[0], p[1] if len(p)>1 else 1, p[2] if len(p)>2 else 1)
    except Exception:
        return None

def rouge_l(pred, gold):
    # char-level LCS F1 (standard for Chinese)
    a, b = pred, gold
    if not a or not b: return 0.0
    la, lb = len(a), len(b)
    dp = [0]*(lb+1)
    for i in range(1, la+1):
        prev = 0
        for j in range(1, lb+1):
            tmp = dp[j]
            dp[j] = prev+1 if a[i-1]==b[j-1] else max(dp[j], dp[j-1])
            prev = tmp
    lcs = dp[lb]
    if lcs == 0: return 0.0
    p, r = lcs/la, lcs/lb
    return 2*p*r/(p+r)

def embed(texts):
    out=[]
    for i in range(0,len(texts),256):
        bb=[t.replace("\n"," ")[:8000] for t in texts[i:i+256]]
        out += [d.embedding for d in _oa.embeddings.create(model="text-embedding-3-small", input=bb).data]
        if i % 2560 == 0: print(f"  emb {i}/{len(texts)}", flush=True)
    a=np.asarray(out,np.float32); a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12); return a

def recite(task_prompt, question, ctx):
    if ctx is None:
        prompt=f"{task_prompt}\n\n{question}"
    else:
        prompt=f"参考资料:\n{ctx[:6000]}\n\n{task_prompt}\n\n{question}"
    try:
        r=_ds.chat.completions.create(model="deepseek-chat",max_tokens=400,temperature=0,
            messages=[{"role":"user","content":prompt}])
        out=r.choices[0].message.content or ""
    except Exception as e:
        return ""
    m=re.search(r"<answer>(.*?)</answer>", out, re.S)
    return (m.group(1).strip() if m else out.strip())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=0); ap.add_argument("--train-extra",type=int,default=0); ap.add_argument("--k",type=int,default=5)
    args=ap.parse_args()
    chunks=[json.loads(l) for l in open(LS/"user/tools/rag_agent/processed/chunks/law_chunks.jsonl")]
    ctext=[f"{c['path']}\n{c['text']}" for c in chunks]
    cfrom=[parse_date_str(c.get("valid_from","")) for c in chunks]; cto=[parse_date_str(c.get("valid_to","")) for c in chunks]
    ev=[r for r in (json.loads(l) for l in open(LS/"data/legalsearch_evaluation.jsonl")) if r.get("type")=="lar"]
    if args.train_extra:
        ev += [r for r in (json.loads(l) for l in open(LS/"data/legalsearch_training.jsonl")) if r.get("type")=="lar"][:args.train_extra]
    if args.n: ev=ev[:args.n]
    print(f"corpus={len(chunks)} chunks, LAR queries={len(ev)}", flush=True)

    ec=EMB/"legalsearch_te3small.npy"
    E=np.load(ec) if ec.exists() else None
    if E is None or len(E)!=len(chunks):
        print("embedding corpus…",flush=True); E=embed(ctext); np.save(ec,E)
    Q=embed([r["question"] for r in ev])

    import datetime
    def le(a,b):  # a<=b for (y,m,d) tuples, None-safe
        return (a is not None and b is not None and a<=b)
    art_no=[c.get("article_no") for c in chunks]; paths=[c["path"] for c in chunks]
    titles=[c.get("title") or "" for c in chunks]  # article marginal-title (罪名); gold often prefixes 【title】
    def artxt(i):  # verbatim article text WITH its 【marginal-title】 (matches the gold's format)
        t = chunks[i]["text"]; tt = titles[i]
        return f"【{tt}】{t}" if (tt and not t.lstrip().startswith("【")) else t
    res={"closed":[], "flat":[], "routed":[], "exact":[]}
    n_exact_hit=0
    for qi,r in enumerate(ev):
        gold=r["answer"]; tp=r["task_prompt"]; qn=r["question"]; qv=Q[qi]
        qd=parse_date(qn)
        # closed-book
        res["closed"].append(rouge_l(recite(tp,qn,None), gold))
        # flat
        top=np.argsort(-(E@qv))[:args.k]
        res["flat"].append(rouge_l(recite(tp,qn,"\n\n".join(ctext[int(i)][:1500] for i in top)), gold))
        # routed: scope to chunks valid at qd (cosine within)
        if qd:
            mask=np.array([le(cfrom[i],qd) and le(qd,cto[i]) for i in range(len(chunks))])
            cand=np.where(mask)[0]
        else:
            cand=np.arange(len(chunks))
        if len(cand)==0: cand=np.arange(len(chunks))
        topr=cand[np.argsort(-(E[cand]@qv))[:args.k]]
        res["routed"].append(rouge_l(recite(tp,qn,"\n\n".join(ctext[int(i)][:1500] for i in topr)), gold))
        # EXACT structured: parse (law, article, date) -> exact chunk (like VersionRAG/RL-agent), else fall back to routed
        law=re.search(r"《(.+?)》", qn); artm=re.search(r"(第[一二三四五六七八九十百零0-9]+条(?:之[一二三四五六七八九十]+)?)", qn)  # incl. 之一 sub-articles
        exact=[]
        if law and artm and qd:
            ln=law.group(1); an=artm.group(1)
            exact=[i for i in range(len(chunks)) if art_no[i]==an and ln in paths[i] and le(cfrom[i],qd) and le(qd,cto[i])]
        if exact:
            n_exact_hit+=1
            ectx="\n\n".join(artxt(int(i))[:1500] for i in exact[:3])  # title-prefixed verbatim article(s)
        else:
            ectx="\n\n".join(ctext[int(i)][:1500] for i in topr[:args.k])
        res["exact"].append(rouge_l(recite(tp,qn,ectx), gold))
        if (qi+1)%20==0: print(f"  {qi+1}/{len(ev)}  (exact-hit so far {n_exact_hit})",flush=True)

    print("\n"+"="*56)
    print("LegalSearch-R1 / LAR — char ROUGE-L (te3-small, deepseek-chat)")
    print("="*56)
    for k in ("closed","flat","routed","exact"):
        v=res[k]; print(f"  {k:<8} ROUGE-L = {100*np.mean(v):.1f}  (n={len(v)})")
    print(f"  exact-lookup hit rate: {n_exact_hit}/{len(ev)}")
    print(f"  Δ exact-closed = {100*(np.mean(res['exact'])-np.mean(res['closed'])):+.1f}")
    print("\nPublished LAR (their setup): LegalSearch-R1 (RL agent) 96.7 · DeepSeek-V3 63.3")
    (LS/"lar_results.json").write_text(json.dumps(res))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
