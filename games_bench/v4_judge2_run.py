import json, collections, sys
sys.path.insert(0, ".")
from games_bench.v3_rag import _JUDGE_SYS
from games_bench.v4_validation import _row_accepts
from games_bench.v4_score2 import ok2
from openai import OpenAI
from dotenv import dotenv_values
env=dotenv_values(".env"); cli=OpenAI(api_key=env["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
rows=json.load(open("games_bench/data/v4_eval.json"))["rows"]
accepts=_row_accepts(); seen=collections.Counter()
stat=collections.defaultdict(lambda:[0,0,0,0])
for i,r in enumerate(rows):
    idx=seen[r["game"]]; seen[r["game"]]+=1
    qp,acc=accepts[r["game"]][idx]
    for s in ("ours","fair"):
        det=ok2(r.get(f"{s}_ans",""),acc)
        if det is None: continue
        try:
            resp=cli.chat.completions.create(model="deepseek-chat",max_tokens=8,temperature=0.0,timeout=60,
                messages=[{"role":"system","content":_JUDGE_SYS},
                          {"role":"user","content":f"QUESTION: {r['query']}\n\nGOLD ANSWER: {r['gold']}\n\nCANDIDATE ANSWER: {r.get(f'{s}_ans','')}\n\nIs the CANDIDATE correct? Answer YES or NO."}])
            j=(resp.choices[0].message.content or "").strip().upper().startswith("YES")
        except Exception:
            continue
        st=stat[r["category"]]; st[0]+=1; st[1]+=int(j); st[2]+=int(det); st[3]+=int(j and not det)
    if i%50==0: print(f"row {i}/{len(rows)}", flush=True)
tot=[sum(v[k] for v in stat.values()) for k in range(4)]
print("JUDGE-2 (deepseek) replication:")
for c,v in sorted(stat.items()): print(f"  {c:<22} n={v[0]} judge2+={v[1]} cont+={v[2]} fp={v[3]}")
print(f"OVERALL n={tot[0]} judge2+={tot[1]} cont+={tot[2]} judge2FP={tot[3]} ({100*tot[3]/max(tot[1],1):.1f}% of judge2 positives)")
json.dump({"by_category":dict(stat),"overall":tot}, open("games_bench/data/v4_judge2.json","w"), indent=2)
