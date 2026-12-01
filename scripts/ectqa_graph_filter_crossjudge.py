#!/usr/bin/env python3
"""Independent re-judging of the graph + filter factorial (ectqa_graph_filter.py).

Re-scores the STORED answers of every factorial cell with a second judge under the same fact-level
rubric (tgrag_ectqa_eval.JUDGE_SYS / judge()). No answer is regenerated, so the only thing that
changes is the judge. Reports per-cell accuracy under each judge, agreement, Cohen's kappa, and the
paired factorial contrasts with bootstrap 95% CIs under the new judge.

Key comes from the environment only (--key-env).

  python -u scripts/ectqa_graph_filter_crossjudge.py --limit 20     # small paid test
  python -u scripts/ectqa_graph_filter_crossjudge.py                # all cells, all questions
  python scripts/ectqa_graph_filter_crossjudge.py --demo
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARMS = ["flat", "flat+filter", "flat-titled", "flat-titled+filter", "graph", "graph+filter"]
CONTRASTS = [("scope | flat", "flat-titled+filter", "flat-titled"), ("scope | graph", "graph+filter", "graph"),
             ("graph | scoped", "graph+filter", "flat-titled+filter"), ("graph | unscoped", "graph", "flat-titled"),
             ("scope | flat (untitled)", "flat+filter", "flat")]


def kappa(pairs):
    """Cohen's kappa on binarized (correct > 0.5) verdicts; pairs = [(orig, new)]."""
    n = len(pairs)
    bo, bn = [o > 0.5 for o, _ in pairs], [x > 0.5 for _, x in pairs]
    agree = sum(a == b for a, b in zip(bo, bn)) / n
    po, pn = sum(bo) / n, sum(bn) / n
    pe = po * pn + (1 - po) * (1 - pn)
    return agree, (agree - pe) / (1 - pe) if pe < 1 else 1.0


def paired_ci(d, B=10000, seed=0):
    rng, n = random.Random(seed), len(d)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, bs[int(.025 * B)], bs[int(.975 * B)]


def demo():
    a, k = kappa([(1, 1), (0, 0), (1, 1), (0, 0)])
    assert a == 1.0 and k == 1.0
    a, k = kappa([(1, 1), (1, 0), (0, 1), (0, 0)])
    assert a == 0.5 and abs(k) < 1e-9
    m, lo, hi = paired_ci([0.1] * 50, B=200)
    assert abs(m - 0.1) < 1e-9 and abs(lo - 0.1) < 1e-9 and abs(hi - 0.1) < 1e-9
    print("demo ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="games_bench/data/ectqa_graph_filter_flash6.json")
    ap.add_argument("--model", default="qwen/qwen3-235b-a22b-2507")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--tag", default="qwen_instruct")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    key = os.environ.get(a.key_env) or sys.exit(f"{a.key_env} is not set in the environment")
    sp = importlib.util.spec_from_file_location("h", str(REPO / "scripts" / "tgrag_ectqa_eval.py"))
    h = importlib.util.module_from_spec(sp); sp.loader.exec_module(h)
    from openai import OpenAI
    cli = OpenAI(api_key=key, base_url=a.base_url)
    served, cost = set(), [0.0]

    def gen(model, system, user, max_tokens=400):      # replaces h._gen: judge() calls this
        for i in range(5):
            try:
                r = cli.chat.completions.create(
                    model=a.model, temperature=0.0, max_tokens=max_tokens, timeout=120,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                served.add(f"{r.model}@{getattr(r, 'provider', '?')}")
                cost[0] += float(getattr(r.usage, "cost", 0) or 0)
                return (r.choices[0].message.content or "").strip()
            except Exception:
                if i == 4:
                    return ""
                time.sleep(3 * 2 ** i)
    h._gen = gen

    rows = json.loads((REPO / a.src).read_text())["rows"]
    if a.limit:
        rows = rows[:a.limit]
    out = REPO / "games_bench" / "data" / f"ectqa_graph_filter_crossjudge_{a.tag}{'_n%d' % a.limit if a.limit else ''}.json"
    ckpt = out.with_suffix(".ckpt.json")
    new = json.loads(ckpt.read_text()) if ckpt.exists() else {}   # "<row index>|<arm>" -> correct or None
    todo = [(i, arm) for i in range(len(rows)) for arm in ARMS
            if "ans" in rows[i][arm] and new.get(f"{i}|{arm}") is None]
    print(f"{len(todo)} judgments to make ({len(new)} cached)", flush=True)

    def one(t):
        i, arm = t
        sc = h.judge(rows[i]["q"], rows[i]["gold"], rows[i][arm]["ans"])
        return t, (None if sc is None else round(sc[0], 3))
    with ThreadPoolExecutor(a.workers) as ex:
        for n, ((i, arm), v) in enumerate(ex.map(one, todo), 1):
            new[f"{i}|{arm}"] = v
            if n % 200 == 0:
                ckpt.write_text(json.dumps(new))
                print(f"  {n}/{len(todo)}  cost so far ${cost[0]:.3f}", flush=True)
    ckpt.write_text(json.dumps(new))

    summary = {}
    for arm in ARMS:
        p = [(rows[i][arm]["correct"], new[f"{i}|{arm}"]) for i in range(len(rows))
             if "correct" in rows[i][arm] and new.get(f"{i}|{arm}") is not None]
        ag, k = kappa(p)
        summary[arm] = {"n": len(p), "orig_judge_mean": round(sum(o for o, _ in p) / len(p), 3),
                        "cross_judge_mean": round(sum(x for _, x in p) / len(p), 3),
                        "binary_agreement": round(ag, 3), "cohen_kappa": round(k, 3)}
    full = [i for i in range(len(rows)) if all(new.get(f"{i}|{arm}") is not None for arm in ARMS)]
    contrasts = {}
    for name, hi_arm, lo_arm in CONTRASTS:
        m, lo, hi = paired_ci([new[f"{i}|{hi_arm}"] - new[f"{i}|{lo_arm}"] for i in full])
        mo, loo, hio = paired_ci([rows[i][hi_arm]["correct"] - rows[i][lo_arm]["correct"] for i in full])
        contrasts[name] = {"n": len(full), "cross_judge": [round(m, 3), round(lo, 3), round(hi, 3)],
                           "orig_judge": [round(mo, 3), round(loo, 3), round(hio, 3)]}
    holes = sum(v is None for v in new.values())
    out.write_text(json.dumps({"judge": a.model, "served": sorted(served), "src": a.src, "cost_usd": round(cost[0], 4),
                               "unparsed_judgments": holes, "summary": summary, "contrasts": contrasts,
                               "verdicts": new}, indent=1))
    for arm, v in summary.items():
        print(f"{arm:20s} orig={v['orig_judge_mean']:.3f} cross={v['cross_judge_mean']:.3f} "
              f"agree={v['binary_agreement']:.3f} kappa={v['cohen_kappa']:.3f} n={v['n']}")
    for name, v in contrasts.items():
        print(f"{name:26s} cross={v['cross_judge']}  orig={v['orig_judge']}  n={v['n']}")
    print(f"served: {sorted(served)}  unparsed: {holes}  cost: ${cost[0]:.3f}\nwrote {out.relative_to(REPO)}")
    if not a.limit and not holes:
        ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
