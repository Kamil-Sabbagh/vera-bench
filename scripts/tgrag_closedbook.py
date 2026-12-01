#!/usr/bin/env python3
"""ECT-QA closed-book contamination floor: answer all 656 local_base questions with NO context.

The corpus (Motley Fool earnings-call transcripts, 2020-2024) is public, so a reader may answer from
pretraining memory. This measures that floor with the SAME reader and judge as the retrieval runs, so
retrieval deltas can be read against it (audit finding M8). Contrast: VERA-Bench's invented corpora
have a measured closed-book floor of ~0%.

Run:  python scripts/tgrag_closedbook.py --reader deepseek-chat
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import importlib.util as _il

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_sp = _il.spec_from_file_location("h", str(REPO / "scripts" / "tgrag_ectqa_eval.py"))
h = _il.module_from_spec(_sp); _sp.loader.exec_module(h)

CLOSED_SYS = ("Answer the user's question about company earnings calls from your own knowledge. "
              "Be specific with figures when you know them. If you do not know, say 'unanswerable'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", default="deepseek-chat")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    h.READER_MODEL = a.reader; h.JUDGE_MODEL = a.reader
    out = REPO / "games_bench" / "data" / f"tgrag_ectqa_closedbook_{a.reader.replace('/', '-')}.json"
    ckpt = out.with_suffix(".ckpt.json")

    qs = [json.loads(l) for l in open(h.QUESTIONS)]
    if a.limit:
        qs = qs[:a.limit]
    rows = json.loads(ckpt.read_text())["rows"] if ckpt.exists() else []
    for qi, q in enumerate(qs):
        if qi < len(rows):
            continue
        ans = h._gen(a.reader, CLOSED_SYS, q["question"], max_tokens=320)
        sc = h.judge(q["question"], q["answer"], ans)
        rows.append({"q": q["question"], "gold": q["answer"], "qtype": q.get("question_type"),
                     "closedbook": (None if sc is None else
                                    {"correct": round(sc[0], 3), "refusal": round(sc[1], 3),
                                     "incorrect": round(sc[2], 3), "ans": str(ans)[:600]})})
        if (qi + 1) % 20 == 0:
            done = [r["closedbook"] for r in rows if r["closedbook"]]
            c = sum(d["correct"] for d in done) / max(len(done), 1)
            print(f"[{qi+1}/{len(qs)}] closed-book C={c:.3f}", flush=True)
        if (qi + 1) % 50 == 0:
            ckpt.write_text(json.dumps({"rows": rows}))

    done = [r["closedbook"] for r in rows if r["closedbook"]]
    res = {"benchmark": "ECT-QA local_base CLOSED-BOOK", "reader": a.reader, "n": len(done),
           "results": {"closedbook": {
               "correct": round(sum(d["correct"] for d in done) / max(len(done), 1), 3),
               "refusal": round(sum(d["refusal"] for d in done) / max(len(done), 1), 3),
               "incorrect": round(sum(d["incorrect"] for d in done) / max(len(done), 1), 3),
               "n": len(done)}},
           "rows": rows}
    out.write_text(json.dumps(res, indent=2))
    ckpt.unlink(missing_ok=True)
    print(f"\nclosed-book floor: {res['results']['closedbook']}")
    print(f"wrote {out.name}")


if __name__ == "__main__":
    raise SystemExit(main())
