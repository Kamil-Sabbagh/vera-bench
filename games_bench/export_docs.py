#!/usr/bin/env python3
"""Export human-readable rulebooks (replay+render each game at each version) to markdown,
so the generated 'documents' can be browsed. Also dumps a readable questions+gold file."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from games_bench.core import load_corpus

REPO = Path(__file__).resolve().parent.parent


def gname(corpus, game):
    for o in corpus.log:
        if o.game == game and o.op == "INSERT" and o.kind == "chapter":
            m = re.search(r" in ([^.]+)\.", o.tmpl)
            if m: return m.group(1)
    return game


def export_rulebooks(corpus, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    for game in corpus.games:
        name = gname(corpus, game)
        lines = [f"# {name} — official rulebook (all versions)\n"]
        for v in range(corpus.max_v + 1):
            snap = corpus.at(v)
            lines.append(f"\n## Version {v}\n")
            # order nodes: chapters by label, then their articles by label
            chs = sorted([u for u, n in snap.nodes.items() if n["game"] == game and n["kind"] == "chapter"],
                         key=lambda u: [int(x) for x in snap.nodes[u]["label"].split(".")])
            for ch in chs:
                lines.append(f"\n### Chapter {snap.nodes[ch]['label']} — {snap.nodes[ch]['topic'].title()}")
                arts = sorted([u for u, n in snap.nodes.items() if n["game"] == game and n["parent"] == ch],
                              key=lambda u: [int(x) for x in snap.nodes[u]["label"].split(".")])
                for a in arts:
                    lines.append(f"- **§{snap.nodes[a]['label']}** {snap.render(a)}")
        (outdir / f"{game}.md").write_text("\n".join(lines))
    print(f"wrote {len(corpus.games)} rulebooks to {outdir}/")


def export_questions_readable(corpus, qpath, out):
    items = json.loads(Path(qpath).read_text())
    lines = ["# Games benchmark — questions & gold answers (readable)\n"]
    by = {}
    for it in items:
        by.setdefault(it["gtype"], []).append(it)
    for gt, rs in by.items():
        lines.append(f"\n## {gt}  (n={len(rs)})\n")
        for it in rs[:8]:   # first 8 per type
            lines.append(f"- **Q:** {it['query']}")
            lines.append(f"  - **gold answer:** `{json.dumps(it['gold_answer'])[:300]}`")
            lines.append(f"  - **gold node(s):** {it['gold_uids']}  ·  **gold unit(s) (uid,version):** {it['gold_units'][:4]}")
            if it.get("gold_flows_in") is not None:
                lines.append(f"  - **amendments that flow in (cross-ref):** versions {it['gold_flows_in']}")
    Path(out).write_text("\n".join(lines))
    print(f"wrote readable questions to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    export_rulebooks(corpus, REPO / "games_bench/data/rulebooks")
    export_questions_readable(corpus, REPO / args.questions, REPO / "games_bench/data/QUESTIONS_READABLE.md")


if __name__ == "__main__":
    raise SystemExit(main())
