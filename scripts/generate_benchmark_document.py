"""Generate a Markdown document of the full benchmark from the enrichment file.

Reads:  data/benchmark_synth/benchmark_explorer.json
Writes: docs/BENCHMARK_QUESTIONS.md

For every question: bilingual (RU + EN) question + ground truth, real-vs-
synthetic tag, how it was extracted, the outdated/trap answer, and the
per-system scores.

Usage:
  .venv/bin/python3 scripts/generate_benchmark_document.py
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXPLORER = REPO / "data" / "benchmark_synth" / "benchmark_explorer.json"
OUT = REPO / "docs" / "BENCHMARK_QUESTIONS.md"

_QT_LABEL = {
    "temporal":         "Temporal (current vs old version)",
    "cross_reference":  "Cross-document reference",
    "topical_current":  "Topical — what is the rule today",
    "syntactical":      "Structural / numbering",
    "refusal":          "Refusal (deleted / absent content)",
}
_SOURCE_LABEL = {
    "synthetic":    "🧪 Synthetic",
    "real_anchor":  "📚 Real data (anchor)",
}


def _pretty_norm(norm_id: str) -> str:
    if not norm_id:
        return "?"
    s = norm_id.lower()
    if s.startswith("sp_"):
        return "СП " + ".".join(s.split("_")[1:])
    return norm_id


def main() -> int:
    if not EXPLORER.exists():
        print(f"Missing {EXPLORER}. Run build_benchmark_explorer.py first.",
              file=sys.stderr)
        return 1
    rows = json.loads(EXPLORER.read_text(encoding="utf-8"))["rows"]

    n_synth  = sum(1 for r in rows if r["source"] == "synthetic")
    n_anchor = sum(1 for r in rows if r["source"] == "real_anchor")
    qt_counts = Counter(r["question_type"] for r in rows)

    L: list[str] = []
    L.append("# SAT-Graph-RAG (TAPIR) — Russian СП Benchmark: Full Question List\n")
    L.append("> Auto-generated from `data/benchmark_synth/benchmark_explorer.json` "
             "by `scripts/generate_benchmark_document.py`. Each question is given "
             "in Russian (original) and English (LLM translation), with its ground "
             "truth, provenance (how it was found), and per-system results.\n")

    # Summary
    L.append("## Summary\n")
    L.append(f"- **Total questions:** {len(rows)}")
    L.append(f"- **Synthetic** (generated amendments): {n_synth}")
    L.append(f"- **Real-data anchor** (from actual Изм history): {n_anchor}")
    L.append("\n**By question type:**\n")
    L.append("| Type | Count |")
    L.append("|---|---|")
    for qt, c in qt_counts.most_common():
        L.append(f"| {_QT_LABEL.get(qt, qt)} | {c} |")
    L.append("")

    # Real vs synthetic explanation
    L.append("## How questions are sourced\n")
    L.append("- **🧪 Synthetic** — a controlled amendment was generated against a "
             "real clause (the Editor agent picked a clause and a change type; the "
             "Drafter wrote the new text; the Questioner wrote a question targeting "
             "the *new* version without seeing the draft). The ground truth is the "
             "new (post-amendment, active) text. These exist so we can test "
             "version-awareness on edits the real corpus doesn't have enough of.\n")
    L.append("- **📚 Real data (anchor)** — *(removed)*. A real-data anchor was "
             "originally built from Изм № 1–3, but those amend СП 54.13330.**2016**, "
             "which is not in the corpus (it was superseded by the 2022 re-issue). "
             "Layering them onto the 2022 edition by clause number was invalid — the "
             "editions renumbered — so the anchor was removed. This corpus has no "
             "genuine same-edition amendment chain; see "
             "`data/benchmark_synth/_removed/README.md`. A proper real anchor can be "
             "added later when a true same-edition amendment pair is available.\n")

    # Per-question detail
    for section, src in [("Synthetic questions", "synthetic"),
                          ("Real-data anchor questions", "real_anchor")]:
        L.append(f"\n---\n\n## {section}\n")
        idx = 0
        for r in rows:
            if r["source"] != src:
                continue
            idx += 1
            L.append(f"### {section[:-10].strip()} #{idx} — `{r['row_id']}`\n")
            L.append(f"- **Source:** {_SOURCE_LABEL.get(r['source'], r['source'])}")
            L.append(f"- **Type:** {_QT_LABEL.get(r['question_type'], r['question_type'])}")
            tgt = f"{_pretty_norm(r['target_norm'])} · пункт {r['target_clause']}" \
                  if r["target_clause"] else _pretty_norm(r["target_norm"])
            L.append(f"- **Target clause:** {tgt}")
            if r.get("change_type"):
                L.append(f"- **Change type:** `{r['change_type']}`")
            L.append("")
            L.append(f"**Question (RU):** {r['question_ru']}\n")
            L.append(f"**Question (EN):** {r['question_en']}\n")
            L.append(f"**Ground truth (RU):** {r['gold_ru']}\n")
            L.append(f"**Ground truth (EN):** {r['gold_en']}\n")

            # Wrong / outdated trap
            for w in r.get("wrong_answers", []):
                if w["label"] == "wrong:outdated":
                    L.append(f"**Outdated/trap answer (RU):** {w['text_ru'][:400]}")
                    L.append(f"  \n*A system returning this is using the superseded "
                             f"version → scored 0.*\n")

            L.append(f"**How it was found (RU):** {r['how_extracted']}\n")
            if r.get("how_extracted_en"):
                L.append(f"**How it was found (EN):** {r['how_extracted_en']}\n")

            # System scores
            sysd = r.get("systems", {})
            if sysd:
                L.append("**System results:**\n")
                L.append("| System | Score | Judge reason |")
                L.append("|---|---|---|")
                for sn in ("tapir", "dense_rag", "latest_only"):
                    s = sysd.get(sn)
                    if s:
                        reason = (s.get("reason", "") or "").replace("|", "/")[:120]
                        L.append(f"| {sn} | {s.get('score', 0):.2f} | {reason} |")
                L.append("")

            if r.get("analysis"):
                L.append(f"**Analysis — TAPIR vs gold (RU):** {r['analysis']}\n")
                if r.get("analysis_en"):
                    L.append(f"**Analysis — TAPIR vs gold (EN):** {r['analysis_en']}\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"✓ wrote {OUT} ({len(rows)} questions, {OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
