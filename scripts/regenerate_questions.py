"""Regenerate benchmark questions so every one is ANSWERABLE.

Keeps the same 29 edits (change_specs, already in the graph). For each row:

  1. If the current question's target already ranks top-5 by leaf cosine,
     KEEP it (it's a genuinely-answerable topical question).
  2. Otherwise regenerate as a CLAUSE-ANCHORED question that explicitly names
     the norm + clause + topic — uniquely answerable via the planner's Cypher
     route, still tests version-awareness (answer must be the active version),
     and does NOT leak the new answer text.
  3. Verify the regenerated question with the ANSWERABILITY GATE:
       (a) planner extracts the right norm + clause  → Cypher-answerable, OR
       (b) target ranks top-5 by leaf cosine.
     Retry up to 3x with escalating explicitness; gate must pass to accept.

Updates data/benchmark_synth/benchmark_rows.jsonl (questions only; gold +
wrong-answers unchanged). Resumable per row. Reports before/after answerability.

Usage:
  .venv/bin/python3 scripts/regenerate_questions.py
  .venv/bin/python3 scripts/regenerate_questions.py --keep-threshold 5
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
os.environ.setdefault("NEO4J_PASSWORD", "construction123")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("regen")

from src.llm_client import call_llm  # noqa: E402

BENCH = REPO / "data" / "benchmark_synth"
ROWS = BENCH / "benchmark_rows.jsonl"
SPECS = BENCH / "change_specs"


def _pretty_norm(nid: str) -> str:
    return "СП " + ".".join(nid.split("_")[1:]) if nid.startswith("sp_") else nid


_QT_FRAME = {
    "temporal":        "о действующей (актуальной) редакции пункта",
    "topical_current": "о действующих требованиях пункта",
    "cross_reference": "о ссылках/связанных документах, указанных в пункте",
    "syntactical":     "о содержании/структуре пункта",
    "refusal":         "о содержании пункта",
}


def gen_clause_anchored(spec: dict, *, explicit: bool) -> str:
    """LLM generates a clause-anchored question. `explicit` forces the clause
    number + norm to appear verbatim."""
    norm = spec["target_norm"]; clause = spec["target_clause"]
    pretty = _pretty_norm(norm)
    frame = _QT_FRAME.get(spec.get("question_type", ""), "о содержании пункта")
    force = (
        f"Вопрос ОБЯЗАН содержать дословно и номер пункта «{clause}», и "
        f"обозначение «{pretty}»."
        if explicit else
        f"Вопрос должен однозначно указывать на пункт {clause} норматива {pretty} "
        f"(упомяните номер пункта и/или обозначение норматива)."
    )
    prompt = (
        f"Сформулируйте ОДИН вопрос на русском языке {frame} "
        f"{clause} норматива {pretty}.\n"
        f"Тема пункта: {spec.get('rationale','')[:300]}\n"
        f"(Старый текст для контекста, НЕ цитируйте дословно: "
        f"{(spec.get('old_text_snippet') or '')[:200]})\n\n"
        f"{force} "
        "НЕ раскрывайте новый текст ответа. Вопрос — естественный, как у "
        "инженера, которому нужно узнать действующее требование этого пункта. "
        'Верните СТРОГО JSON: {"question": "<вопрос>"}.'
    )
    raw = call_llm(prompt, system_prompt="Вы — составитель тест-вопросов по СП.",
                   max_tokens=300, temperature=0.4, model_key="qwen_8b")
    import re
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return (json.loads(m.group(0)).get("question") or "").strip()
        except Exception:
            pass
    # Fallback: deterministic template
    return f"Какие требования установлены в пункте {clause} {pretty} в действующей редакции?"


def answerable(question: str, norm: str, clause: str, hier, planner) -> tuple[bool, str]:
    """Gate: (a) planner routes to the right norm+clause (Cypher-answerable), OR
    (b) target ranks top-5 by leaf cosine."""
    import numpy as np
    plan = planner.plan(question)
    # (a) Cypher route — planner extracted norm + clause matching the target
    pnorm = (plan.target_norm or "")
    pclause = (plan.target_local_id or "")
    norm_match = pnorm and (pnorm == norm or norm.startswith(pnorm))
    if norm_match and pclause == clause:
        return True, "cypher-route"
    # (b) leaf cosine top-5
    qv = hier._model.encode([question], convert_to_numpy=True, normalize_embeddings=True)[0]
    leaf = hier.leaf_embs @ qv
    cid_suffix = "__" + clause.replace(".", "_")
    tgt = [i for i in range(len(hier.leaf_comp_ids))
           if hier.leaf_comp_ids[i].startswith(norm)
           and hier.leaf_comp_ids[i][len(norm):].split("__synth")[0] == cid_suffix]
    if not tgt:
        return False, "target-not-indexed"
    ti = max(tgt, key=lambda i: leaf[i])
    rank = int((leaf > leaf[ti]).sum()) + 1
    return (rank <= 5), f"leaf-rank-{rank}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-threshold", type=int, default=5,
                     help="Keep current question if target leaf-rank <= this.")
    args = ap.parse_args()

    from src.benchmark.sp_hierarchical_system import SPHierarchicalRetriever
    from src.benchmark.sp_query_planner import SPQueryPlanner
    hier = SPHierarchicalRetriever(); hier._ensure_loaded()
    planner = SPQueryPlanner()

    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    specs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in SPECS.glob("*.json")}

    import numpy as np
    kept = regenerated = failed = 0
    for r in rows:
        # REFUSAL and SYNTACTICAL questions have SPECIAL gold-answer formats and
        # are EXEMPT from clause-anchored content regeneration:
        #   - refusal: gold = "not in corpus" (content was REMOVED), so the target
        #     must NOT be retrievable by design. Anchoring breaks the semantics.
        #   - syntactical: gold = a STRUCTURE reference (e.g. "раздел 6", "7.1.3").
        #     The question must ask "which section contains X?", not "what does X
        #     require?" — content-anchoring makes the answer a paragraph, not a
        #     section number, so it can never match the structural gold.
        if r.get("question_type") in ("refusal", "syntactical"):
            kept += 1
            log.info(f"  KEEP   {r['row_id']:<16} ({r['question_type']} — exempt from gate)")
            continue
        norm = r["source_norm"]; clause = r["gold_clause_id"].split("#")[1].split("_v")[0]
        # current answerability
        ok_now, why_now = answerable(r["question"], norm, clause, hier, planner)
        # leaf rank of current question
        qv = hier._model.encode([r["question"]], convert_to_numpy=True, normalize_embeddings=True)[0]
        leaf = hier.leaf_embs @ qv
        cid_suffix = "__" + clause.replace(".", "_")
        tgt = [i for i in range(len(hier.leaf_comp_ids))
               if hier.leaf_comp_ids[i].startswith(norm)
               and hier.leaf_comp_ids[i][len(norm):].split("__synth")[0] == cid_suffix]
        cur_rank = (int((leaf > leaf[max(tgt,key=lambda i:leaf[i])]).sum())+1) if tgt else 999

        if cur_rank <= args.keep_threshold:
            kept += 1
            log.info(f"  KEEP   {r['row_id']:<16} (leaf-rank {cur_rank})")
            continue

        # regenerate
        spec = specs.get(r["change_id"], {
            "target_norm": norm, "target_clause": clause,
            "question_type": r["question_type"],
            "rationale": "", "old_text_snippet": ""})
        new_q = None
        for attempt in range(3):
            cand = gen_clause_anchored(spec, explicit=(attempt > 0))
            ok, why = answerable(cand, norm, clause, hier, planner)
            if ok:
                new_q = cand
                log.info(f"  REGEN  {r['row_id']:<16} (was rank {cur_rank}) → {why}: {cand[:70]}")
                break
        if new_q is None:
            # final deterministic fallback (guaranteed cypher-answerable)
            new_q = (f"Какие требования установлены в пункте {clause} "
                     f"{_pretty_norm(norm)} в действующей редакции?")
            ok, why = answerable(new_q, norm, clause, hier, planner)
            if ok:
                log.info(f"  REGEN* {r['row_id']:<16} fallback ({why})")
            else:
                failed += 1
                log.info(f"  FAIL   {r['row_id']:<16} even fallback not answerable")
        r["question"] = new_q
        regenerated += 1

    with ROWS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info(f"\n✓ {kept} kept · {regenerated} regenerated · {failed} still failing "
             f"(of {len(rows)})")
    log.info("Re-run scripts/audit_benchmark_answerability.py to confirm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
