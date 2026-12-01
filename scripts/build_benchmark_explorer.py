"""Enrich every benchmark question with translation + provenance + results +
analysis, one question at a time (resumable).

For each of the 55 rows (31 synthetic + 24 real-anchor):
  - translate question + gold + wrong-answers RU→EN (qwen_8b)
  - record source (synthetic / real_anchor) and question_type
  - build a "how this question was found" description from the ChangeSpec
    (synthetic) or the Изм Action pair (anchor)
  - gather each system's answer + judge score + reason from the eval results
  - generate a short comparison analysis (LLM) of TAPIR's answer vs gold

Output: data/benchmark_synth/benchmark_explorer.json
  { "rows": [ {row_id, source, question_type, question_ru, question_en,
               gold_ru, gold_en, wrong_answers[], target_norm, target_clause,
               change_type, rationale, old_text, new_text, how_extracted,
               systems{tapir,dense_rag,latest_only}, analysis}, ... ] }

Resumable: existing enriched rows (matched by row_id) are skipped unless
--force is passed. Saves after EVERY row.

Usage:
  .venv/bin/python3 scripts/build_benchmark_explorer.py
  .venv/bin/python3 scripts/build_benchmark_explorer.py --limit 3   # quick test
  .venv/bin/python3 scripts/build_benchmark_explorer.py --force     # re-do all
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("explorer")

from src.llm_client import call_llm  # noqa: E402

BENCH = REPO / "data" / "benchmark_synth"
SYNTH_PATH   = BENCH / "benchmark_rows.jsonl"
ANCHOR_PATH  = BENCH / "real_anchor_rows.jsonl"
SPECS_DIR    = BENCH / "change_specs"
RESULTS_DIR  = BENCH / "results"
OUT_PATH     = BENCH / "benchmark_explorer.json"

_VERB_RU = {
    "replace": "замена текста", "replace_words": "замена слов",
    "add": "добавление", "add_clause": "добавление пункта",
    "add_paragraph": "добавление абзаца", "delete": "исключение",
    "amend_replace": "замена текста пункта", "amend_add": "добавление пункта",
    "amend_delete": "исключение пункта", "reissue_split": "разделение пункта",
    "reissue_merge": "объединение пунктов", "reissue_renumber": "перенумерация",
}


def _translate(text: str, *, what: str) -> str:
    """Translate Russian SP text → English, preserving citation tokens
    [СП X.Y.Z · пункт N] byte-identical."""
    if not text or not text.strip():
        return ""
    sys_p = (
        "You are a professional translator of Russian construction standards "
        "(СП — Свод правил). Translate the given Russian text into clear, "
        "accurate English. CRITICAL RULES: "
        "(1) Keep any citation token of the form [СП X.Y.Z · пункт N] EXACTLY "
        "as-is — do NOT translate 'СП' to 'SP' or 'пункт' to 'clause' inside "
        "brackets. (2) Translate technical terms faithfully. (3) Return ONLY "
        "the translation, no preamble."
    )
    try:
        out = call_llm(f"Translate this {what}:\n\n{text[:1500]}",
                       system_prompt=sys_p, max_tokens=700,
                       temperature=0.0, model_key="qwen_8b")
        return out.strip()
    except Exception as e:  # noqa: BLE001
        log.warning(f"   translate failed ({what}): {e}")
        return f"[translation failed: {e}]"


def _how_extracted_synth(spec: dict) -> str:
    ct = spec.get("change_type", "?")
    ct_ru = _VERB_RU.get(ct, ct)
    return (
        f"СИНТЕТИЧЕСКИЙ вопрос. Агент-редактор (Editor) выбрал пункт "
        f"{spec.get('target_clause','?')} норматива {spec.get('target_norm','?')} "
        f"и применил изменение типа '{ct}' ({ct_ru}). "
        f"Старый текст: «{(spec.get('old_text_snippet') or '')[:200]}». "
        f"Новый текст: «{(spec.get('new_text_snippet') or '')[:200]}». "
        f"Обоснование: {(spec.get('rationale') or '')[:300]} "
        f"Затем агент-вопрошатель (Questioner) сформулировал вопрос по "
        f"СПЕЦИФИКАЦИИ изменения, НЕ видя черновика нового текста (защита от "
        f"утечки формулировок). Эталонный ответ = новая (актуальная) версия пункта."
    )


def _how_extracted_anchor(row: dict) -> str:
    notes = row.get("notes", "")
    return (
        f"РЕАЛЬНЫЙ вопрос (anchor). Извлечён из настоящей истории изменений "
        f"корпуса: пункт был изменён реальным Изменением (Изм) к норме "
        f"{row.get('source_norm','?')}. Вопрос спрашивает действующую "
        f"(пост-amendment) редакцию пункта. {notes}. "
        f"ВНИМАНИЕ: эталонные ответы anchor берутся напрямую из парсера Изм и "
        f"могут быть частичными фрагментами (одно слово/словосочетание), что "
        f"усложняет автоматическую оценку."
    )


def _analysis(question: str, gold: str, tapir_ans: str, tapir_score: float,
              tapir_reason: str) -> str:
    """LLM comparison: TAPIR answer vs gold."""
    prompt = (
        f"ВОПРОС: {question}\n\n"
        f"ЭТАЛОННЫЙ ОТВЕТ: {gold}\n\n"
        f"ОТВЕТ TAPIR: {tapir_ans[:800]}\n\n"
        f"ОЦЕНКА СУДЬИ: {tapir_score:.2f} (причина: {tapir_reason})\n\n"
        "В 2-3 предложениях на русском объясните: совпадает ли ответ TAPIR с "
        "эталоном по сути? Если нет — что именно отличается (другая версия, "
        "другой пункт, нерелевантно, частично)? Это объективный разбор для "
        "отладки бенчмарка."
    )
    try:
        out = call_llm(prompt, system_prompt="Вы — аналитик результатов бенчмарка.",
                       max_tokens=400, temperature=0.0, model_key="qwen_8b")
        return out.strip()
    except Exception as e:  # noqa: BLE001
        return f"[analysis failed: {e}]"


def _load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_results() -> dict:
    """results[(system, split)][row_id] = {answer, score, reason}."""
    out: dict = {}
    for f in RESULTS_DIR.glob("*.json"):
        stem = f.stem
        if "_" not in stem:
            continue
        sys_, split = stem.rsplit("_", 1)
        for r in json.loads(f.read_text(encoding="utf-8")):
            out[(sys_, r["row_id"])] = {
                "answer": r.get("answer", ""),
                "score": r.get("score", 0.0),
                "raw_score": r.get("raw_score", 0),
                "reason": r.get("reason", ""),
            }
    return out


def enrich_one(row: dict, source: str, results: dict) -> dict:
    rid = row["row_id"]
    q_ru = row["question"]
    gold_ru = row["gold_answer"]

    # Provenance
    target_norm = row.get("source_norm", "")
    target_clause = ""
    change_type = ""; rationale = ""; old_text = ""; new_text = ""
    gid = row.get("gold_clause_id", "")
    if "#" in gid:
        target_norm = target_norm or gid.split("#")[0]
        target_clause = gid.split("#")[1].split("_v")[0]

    if source == "synthetic":
        spec_path = SPECS_DIR / f"{row.get('change_id','')}.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
        target_norm = spec.get("target_norm", target_norm)
        target_clause = spec.get("target_clause", target_clause)
        change_type = spec.get("change_type", "")
        rationale = spec.get("rationale", "")
        old_text = spec.get("old_text_snippet", "")
        new_text = spec.get("new_text_snippet", "")
        how = _how_extracted_synth(spec)
    else:
        how = _how_extracted_anchor(row)

    # Translations
    q_en = _translate(q_ru, what="benchmark question")
    gold_en = _translate(gold_ru, what="ground-truth answer")
    wrongs = []
    for w in row.get("wrong_answers", []):
        wrongs.append({
            "label": w.get("label", ""),
            "reason": w.get("reason", ""),
            "text_ru": w.get("text", ""),
            "text_en": _translate(w.get("text", ""), what="wrong-answer text"),
        })

    # System results
    systems = {}
    for sysname in ("tapir", "dense_rag", "latest_only"):
        res = results.get((sysname, rid))
        if res:
            systems[sysname] = res

    # English version of the provenance description
    how_en = _translate(how, what="provenance description")

    # Analysis (vs TAPIR) — Russian, then English translation
    tap = systems.get("tapir", {})
    analysis = _analysis(q_ru, gold_ru, tap.get("answer", ""),
                          tap.get("score", 0.0), tap.get("reason", "")) if tap else ""
    analysis_en = _translate(analysis, what="benchmark analysis") if analysis else ""

    return {
        "row_id": rid,
        "source": source,
        "question_type": row.get("question_type", ""),
        "question_ru": q_ru,
        "question_en": q_en,
        "gold_ru": gold_ru,
        "gold_en": gold_en,
        "wrong_answers": wrongs,
        "target_norm": target_norm,
        "target_clause": target_clause,
        "change_type": change_type,
        "rationale": rationale,
        "old_text": old_text,
        "new_text": new_text,
        "how_extracted": how,
        "how_extracted_en": how_en,
        "systems": systems,
        "analysis": analysis,
        "analysis_en": analysis_en,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="Only first N rows (0=all).")
    ap.add_argument("--force", action="store_true", help="Re-enrich all rows.")
    args = ap.parse_args()

    results = _load_results()
    # The real-data anchor split was removed (invalid cross-edition data; see
    # data/benchmark_synth/_removed/README.md). Synthetic split only.
    synth = [(r, "synthetic") for r in _load_jsonl(SYNTH_PATH)]
    anchor = ([(r, "real_anchor") for r in _load_jsonl(ANCHOR_PATH)]
              if ANCHOR_PATH.exists() else [])
    all_rows = synth + anchor
    if args.limit:
        all_rows = all_rows[:args.limit]

    # Resume
    existing = {}
    if OUT_PATH.exists() and not args.force:
        doc = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        existing = {r["row_id"]: r for r in doc.get("rows", [])}
        log.info(f"Resuming — {len(existing)} rows already enriched")

    enriched = dict(existing)
    total = len(all_rows)
    for i, (row, source) in enumerate(all_rows, 1):
        rid = row["row_id"]
        if rid in enriched and not args.force:
            log.info(f"[{i}/{total}] {rid} — skip (done)")
            continue
        t0 = time.time()
        log.info(f"[{i}/{total}] {rid} ({source}) …")
        enriched[rid] = enrich_one(row, source, results)
        # Save after every row (resumable)
        ordered = [enriched[r["row_id"]] for r, _ in all_rows if r["row_id"] in enriched]
        OUT_PATH.write_text(
            json.dumps({"rows": ordered}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        log.info(f"     done in {time.time()-t0:.1f}s — saved ({len(enriched)} total)")

    log.info(f"\n✓ wrote {OUT_PATH} with {len(enriched)} enriched rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
