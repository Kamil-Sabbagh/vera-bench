"""Q&A evaluator for the suggested questions.

For each question in Construction_Documents/suggested_questions.json (or a
hand-picked subset), runs the FULL app pipeline:

    question  →  _retrieve_for_free_form(question, corpus_scope)
              →  LLM articulator with the retrieved clauses
              →  the same answer the user would see in the Streamlit app

Then it asks an independent LLM judge whether the answer is SUBSTANTIVE
(actually answers the question with concrete citations) or EVASIVE (says
"the retrieved clauses don't cover this" — i.e. the example is broken).

Output: Construction_Documents/qa_evaluation.json with per-question records:

    {
      "q": "...",
      "source": "...",
      "category": "topical" | "syntactical",
      "n_retrieved": int,
      "answer": "<the LLM's answer>",
      "verdict": "PASS" | "EVASIVE" | "ERROR",
      "judge_reason": "<one-line LLM judge reason>",
      "latency_s": float
    }

Then we replace suggested_questions.json with only the PASS rows.

Usage::

    .venv/bin/python scripts/evaluate_sp_questions.py             # full set
    .venv/bin/python scripts/evaluate_sp_questions.py --limit 10  # quick run
    .venv/bin/python scripts/evaluate_sp_questions.py --filter    # drop EVASIVE+ERROR from suggested_questions.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Streamlit stub (so we can import app_construction without a streamlit runtime)
_fake = types.ModuleType("streamlit")
def _pt(*a, **kw):
    if a and callable(a[0]):
        return a[0]
    return lambda f: f
_fake.cache_data = _fake.cache_resource = _pt
_fake.set_page_config = lambda *a, **kw: None
sys.modules.setdefault("streamlit", _fake)

import app_construction as app  # noqa: E402
from src.llm_client import call_llm  # noqa: E402

QUESTIONS_PATH = REPO / "Construction_Documents" / "suggested_questions.json"
OUT_PATH = REPO / "Construction_Documents" / "qa_evaluation.json"

_ARTICULATOR_SYSTEM = (
    "Вы — специалист по российским сводам правил (СП). "
    "Отвечайте ТОЛЬКО на основе предоставленных пунктов нормативов. "
    "Если в предоставленных пунктах нет ответа на вопрос, прямо скажите об этом. "
    "Для каждого утверждения указывайте источник в формате "
    "[СП XXX.YYYYY · пункт N.M]."
)

_JUDGE_SYSTEM = (
    "Вы — строгий оценщик. Вам даны: вопрос на русском, и ответ системы. "
    "Решите: ответ является СОДЕРЖАТЕЛЬНЫМ (приводит конкретные требования / "
    "пункты / факты по теме вопроса) или УКЛОНЧИВЫМ (содержит фразы вроде "
    "'не указано', 'нет ответа', 'не упоминается', 'не содержат информации'). "
    "Отвечайте СТРОГО валидным JSON в виде "
    '{"verdict":"PASS"|"EVASIVE","reason":"<одно предложение>"}. '
    "Никакого текста вне JSON."
)


def _build_articulator_prompt(question: str, rows: list[dict]) -> str:
    if not rows:
        return ""
    block = "\n\n".join(
        f"[{r.get('norm','?')} · пункт {r.get('local_id','?')}] {r.get('title','')[:80]}\n"
        f"{r.get('preview','')[:600]}"
        for r in rows
    )
    return (
        f"ВОПРОС:\n{question}\n\n"
        f"ИЗВЛЕЧЁННЫЕ ПУНКТЫ НОРМАТИВОВ:\n{block}\n\n"
        "Дайте чёткий, точный ответ на русском языке."
    )


def _judge(question: str, answer: str) -> tuple[str, str]:
    prompt = f"ВОПРОС:\n{question}\n\nОТВЕТ СИСТЕМЫ:\n{answer[:1500]}"
    try:
        raw = call_llm(prompt, system_prompt=_JUDGE_SYSTEM,
                       max_tokens=200, temperature=0.0, model_key="qwen_8b")
    except Exception as e:  # noqa: BLE001
        return "ERROR", f"judge LLM call failed: {e}"
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return "ERROR", f"judge produced no JSON: {raw[:160]}"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return "ERROR", f"judge JSON invalid: {e}"
    verdict = str(obj.get("verdict", "")).upper()
    if verdict not in ("PASS", "EVASIVE"):
        verdict = "EVASIVE"
    return verdict, str(obj.get("reason", ""))[:200]


def evaluate_one(question: str, scope: list[str], *, source: str = "",
                  category: str = "") -> dict:
    """Run the full pipeline + judge for a single question."""
    t0 = time.time()
    rows = app._retrieve_for_free_form(question, scope)
    t_ret = time.time() - t0

    if not rows:
        return {
            "q": question, "source": source, "category": category,
            "n_retrieved": 0,
            "answer": "(retrieval returned 0 rows)",
            "verdict": "EVASIVE",
            "judge_reason": "no rows retrieved",
            "latency_retrieval_s": round(t_ret, 2),
            "latency_articulator_s": 0.0,
            "latency_judge_s": 0.0,
        }

    # Articulator
    t1 = time.time()
    try:
        answer = call_llm(
            _build_articulator_prompt(question, rows),
            system_prompt=_ARTICULATOR_SYSTEM,
            max_tokens=800, temperature=0.0, model_key="qwen_8b",
        )
    except Exception as e:  # noqa: BLE001
        return {
            "q": question, "source": source, "category": category,
            "n_retrieved": len(rows),
            "answer": f"(articulator failed: {e})",
            "verdict": "ERROR",
            "judge_reason": f"articulator LLM call failed: {e}",
            "latency_retrieval_s": round(t_ret, 2),
            "latency_articulator_s": round(time.time() - t1, 2),
            "latency_judge_s": 0.0,
        }
    t_art = time.time() - t1

    # Judge
    t2 = time.time()
    verdict, reason = _judge(question, answer)
    t_judge = time.time() - t2

    return {
        "q": question, "source": source, "category": category,
        "n_retrieved": len(rows),
        "retrieved_clauses": [
            f"{r.get('norm','?')} · {r.get('local_id','?')}" for r in rows[:6]
        ],
        "answer": answer.strip(),
        "verdict": verdict,
        "judge_reason": reason,
        "latency_retrieval_s": round(t_ret, 2),
        "latency_articulator_s": round(t_art, 2),
        "latency_judge_s": round(t_judge, 2),
    }


def pick_subset(data: dict, n_per_category: int = 5) -> list[dict]:
    """Pick the first N from each category. Returns a flat list with category tags."""
    out = []
    for cat in ("topical", "syntactical"):
        for x in data.get(cat, [])[:n_per_category]:
            out.append({"q": x["q"], "source": x.get("source", ""), "category": cat})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit-per-cat", type=int, default=5,
                     help="Test only the first N per category (default 5).")
    ap.add_argument("--full", action="store_true",
                     help="Run every question (overrides --limit-per-cat).")
    ap.add_argument("--filter", action="store_true",
                     help="After eval, overwrite suggested_questions.json keeping "
                          "only PASS rows.")
    ap.add_argument("--questions", type=str, default=None,
                     help="Run a custom set of questions (one per line, file path) "
                          "instead of suggested_questions.json.")
    args = ap.parse_args()

    norms = app.list_norms(include_external=False)
    scope = [n["norm_id"] for n in norms]
    print(f"Corpus scope: {len(scope)} norms")

    # Build the question list
    if args.questions:
        text = Path(args.questions).read_text(encoding="utf-8")
        items = [{"q": ln.strip(), "source": "(custom)", "category": "custom"}
                  for ln in text.splitlines() if ln.strip()]
    else:
        if not QUESTIONS_PATH.exists():
            print(f"Missing {QUESTIONS_PATH}", file=sys.stderr)
            return 1
        data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        if args.full:
            items = []
            for cat in ("topical", "syntactical"):
                for x in data.get(cat, []):
                    items.append({"q": x["q"], "source": x.get("source", ""),
                                   "category": cat})
        else:
            items = pick_subset(data, args.limit_per_cat)

    print(f"Evaluating {len(items)} questions…\n")

    results = []
    for i, item in enumerate(items, 1):
        cat_tag = item["category"][:5].upper()
        print(f"[{i}/{len(items)}] {cat_tag} · {item['q'][:80]}")
        rec = evaluate_one(item["q"], scope, source=item["source"],
                            category=item["category"])
        results.append(rec)
        emoji = {"PASS": "✓", "EVASIVE": "⚠", "ERROR": "✗"}.get(rec["verdict"], "?")
        print(f"   {emoji} {rec['verdict']:8s} (n={rec['n_retrieved']:2d}, "
              f"ret {rec['latency_retrieval_s']:.1f}s + "
              f"art {rec['latency_articulator_s']:.1f}s + "
              f"judge {rec['latency_judge_s']:.1f}s)")
        print(f"      reason: {rec['judge_reason'][:120]}")
        print()

    # Summary
    pass_n = sum(1 for r in results if r["verdict"] == "PASS")
    evasive_n = sum(1 for r in results if r["verdict"] == "EVASIVE")
    error_n = sum(1 for r in results if r["verdict"] == "ERROR")
    print("=" * 70)
    print(f"PASS:     {pass_n}/{len(results)}")
    print(f"EVASIVE:  {evasive_n}/{len(results)}")
    print(f"ERROR:    {error_n}/{len(results)}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n✓ wrote {OUT_PATH}")

    if args.filter:
        if not QUESTIONS_PATH.exists():
            return 0
        data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        pass_questions = {r["q"] for r in results if r["verdict"] == "PASS"}
        bef_t = len(data["topical"])
        bef_s = len(data["syntactical"])
        data["topical"] = [x for x in data["topical"] if x["q"] in pass_questions]
        data["syntactical"] = [x for x in data["syntactical"] if x["q"] in pass_questions]
        QUESTIONS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n✓ filtered {QUESTIONS_PATH}")
        print(f"  topical:     {bef_t} → {len(data['topical'])}")
        print(f"  syntactical: {bef_s} → {len(data['syntactical'])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
