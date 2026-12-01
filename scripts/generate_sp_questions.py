"""Generate corpus-grounded suggested questions from the loaded СП graph.

Reads the Neo4j graph (port 7688), samples representative content from each
Norm + its Izm amendments, feeds the samples to the LLM, asks it to author
realistic Russian-language questions for the Streamlit demo.

Output: Construction_Documents/suggested_questions.json (consumed by
app_construction.py).

Two question categories:

1. TOPICAL  — about the substantive content (lifts, fire safety, energy
              efficiency, etc.) Should be questions a building engineer
              might actually ask.

2. SYNTACTICAL — about specific clauses or cross-document references
                 ("what does clause N.M say about ABC", "which Izm
                 modified clause N.M", "which document cites СП X").

Run::

    .venv/bin/python scripts/generate_sp_questions.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from neo4j import GraphDatabase  # noqa: E402
from src.llm_client import call_llm  # noqa: E402

OUT_PATH = REPO / "Construction_Documents" / "suggested_questions.json"


def _sample_norm_content(session, norm_id: str, max_clauses: int = 8) -> dict:
    """Pull a representative sample from a Norm: top-level structure +
    a few content-bearing clauses + cross-refs."""
    n = session.run(
        "MATCH (n:Norm {norm_id: $nid}) RETURN n",
        nid=norm_id,
    ).single()
    if not n:
        return {}
    n = n["n"]
    # Top-level structure
    razdels = list(session.run(
        """
        MATCH (no:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
        WHERE c.level <= 2
        RETURN c.local_id AS lid, c.title AS title
        ORDER BY c.local_id
        LIMIT 20
        """,
        nid=norm_id,
    ))
    # Sample content-bearing clauses (those with substantial text)
    clauses = list(session.run(
        """
        MATCH (no:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
              -[:HAS_VERSION]->(:CTV {is_active: true})
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE c.level >= 2 AND t.length > 200
        RETURN c.local_id AS lid, c.title AS title,
               left(t.full_text, 400) AS preview
        ORDER BY rand()
        LIMIT $k
        """,
        nid=norm_id, k=max_clauses,
    ))
    refs = list(session.run(
        """
        MATCH (a:Norm {norm_id: $nid})-[:REFERENCES]->(b:Norm)
        WHERE NOT coalesce(b.external, false)
        RETURN b.official_id AS ref
        LIMIT 5
        """,
        nid=norm_id,
    ))
    actions = list(session.run(
        """
        MATCH (a:Norm {norm_id: $nid})-[:HAS_ACTION]->(act:Action)
        RETURN act.op_type AS op, act.target_clause AS target,
               left(act.new_text, 200) AS new_preview
        LIMIT 8
        """,
        nid=norm_id,
    )) if n.get("is_izm") else []
    return {
        "official_id": n.get("official_id"),
        "title": (n.get("title") or "")[:200],
        "is_izm": n.get("is_izm", False),
        "izm_targets": n.get("izm_targets"),
        "razdels": [dict(r) for r in razdels],
        "clauses": [dict(c) for c in clauses],
        "refs": [r["ref"] for r in refs],
        "actions": [dict(a) for a in actions],
    }


_TOPICAL_SYSTEM = (
    "Вы — опытный инженер-строитель и эксперт по сводам правил Российской "
    "Федерации. Ваша задача — сформулировать 5 реалистичных вопросов на "
    "русском языке, которые могли бы задать инженер, проектировщик или "
    "эксперт по предоставленным фрагментам нормативного документа. "
    "Вопросы должны быть СОДЕРЖАТЕЛЬНЫМИ (про лестницы, пожарную безопасность, "
    "освещение и т.д.), а не общими ('что говорит документ'). "
    "Каждый вопрос должен опираться на конкретные пункты, которые вы "
    "видите в предоставленных фрагментах. "
    "ОБЯЗАТЕЛЬНОЕ ПРАВИЛО: каждый вопрос должен явно упоминать документ "
    "по его обозначению (например, 'СП 54.13330.2022' или 'Изменение № 2 "
    "к СП 54.13330.2016'), потому что номера пунктов вроде '4.7' или "
    "'5.11' относятся К КОНКРЕТНОМУ ДОКУМЕНТУ, а не глобальны. "
    "Пример хорошего вопроса: 'Какие требования к лестницам установлены "
    "в пункте 7.31 СП 54.13330.2022?' "
    "Пример ПЛОХОГО вопроса: 'Какие требования указаны в пункте 7.22?' "
    "(не указан документ). "
    "Отвечайте СТРОГО валидным JSON-массивом строк, без дополнительного текста."
)

_SYNTACTICAL_SYSTEM = (
    "Вы — эксперт по структуре российских сводов правил (СП). Ваша задача — "
    "сформулировать 5 СТРУКТУРНЫХ вопросов о документе на русском языке. "
    "Структурные вопросы спрашивают про конкретные пункты, разделы, ссылки "
    "между документами, изменения. Примеры структурных вопросов: "
    "'Что говорит пункт 5.4.2 СП 54.13330.2022 о вентиляции?', "
    "'Какие документы ссылаются на СП 54.13330.2022?', "
    "'Что изменилось в пункте 4.7 СП 54.13330.2016 после Изменения № 3?', "
    "'Какие подразделы есть в разделе 6 СП 542.1325800.2024?'. "
    "ОБЯЗАТЕЛЬНОЕ ПРАВИЛО: каждый вопрос должен явно содержать обозначение "
    "документа (например, 'СП 54.13330.2022'). Без этого вопрос "
    "неоднозначен — клаузы разных СП имеют одинаковые номера, но разное "
    "содержание. "
    "Используйте КОНКРЕТНЫЕ номера пунктов из предоставленного образца. "
    "Отвечайте СТРОГО валидным JSON-массивом строк, без дополнительного текста."
)


def _format_sample_for_prompt(sample: dict) -> str:
    """Render a Norm sample as a compact text block for the LLM prompt."""
    lines = [f"Документ: {sample['official_id'] or '?'}"]
    if sample.get("title"):
        lines.append(f"Название: {sample['title']}")
    if sample.get("is_izm"):
        lines.append(f"Это: Изменение № {sample.get('izm_number','?')} к {sample.get('izm_targets')}")

    if sample.get("razdels"):
        lines.append("\nРазделы:")
        for r in sample["razdels"][:14]:
            lines.append(f"  {r['lid']} {r['title'][:80]}")

    if sample.get("clauses"):
        lines.append("\nПримеры содержательных пунктов:")
        for c in sample["clauses"]:
            lines.append(f"  Пункт {c['lid']} — {c['title'][:80]}")
            lines.append(f"    {c['preview'][:280]}")

    if sample.get("refs"):
        lines.append("\nСвязанные документы (через REFERENCES):")
        for r in sample["refs"]:
            lines.append(f"  → {r}")

    if sample.get("actions"):
        lines.append("\nПримеры изменений (Izm ops):")
        for a in sample["actions"][:6]:
            lines.append(f"  [{a['op']}] {a['target']} — {(a.get('new_preview') or '')[:120]}")

    return "\n".join(lines)


def _parse_json_list(raw: str) -> list[str]:
    """Be tolerant: the model sometimes adds a code fence or explanation."""
    if not raw:
        return []
    # Strip code fence
    raw = re.sub(r"^```(?:json)?", "", raw.strip())
    raw = re.sub(r"```$", "", raw.strip())
    # Find first JSON array
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        # Last resort: split on lines like "1.", "•", "-"
        return [s.strip() for s in re.split(r"\n[\-\*\d]\.?\s*", raw) if len(s.strip()) > 5][:8]
    return [str(s).strip() for s in data if isinstance(s, str) and len(str(s).strip()) > 5]


def generate_questions_for_norm(session, norm_id: str) -> dict:
    sample = _sample_norm_content(session, norm_id)
    if not sample or (not sample.get("clauses") and not sample.get("actions")):
        return {"topical": [], "syntactical": []}
    body = _format_sample_for_prompt(sample)
    print(f"\n→ {norm_id} ({sample.get('official_id')})")

    # Topical
    try:
        out_topical = call_llm(
            "Образец документа:\n\n" + body + "\n\n"
            "Сгенерируйте 5 содержательных вопросов как JSON-массив строк.",
            system_prompt=_TOPICAL_SYSTEM,
            max_tokens=600, temperature=0.3, model_key="qwen_8b",
        )
        topical = _parse_json_list(out_topical)[:5]
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ topical LLM call failed: {e}")
        topical = []

    # Syntactical
    try:
        out_syn = call_llm(
            "Образец документа:\n\n" + body + "\n\n"
            "Сгенерируйте 5 структурных вопросов как JSON-массив строк.",
            system_prompt=_SYNTACTICAL_SYSTEM,
            max_tokens=600, temperature=0.3, model_key="qwen_8b",
        )
        syntactical = _parse_json_list(out_syn)[:5]
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ syntactical LLM call failed: {e}")
        syntactical = []

    print(f"  topical:     {len(topical)}")
    for q in topical:
        print(f"     - {q[:100]}")
    print(f"  syntactical: {len(syntactical)}")
    for q in syntactical:
        print(f"     - {q[:100]}")

    return {"topical": topical, "syntactical": syntactical}


def main() -> None:
    driver = GraphDatabase.driver("bolt://localhost:7688",
                                    auth=("neo4j", "construction123"))
    out = {"per_norm": {}, "topical": [], "syntactical": []}
    try:
        with driver.session() as session:
            norms = list(session.run("""
                MATCH (n:Norm) WHERE NOT coalesce(n.external, false)
                RETURN n.norm_id AS nid, n.official_id AS oid, n.is_izm AS is_izm
                ORDER BY n.is_izm, n.official_id
            """))
            for r in norms:
                nid = r["nid"]
                q = generate_questions_for_norm(session, nid)
                out["per_norm"][nid] = {
                    "official_id": r["oid"],
                    "is_izm": r["is_izm"],
                    **q,
                }
                out["topical"].extend(
                    {"q": x, "source": r["oid"]} for x in q["topical"]
                )
                out["syntactical"].extend(
                    {"q": x, "source": r["oid"]} for x in q["syntactical"]
                )
    finally:
        driver.close()

    # Validate: drop any question that the app's retriever returns 0 rows for —
    # those will produce "no answer" responses and confuse the user.
    print("\n=== validating against the graph (dropping unanswerable questions) ===")
    import importlib
    import sys as _sys
    import types as _types
    # Stub streamlit for the side-import in app_construction
    if "streamlit" not in _sys.modules:
        _fake = _types.ModuleType("streamlit")
        def _pt(*a, **kw):
            if a and callable(a[0]):
                return a[0]
            return lambda f: f
        _fake.cache_data = _fake.cache_resource = _pt
        _fake.set_page_config = lambda *a, **kw: None
        _sys.modules["streamlit"] = _fake
    app = importlib.import_module("app_construction")
    norms = app.list_norms(include_external=False)
    scope = [n["norm_id"] for n in norms]

    def _answerable(q: str) -> bool:
        return len(app._retrieve_for_free_form(q, scope)) > 0

    before_t, before_s = len(out["topical"]), len(out["syntactical"])
    out["topical"] = [x for x in out["topical"] if _answerable(x["q"])]
    out["syntactical"] = [x for x in out["syntactical"] if _answerable(x["q"])]
    for nid, blk in out.get("per_norm", {}).items():
        blk["topical"] = [q for q in blk.get("topical", []) if _answerable(q)]
        blk["syntactical"] = [q for q in blk.get("syntactical", []) if _answerable(q)]
    print(f"  topical:     {before_t} → {len(out['topical'])}")
    print(f"  syntactical: {before_s} → {len(out['syntactical'])}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n✓ wrote {OUT_PATH}")
    print(f"  totals: {len(out['topical'])} topical, {len(out['syntactical'])} syntactical")


if __name__ == "__main__":
    main()
