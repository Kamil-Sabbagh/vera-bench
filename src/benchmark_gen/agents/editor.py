"""A0 — Editor.

Given a sample of real clauses from the source corpus and a target
(question_type, change_type), decide which clause to change and how.
Outputs a ChangeSpec.
"""
from __future__ import annotations
import json
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import ChangeSpec
from src.benchmark_gen.config import AGENT_MODELS


class EditorAgent(Agent):
    name = "editor"
    model_key = AGENT_MODELS["editor"]
    max_tokens = 800
    temperature = 0.7
    system_prompt = (
        "Вы — редактор-эксперт по российским сводам правил (СП). "
        "Ваша задача: выбрать один реальный пункт и предложить синтетическое "
        "изменение в нём, имитирующее реальную поправку или переиздание. "
        "Отвечайте СТРОГО валидным JSON без какого-либо текста до или после."
    )

    def build_user_prompt(self, *, real_clauses: list[dict],
                          target_question_type: str,
                          target_change_type: str,
                          change_id: str = "chg_auto") -> str:
        clauses_block = "\n".join(
            f"- [{c['norm_id']} · {c['local_id']}] {c['text'][:240]}"
            for c in real_clauses
        )
        return (
            f"РЕАЛЬНЫЕ ПУНКТЫ ИЗ КОРПУСА:\n{clauses_block}\n\n"
            f"ЦЕЛЕВОЙ ТИП ВОПРОСА: {target_question_type}\n"
            f"ЦЕЛЕВОЙ ТИП ИЗМЕНЕНИЯ: {target_change_type}\n\n"
            "Выберите ОДИН пункт и предложите изменение. Верните JSON "
            "со следующими полями: change_id, change_type, target_norm, "
            "target_clause, old_text_snippet, new_text_snippet, rationale, "
            "question_type, reissue_new_norm (только для re-issue). "
            f"Используйте change_id='{change_id}'. "
            f"change_type должен быть '{target_change_type}'. "
            f"question_type должен быть '{target_question_type}'.\n"
            "КРИТИЧНО: target_norm копируйте ДОСЛОВНО из идентификатора "
            "в квадратных скобках (например 'sp_54_13330_2016'). "
            "НЕ преобразуйте в 'СП 54.13330.2016' — сохраните snake_case."
        )

    def parse_response(self, raw: str) -> dict:
        obj = super().parse_response(raw)
        # Validate it can become a ChangeSpec — raises on failure → retry.
        ChangeSpec.model_validate(obj)
        return obj
