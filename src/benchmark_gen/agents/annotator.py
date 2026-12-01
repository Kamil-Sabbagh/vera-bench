"""A4 — Annotator.

Given (question, change_spec), produce:
  - gold_clause_id        : stable id of the clause the system should retrieve
  - gold_answer           : verbatim or short paraphrase of new text
  - wrong_answers[]       : labeled wrong answers including 'wrong:outdated'
                            (the OLD text, which is now superseded)

Labels:
  - wrong:outdated     — text from a superseded version
  - wrong:wrong_norm   — plausible answer but from the wrong document
  - wrong:hallucinated — fabricated value never in the corpus
  - wrong:deleted      — text that was deleted and should not be returned
"""
from __future__ import annotations
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import ChangeSpec
from src.benchmark_gen.config import AGENT_MODELS


class AnnotatorAgent(Agent):
    name = "annotator"
    model_key = AGENT_MODELS["annotator"]
    max_tokens = 800
    temperature = 0.2
    system_prompt = (
        "Вы — аннотатор бенчмарка. По заданному вопросу и спецификации "
        "изменения определите: правильный ответ (новая версия), и список "
        "неправильных ответов с метками классов ошибок.\n\n"
        "ДОПУСТИМЫЕ МЕТКИ (используйте ТОЛЬКО эти строки): "
        "'wrong:outdated', 'wrong:wrong_norm', 'wrong:hallucinated', 'wrong:deleted'.\n\n"
        "Для каждого изменения с типом amend_replace или reissue_* "
        "ОБЯЗАТЕЛЬНО включайте старый текст с меткой 'wrong:outdated'.\n\n"
        "Отвечайте СТРОГО валидным JSON. Пример формата:\n"
        '{\n'
        '  "gold_clause_id": "sp_54_13330_2016#5.8_v2",\n'
        '  "gold_answer": "2.5 м (после Изм.)",\n'
        '  "wrong_answers": [\n'
        '    {"text": "2.7 м", "reason": "old value before amendment", "label": "wrong:outdated"}\n'
        '  ]\n'
        '}\n'
        "ВАЖНО: каждый элемент wrong_answers ОБЯЗАН содержать все три поля: text, reason, label."
    )

    def build_user_prompt(self, *, question: str, spec: ChangeSpec) -> str:
        return (
            f"ВОПРОС: {question}\n\n"
            f"СПЕЦИФИКАЦИЯ ИЗМЕНЕНИЯ:\n"
            f"- норма: {spec.target_norm}, пункт: {spec.target_clause}\n"
            f"- тип изменения: {spec.change_type}\n"
            f"- старый текст: {spec.old_text_snippet}\n"
            f"- новый текст: {spec.new_text_snippet}\n"
            f"- суть: {spec.rationale}\n\n"
            "Сформируйте gold_clause_id в формате "
            f"'{spec.target_norm}#{spec.target_clause}_v2' для амендмента или "
            "'<reissue_new_norm>#<clause>' для re-issue. "
            "Минимум 1 элемент в wrong_answers со старым текстом и label='wrong:outdated'. "
            "Верните JSON."
        )
