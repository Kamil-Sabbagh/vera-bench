"""A3 — Validator.

Given a (question, change_spec), judge whether the question is:
  - well-formed Russian
  - unambiguous (one defensible answer)
  - in scope (the changed clause is actually the natural target)
  - the right type (matches spec.question_type)

Returns PASS / REJECT with a one-line reason.
"""
from __future__ import annotations
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import ChangeSpec
from src.benchmark_gen.config import AGENT_MODELS


class ValidatorAgent(Agent):
    name = "validator"
    model_key = AGENT_MODELS["validator"]
    max_tokens = 200
    temperature = 0.0
    system_prompt = (
        "Вы — рецензент тест-вопросов для бенчмарка. Будьте СНИСХОДИТЕЛЬНЫ. "
        "Получите вопрос и спецификацию изменения. Оцените: "
        "(1) вопрос на русском языке и грамматически корректен, "
        "(2) однозначен — у него один разумный ответ, "
        "(3) разумно соответствует своему типу. "
        "Типы вопросов (КРИТЕРИИ МЯГКИЕ — если вопрос ОЧЕВИДНО подходит, ставьте PASS): "
        "  temporal — спрашивает о действующей версии, сравнении версий, "
        "      ИЛИ о том, 'что говорит документ сейчас' (любой вопрос про норму "
        "      без явной даты считается temporal, т.к. предполагает самую свежую версию); "
        "  cross_reference — упоминает связь между двумя нормами; "
        "  topical_current — спрашивает 'каковы текущие требования к X'; "
        "  syntactical — про структуру (разделы, нумерация); "
        "  refusal — спрашивает о том, что НЕТ в корпусе. "
        "ОТКЛОНЯЙТЕ ТОЛЬКО если вопрос: бессмысленный, не на русском, "
        "противоречит спецификации, или явно невозможно ответить. "
        "Не отклоняйте за стилистические нюансы или 'не идеальное' соответствие типу. "
        "Отвечайте СТРОГО валидным JSON: "
        '{"verdict":"PASS"|"REJECT","reason":"<одно предложение>"}.'
    )

    def build_user_prompt(self, *, question: str, spec: ChangeSpec) -> str:
        return (
            f"ВОПРОС: {question}\n\n"
            f"СПЕЦИФИКАЦИЯ ИЗМЕНЕНИЯ:\n"
            f"- норма: {spec.target_norm}, пункт: {spec.target_clause}\n"
            f"- тип изменения: {spec.change_type}\n"
            f"- тип вопроса: {spec.question_type}\n"
            f"- суть: {spec.rationale}\n\n"
            "Верните JSON."
        )
