"""A2 — Questioner.

Generate a natural-language Russian question that should retrieve the
NEW version of the changed clause. CRITICAL: this agent receives the
ChangeSpec only — NEVER the Drafter's text — so its question cannot
mirror the synthetic surface form.
"""
from __future__ import annotations
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import ChangeSpec
from src.benchmark_gen.config import AGENT_MODELS

_QT_GUIDE = {
    "temporal": (
        "вопрос должен явно или неявно требовать сравнения версий "
        "(например: 'согласно действующей редакции', 'по состоянию на 2025 год')"
    ),
    "cross_reference": (
        "вопрос должен ссылаться на изменённый пункт из другого документа "
        "(например: 'на какой пункт СП 54 ссылается СП 1.13130')"
    ),
    "topical_current": (
        "вопрос задаёт текущее (самое свежее) требование без явной даты"
    ),
    "syntactical": (
        "вопрос о структуре документа: 'какие подразделы есть', 'сколько пунктов', "
        "'к какому разделу относится'"
    ),
    "refusal": (
        "вопрос о требованиях, которые БЫЛИ УДАЛЕНЫ или НЕ СУЩЕСТВУЮТ в корпусе — "
        "правильный ответ должен быть 'нет в корпусе'"
    ),
}


class QuestionerAgent(Agent):
    name = "questioner"
    model_key = AGENT_MODELS["questioner"]
    max_tokens = 400
    temperature = 0.7
    system_prompt = (
        "Вы — составитель вопросов для бенчмарка по российским нормативам. "
        "На основе ОПИСАНИЯ ИЗМЕНЕНИЯ (не самого изменённого текста!) "
        "сформулируйте естественный вопрос на русском языке, ответом "
        "на который должен быть новый (или, для refusal, отсутствующий) текст. "
        "Отвечайте СТРОГО валидным JSON с полями question и question_type."
    )

    def build_user_prompt(self, *, spec: ChangeSpec) -> str:
        guide = _QT_GUIDE.get(spec.question_type, "")
        return (
            f"ОПИСАНИЕ ИЗМЕНЕНИЯ (НЕ КОПИРУЙТЕ НОВЫЙ ТЕКСТ ДОСЛОВНО):\n"
            f"- норма: {spec.target_norm}\n"
            f"- пункт: {spec.target_clause}\n"
            f"- тема изменения: {spec.rationale}\n"
            f"- тип изменения: {spec.change_type}\n\n"
            f"ТИП ВОПРОСА: {spec.question_type}\n"
            f"ИНСТРУКЦИЯ ПО ТИПУ: {guide}\n\n"
            "ВАЖНО ДЛЯ ОДНОЗНАЧНОСТИ: вопрос должен ОДНОЗНАЧНО указывать на этот "
            "конкретный пункт — иначе на него подойдёт множество других пунктов. "
            f"Для этого ЯВНО упомяните пункт {spec.target_clause} и/или обозначение "
            "норматива, ЛИБО используйте узкие, отличительные термины темы пункта. "
            "Для temporal/topical спрашивайте про ДЕЙСТВУЮЩУЮ (самую свежую) "
            "редакцию. НЕ раскрывайте новый текст ответа. Верните JSON."
        )
