"""A1 — Drafter.

Given a ChangeSpec, write the synthetic Russian SP document text
(either an Изменение or a full re-issue doc). The output is plain
Russian SP-style prose with the proper register/boilerplate.

Output is a JSON with: title, preamble, body, doc_type.
"""
from __future__ import annotations
from src.benchmark_gen.agents.base import Agent
from src.benchmark_gen.schemas import ChangeSpec
from src.benchmark_gen.config import AGENT_MODELS

_AMEND_VERBS = {
    "amend_replace": "изложить в следующей редакции",
    "amend_add":     "дополнить пунктом",
    "amend_delete":  "признать утратившим силу",
}


class DrafterAgent(Agent):
    name = "drafter"
    model_key = AGENT_MODELS["drafter"]
    max_tokens = 1200
    temperature = 0.6
    system_prompt = (
        "Вы — редактор нормативных документов Минстроя России. "
        "Ваша задача: написать синтетический документ в официальном стиле "
        "российских сводов правил. Соблюдайте характерный канцелярский "
        "стиль, нумерацию пунктов и стандартные формулировки. "
        "Отвечайте СТРОГО валидным JSON с полями title, preamble, body, doc_type."
    )

    def build_user_prompt(self, *, spec: ChangeSpec) -> str:
        is_reissue = spec.change_type.startswith("reissue_")
        if is_reissue:
            instr = (
                "Напишите фрагмент НОВОЙ РЕДАКЦИИ свода правил, в которой "
                f"пункт {spec.target_clause} нормы {spec.target_norm} "
                f"переработан согласно операции '{spec.change_type}'. "
                "Поле doc_type должно быть 'reissue'. "
            )
        else:
            verb = _AMEND_VERBS.get(spec.change_type, "изменить")
            instr = (
                f"Напишите ОДИН пункт официального документа 'Изменение' "
                f"к {spec.target_norm}. В body укажите, что пункт "
                f"{spec.target_clause} следует {verb} согласно описанию ниже. "
                "Поле doc_type должно быть 'amendment'. "
            )
        return (
            f"СПЕЦИФИКАЦИЯ ИЗМЕНЕНИЯ:\n"
            f"- норма: {spec.target_norm}\n"
            f"- пункт: {spec.target_clause}\n"
            f"- старый текст: {spec.old_text_snippet}\n"
            f"- новый текст: {spec.new_text_snippet}\n"
            f"- обоснование: {spec.rationale}\n\n"
            f"{instr}\n"
            "Используйте формулировку 'Утверждено приказом Минстроя России "
            "от <дата> № <номер>'. Верните JSON."
        )
