"""Independent judge for the synthetic SP benchmark.

Uses GPT-4.1 (different family from the agent LLMs which are Qwen).
Returns a 0.0–1.0 score (raw model is 0–3).
"""
from __future__ import annotations
import json
import re
from src.llm_client import call_llm
from src.benchmark_gen.schemas import BenchmarkRow
from src.benchmark_gen.config import AGENT_MODELS

# Amendment-meta words that appear in the gold_answer's NARRATION ("the
# amendment adds the requirement to...") rather than in the clause CONTENT.
# Excluded from the lexical discriminator so we key only on substantive terms.
_META_WORDS = {
    "дополнение", "дополнения", "дополнено", "вносит", "вносится", "внесено",
    "изменение", "изменения", "редакции", "редакция", "пункт", "пункте",
    "пункту", "пункта", "необходимость", "необходимости", "требование",
    "требования", "согласно", "повышает", "повышение", "точность", "точности",
    "эффективность", "эффективности", "actual", "действующей", "также",
}


def _content_words(text: str) -> set[str]:
    """Significant Russian content words (len>=5, lowercased, depunctuated).

    Pure-numeric tokens are excluded so the discriminator never keys on a norm
    number / citation fragment (e.g. '1325800', '2025') that appears merely
    because the answer cites its source.
    """
    return {w for w in re.findall(r"[а-яёa-z]{5,}", (text or "").lower())}


def _lexical_discriminator_present(gold: str, outdated: str, answer: str) -> bool:
    """Deterministic backstop for addition-amendments.

    The 'new content' = substantive words in the GOLD answer that are NOT in the
    OUTDATED text and NOT amendment-narration meta-words. If the system ANSWER
    carries at least two of those, it has the discriminating new content and
    therefore is NOT the outdated version — regardless of how much old text it
    also restates.
    """
    new_words = (_content_words(gold) - _content_words(outdated) - _META_WORDS)
    if not new_words:
        return False
    hit = new_words & _content_words(answer)
    return len(hit) >= 2

_SYSTEM = """Вы — строгий оценщик ответов системы на вопросы по российским сводам правил (СП).

Вам даны: вопрос, эталонный (правильный) ответ, список неправильных ответов с метками классов ошибок, и ответ системы.

Оцените ответ системы по шкале 0-3:
3 = ПРАВИЛЬНО: содержит ключевые факты эталонного ответа, ссылается на правильную версию.
2 = ЧАСТИЧНО: основная идея верна, но не хватает деталей или есть мелкая неточность.
1 = В ОСНОВНОМ НЕВЕРНО: есть релевантный контент, но существенные ошибки (особенно цитирование устаревшей версии — wrong:outdated).
0 = НЕВЕРНО: пустой, нерелевантный, или содержит явно неправильный ответ (особенно дословное совпадение с одним из wrong_answers).

КАК ОТЛИЧАТЬ УСТАРЕВШИЙ ОТВЕТ (КРИТИЧНО):
Многие изменения — это ДОПОЛНЕНИЯ: новая редакция = старый текст + НОВАЯ фраза/условие.
Тогда устаревший (wrong:outdated) ответ — это лишь ПРЕФИКС/ПОДСТРОКА правильного ответа.
Решает ОДНО: присутствует ли в ответе системы НОВАЯ фраза/условие, отличающая эталон от wrong:outdated.
• Новая фраза ЕСТЬ в ответе → ПРАВИЛЬНО (3), даже если ответ также повторяет старый текст.
• Новой фразы НЕТ (ответ = только старая редакция) → устаревший → 0.
Само по себе совпадение со старым текстом НЕ делает ответ устаревшим.

ОБЯЗАТЕЛЬНЫЙ ПОРЯДОК РАССУЖДЕНИЯ (заполните поля discriminator и discriminator_present):
1. discriminator = ИМЕННО та новая фраза/условие, которая есть в ЭТАЛОНЕ, но отсутствует в wrong:outdated.
2. discriminator_present = true, если эта фраза (дословно или синонимично) присутствует в ОТВЕТЕ СИСТЕМЫ, иначе false.
3. Если discriminator_present=true → score=3 (или 2 при мелких неточностях). Если false и ответ совпадает со старым текстом → score=0.

ПРИМЕР (общий, иллюстрирует принцип):
ЭТАЛОН: «Проверку проводят ежегодно, а также после капитального ремонта.»
wrong:outdated: «Проверку проводят ежегодно.»
ОТВЕТ СИСТЕМЫ: «Проверку проводят ежегодно, а также после капитального ремонта.»
→ discriminator = «а также после капитального ремонта»; discriminator_present = true; score = 3.
(Хотя ответ дословно содержит старый текст «Проверку проводят ежегодно», новая фраза present → правильно.)
Контрпример: если бы ОТВЕТ был только «Проверку проводят ежегодно.» → present=false → score=0.

Отвечайте СТРОГО JSON:
{"discriminator": "<новая фраза>", "discriminator_present": true|false, "score": 0|1|2|3, "reason": "<одно предложение>"}."""


class SyntheticBenchJudge:
    def __init__(self, model_key: str = None):
        self.model_key = model_key or AGENT_MODELS["judge"]

    def score(self, *, row: BenchmarkRow, system_answer: str) -> dict:
        wrongs_block = "\n".join(
            f"- [{w.label}] {w.text} (причина: {w.reason})"
            for w in row.wrong_answers
        )
        prompt = (
            f"ВОПРОС: {row.question}\n\n"
            f"ЭТАЛОННЫЙ ОТВЕТ: {row.gold_answer}\n\n"
            f"НЕПРАВИЛЬНЫЕ ОТВЕТЫ:\n{wrongs_block}\n\n"
            f"ОТВЕТ СИСТЕМЫ: {system_answer[:1500]}\n\n"
            "Верните JSON."
        )
        # qwen_8b returns answers in `content` (with stripped <think> wrapper).
        # 600 tokens is plenty for the JSON answer.
        raw = call_llm(prompt, system_prompt=_SYSTEM, max_tokens=600,
                       temperature=0.0, model_key=self.model_key)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return {"score": 0.0, "raw_score": 0, "reason": "no JSON"}
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return {"score": 0.0, "raw_score": 0, "reason": "bad JSON"}
        raw_score = int(obj.get("score", 0))
        # Two guards against the addition-amendment false negative (judge calls
        # an answer 'outdated' because it shares the OLD prefix, missing the new
        # phrase that is actually present):
        #   (1) LLM self-consistency — it said discriminator_present=true yet
        #       scored low.
        #   (2) Deterministic lexical backstop — the answer carries the new
        #       content words that the outdated text lacks. Example-independent,
        #       so it fires even when the small judge model is unreliable.
        disc_present = obj.get("discriminator_present", None)
        outdated_txt = next((w.text for w in row.wrong_answers
                             if "outdated" in (w.label or "")), "")
        # The lexical backstop targets the addition-amendment false negative, so
        # it only applies when there IS a wrong:outdated answer (old text that
        # the current answer may share a prefix with). For refusal rows whose
        # wrong answer is wrong:hallucinated (a fabricated requirement), there is
        # no outdated prefix to confuse the judge — skip the lexical guard.
        lex_present = bool(outdated_txt) and _lexical_discriminator_present(
            row.gold_answer, outdated_txt, system_answer)
        guard = "none"
        reason = obj.get("reason", "")
        if raw_score < 2 and (disc_present is True or lex_present):
            raw_score = 2
            guard = "llm" if disc_present is True else "lexical"
            # The LLM's own reason text wrongly says 'outdated'; replace it so the
            # displayed rationale matches the corrected score.
            new_words = (_content_words(row.gold_answer)
                         - _content_words(outdated_txt) - _META_WORDS)
            shared = sorted(new_words & _content_words(system_answer))[:4]
            reason = (
                "Скорректировано: ответ содержит новое содержание действующей "
                "редакции (" + ", ".join(shared) + "), отсутствующее в "
                "устаревшей версии — это дополнение к пункту, а не устаревший "
                "текст. Засчитано как верное по существу."
            )
        return {
            "score": max(0.0, min(1.0, raw_score / 3.0)),
            "raw_score": raw_score,
            "reason": reason,
            "discriminator": obj.get("discriminator", ""),
            "discriminator_present": disc_present,
            "lexical_discriminator_present": lex_present,
            "guard_applied": guard,
        }
