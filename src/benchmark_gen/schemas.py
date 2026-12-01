"""Pydantic schemas for the synthetic benchmark generation pipeline.

ChangeSpec  — the Editor's output: what change to introduce.
BenchmarkRow — final benchmark row with gold + labeled wrong answers + provenance.
WrongAnswer — a wrong answer with reason + label class.
AgentResult  — wrapper around any agent's response: ok/error + retry info.
PipelineState — manager checkpoint for resume.
"""
from __future__ import annotations
from typing import Literal, Optional, Any
from pydantic import BaseModel, Field

ChangeType = Literal[
    "amend_replace",      # Изм: replace text in пункт
    "amend_add",          # Изм: add new пункт
    "amend_delete",       # Изм: delete пункт
    "reissue_split",      # full re-issue: пункт split into two
    "reissue_merge",      # full re-issue: two пунктs merged into one
    "reissue_renumber",   # full re-issue: same content, new number
]

QuestionType = Literal[
    "temporal",            # asks v1 vs v2 disambiguation
    "cross_reference",     # СП X cites СП Y
    "topical_current",     # "what's the rule today?" — most recent version
    "syntactical",         # structural / metadata
    "refusal",             # answer not in corpus, or was deleted
]


class ChangeSpec(BaseModel):
    """The Editor's output: which clause to change and how."""

    change_id: str
    change_type: ChangeType
    target_norm: str
    target_clause: str
    old_text_snippet: str
    new_text_snippet: str
    rationale: str
    question_type: QuestionType
    # Optional fields for re-issue mode
    reissue_new_norm: Optional[str] = None  # e.g. "sp_54_13330_2025" (synthetic)


class WrongAnswer(BaseModel):
    """A wrong answer with a label classifying the kind of error."""

    text: str
    reason: str
    label: Literal[
        "wrong:outdated",
        "wrong:wrong_norm",
        "wrong:hallucinated",
        "wrong:deleted",
    ]


class BenchmarkRow(BaseModel):
    """One benchmark question with gold answer and labeled wrong answers."""

    row_id: str
    change_id: str
    question: str
    question_type: QuestionType
    gold_clause_id: str
    gold_answer: str
    wrong_answers: list[WrongAnswer] = Field(default_factory=list)
    source_norm: str
    generator_chain_version: str = "v1"
    notes: str = ""


class AgentResult(BaseModel):
    """Uniform return type for every pipeline agent."""

    ok: bool
    # payload shape varies by agent (ChangeSpec dict, question dict, gold-answer dict, ...)
    payload: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""
    error: Optional[str] = None
    attempts: int = 1


class PipelineState(BaseModel):
    """Manager checkpoint for resume across runs."""

    completed_change_ids: list[str] = Field(default_factory=list)
    failed_change_ids: list[str] = Field(default_factory=list)
    next_change_index: int = 0
    taxonomy_counts: dict[str, int] = Field(default_factory=dict)
