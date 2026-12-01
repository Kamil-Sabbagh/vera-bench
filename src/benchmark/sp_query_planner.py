"""Russian-SP query planner — mirrors src/rag/planner.py for the Russian
construction-standards corpus.

Classification by regex (same as Brazilian flow, just Russian patterns):
  - POINT_IN_TIME : explicit norm + clause + (optional date / version)
                    Example: "Какова редакция пункта 5.8 в СП 54.13330.2022?"
  - PROVENANCE    : asks WHICH amendment, or HISTORY, or WHEN-changed
                    Example: "Какое Изменение изменило пункт 5.8 СП 54?"
  - SEMANTIC      : no structural refs found → falls through to topical
                    hierarchical descent
  - HYBRID        : structural refs + date but no explicit clause id

Output: SPQueryPlan with target_norm / target_local_id / target_date /
        amendment_number / semantic_query / use_active_only fields.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, Optional


class QueryType(Enum):
    POINT_IN_TIME = "point_in_time"
    PROVENANCE    = "provenance"
    SEMANTIC      = "semantic"
    HYBRID        = "hybrid"


@dataclass
class SPQueryPlan:
    query_type:       QueryType
    original_query:   str
    target_norm:      Optional[str] = None   # "sp_54_13330_2022"
    target_local_id:  Optional[str] = None   # "5.8"
    target_date:      Optional[date] = None  # for POINT_IN_TIME
    amendment_number: Optional[int] = None   # for PROVENANCE
    semantic_query:   Optional[str] = None
    use_active_only:  bool = True            # set False if target_date present
    wants_diff:       bool = False           # "how did X change vs previous edition?"
    metadata:         Dict = field(default_factory=dict)


# ─── Russian-aware regex patterns ────────────────────────────────────────────

# Norm by "official" form: СП 54.13330.2022  /  СП 54.13330  /  СП 54
# Also accept the snake_case norm_id used in the benchmark: sp_54_13330_2022
_NORM_PATTERNS = [
    # СП 54.13330.2022 (or .2024 etc.) — strictest, captures full identifier
    re.compile(r"\bС[Пп]\s*(\d+)\.(\d+)\.(\d{4})\b"),
    # СП 54.13330 (no year)
    re.compile(r"\bС[Пп]\s*(\d+)\.(\d+)\b"),
    # snake_case sp_54_13330_2022 (or shorter)
    re.compile(r"\bsp_(\d+)(?:_(\d+))?(?:_(\d{4}))?\b", re.IGNORECASE),
    # Bare "СП 54" (short)
    re.compile(r"\bС[Пп]\s*(\d+)\b"),
]

# пункт N.M  /  пункта 5.8  /  п. 5.8  /  п.5.8.1  /  раздел 7  /  разделе 7
_CLAUSE_PATTERNS = [
    re.compile(r"\bпункт[еаоуы]?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE),
    re.compile(r"\bп\.\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE),
    re.compile(r"\bраздел[еаыу]?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE),
    re.compile(r"\bподраздел[еаыу]?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE),
    re.compile(r"\bподпункт[еаыу]?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE),
]

# Date / version hints
_DATE_PATTERNS = [
    # "по состоянию на 2025", "по состоянию на 2025 год"
    re.compile(r"\bпо\s+состоянию\s+на\s+(\d{4})\b", re.IGNORECASE),
    # "в 2022 году"
    re.compile(r"\bв\s+(\d{4})\s*год", re.IGNORECASE),
    # "редакция 2022", "редакции 2022"
    re.compile(r"\bредакц[ииияю]+\s+(\d{4})\b", re.IGNORECASE),
    # ISO date
    re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
]

# "действующая редакция" / "текущая редакция" / "актуальная редакция"
_ACTIVE_PATTERNS = [
    re.compile(r"\bдействующ[аеиоуыяею]+\s+редакц", re.IGNORECASE),
    re.compile(r"\bтекущ[аеиоуыяею]+\s+редакц", re.IGNORECASE),
    re.compile(r"\bактуальн[аеиоуыяею]+\s+редакц", re.IGNORECASE),
    re.compile(r"\bна\s+сегодняшний\s+день\b", re.IGNORECASE),
]

# Provenance markers: "какое изменение", "когда изменили", "история", "что было до изменения"
_PROVENANCE_PATTERNS = [
    re.compile(r"\bкак(?:ое|ая|ой|ие)?\s+(?:изменени[ея])\b", re.IGNORECASE),
    re.compile(r"\bкогда\s+(?:был[оа]|изменил[оис])", re.IGNORECASE),
    re.compile(r"\bистори[ия]\s+(?:изменени|редакц)", re.IGNORECASE),
    re.compile(r"\bдо\s+изменени[ея]\b", re.IGNORECASE),
    re.compile(r"\bпосле\s+Изм", re.IGNORECASE),
    re.compile(r"\bпри\s+изменени", re.IGNORECASE),
    re.compile(r"\bкаким\s+(?:актом|документом|изменением)", re.IGNORECASE),
]

# Amendment number: "Изм. № 1", "Изменение № 1", "Изменение 1", "Изменением № 1"
_AMENDMENT_PATTERNS = [
    re.compile(r"\bИзм(?:енени[еюм])?\.?\s*№?\s*(\d+)\b", re.IGNORECASE),
]

# Diff / comparison markers: "как изменились ... по сравнению с предыдущей редакцией",
# "что изменилось", "чем отличается от прежней версии". These ask for the DELTA
# between the current and a prior version — so retrieval must surface BOTH the
# active version and its superseded predecessor, not active-only.
_DIFF_PATTERNS = [
    re.compile(r"\bкак\s+(?:именно\s+)?(?:изменил|поменял|менял)", re.IGNORECASE),
    re.compile(r"\bчто\s+изменил", re.IGNORECASE),
    re.compile(r"\bпо\s+сравнению\s+с\s+(?:предыдущ|прежн|прошл|стар|ранн)", re.IGNORECASE),
    re.compile(r"\bчем\s+отлича[ею]тся\s+от\s+(?:предыдущ|прежн|прошл|стар)", re.IGNORECASE),
    re.compile(r"\bотличие[мя]?\s+от\s+(?:предыдущ|прежн|прошл|стар)", re.IGNORECASE),
]


def _build_norm_id(groups: tuple, source_pattern_idx: int) -> Optional[str]:
    """Convert regex groups → 'sp_X[_Y[_YYYY]]' norm_id format."""
    if source_pattern_idx == 0:  # СП X.Y.YYYY
        return f"sp_{groups[0]}_{groups[1]}_{groups[2]}"
    if source_pattern_idx == 1:  # СП X.Y
        return f"sp_{groups[0]}_{groups[1]}"
    if source_pattern_idx == 2:  # sp_X[_Y[_YYYY]]
        parts = [g for g in groups if g]
        return "sp_" + "_".join(parts)
    if source_pattern_idx == 3:  # СП X (short)
        return f"sp_{groups[0]}"
    return None


class SPQueryPlanner:
    """Classify a Russian-SP query and extract structural references."""

    def plan(self, query: str) -> SPQueryPlan:
        target_norm     = self._extract_norm(query)
        target_local_id = self._extract_clause(query)
        target_date     = self._extract_date(query)
        amendment_num   = self._extract_amendment(query)
        is_provenance   = self._is_provenance(query)
        is_active_hint  = any(p.search(query) for p in _ACTIVE_PATTERNS)
        wants_diff      = any(p.search(query) for p in _DIFF_PATTERNS)

        # Classify
        if is_provenance or amendment_num is not None:
            qt = QueryType.PROVENANCE
        elif target_norm and target_local_id and target_date:
            qt = QueryType.POINT_IN_TIME
        elif target_norm and target_local_id:
            # Norm + clause but no explicit date → use active version
            qt = QueryType.POINT_IN_TIME
        elif target_date and (target_norm or target_local_id):
            qt = QueryType.HYBRID
        elif target_norm:
            # Norm named but no clause → norm-scoped POINT_IN_TIME
            # (Case C in retriever — keyword-filtered active clauses of norm)
            qt = QueryType.POINT_IN_TIME
        elif target_local_id:
            # Clause named but no norm → search across all norms for that lid
            qt = QueryType.POINT_IN_TIME
        else:
            qt = QueryType.SEMANTIC

        use_active = (target_date is None) or is_active_hint

        return SPQueryPlan(
            query_type=qt,
            original_query=query,
            target_norm=target_norm,
            target_local_id=target_local_id,
            target_date=target_date,
            amendment_number=amendment_num,
            semantic_query=self._clean_for_semantic(query),
            use_active_only=use_active,
            wants_diff=wants_diff,
            metadata={
                "has_norm":       target_norm is not None,
                "has_clause":     target_local_id is not None,
                "has_date":       target_date is not None,
                "has_amendment":  amendment_num is not None,
                "active_hint":    is_active_hint,
                "wants_diff":     wants_diff,
            },
        )

    # ── extractors ─────────────────────────────────────────────────────────

    def _extract_norm(self, q: str) -> Optional[str]:
        for idx, pat in enumerate(_NORM_PATTERNS):
            m = pat.search(q)
            if m:
                nid = _build_norm_id(m.groups(), idx)
                if nid:
                    return nid.lower()
        return None

    def _extract_clause(self, q: str) -> Optional[str]:
        for pat in _CLAUSE_PATTERNS:
            m = pat.search(q)
            if m:
                return m.group(1)
        return None

    def _extract_date(self, q: str) -> Optional[date]:
        for pat in _DATE_PATTERNS:
            m = pat.search(q)
            if not m:
                continue
            g = m.groups()
            if len(g) == 1:           # year only
                try:
                    return date(int(g[0]), 7, 1)
                except ValueError:
                    continue
            elif len(g) == 3:          # full ISO
                try:
                    return date(int(g[0]), int(g[1]), int(g[2]))
                except ValueError:
                    continue
        return None

    def _extract_amendment(self, q: str) -> Optional[int]:
        for pat in _AMENDMENT_PATTERNS:
            m = pat.search(q)
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    continue
        return None

    def _is_provenance(self, q: str) -> bool:
        return any(p.search(q) for p in _PROVENANCE_PATTERNS)

    def _clean_for_semantic(self, q: str) -> str:
        s = q
        for pat in _DATE_PATTERNS + _AMENDMENT_PATTERNS:
            s = pat.sub("", s)
        return s.strip()
