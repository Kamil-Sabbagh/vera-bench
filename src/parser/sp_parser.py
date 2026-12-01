"""Parser for Russian СП (Свод правил) construction-standard OCR markdown.

Reads a single .mmd file produced by `src/ingestion/sber_ocr.py` and emits a
structured representation suitable for ingestion into the SAT-Graph-RAG /
TAPIR Neo4j schema:

  ParsedDocument(
      norm:    NormMetadata          # title, official_id, approval_date, supersedes
      tree:    list[Component]        # hierarchical tree (раздел/подраздел/пункт/...)
      refs:    list[CrossRef]         # external СП/ГОСТ references (от Нормативные ссылки)
      izm_ops: list[AmendmentOp]      # only for Izm-N-k-... files
  )

The amendment-operation extractor relies on the closed verb vocabulary
observed by the applicability assessment:

    {"Изложить в новой редакции",
     "Дополнить пунктом", "Дополнить абзацем",
     "Заменить слова", "Исключить"}

For non-Izm files this list is empty.

Usage::

    from src.parser.sp_parser import parse_sp_document

    parsed = parse_sp_document("Construction_Documents/ocr/SP-54.mmd")
    print(parsed.norm.official_id)         # 'СП 54.13330.2022'
    print(parsed.tree[0].id)                # '1' (раздел 1)
    print(len(parsed.refs))                  # cross-doc citation count
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Component:
    """A single hierarchical unit within a СП document.

    ``id`` is the dotted-numeric identifier exactly as it appears in the
    document ('5', '5.4', '5.4.2', '5.4.2.1', 'А.1', 'Б.2.3'). For appendix
    sections the id is prefixed by the appendix letter (Cyrillic).
    """
    id: str
    title: str
    level: int                              # 1 = раздел, 2 = подраздел, ...
    text: str = ""                          # body text (everything up to the next heading at same-or-higher level)
    parent_id: Optional[str] = None
    children: list["Component"] = field(default_factory=list)
    page: Optional[int] = None              # # Page N marker we were inside when this heading appeared
    is_appendix: bool = False               # True if id starts with Приложение letter


@dataclass
class CrossRef:
    """A reference to an external document (gathered from `Нормативные ссылки`).

    ``raw`` is the line as it appeared. ``target_id`` is the canonical form we
    extracted; ``year`` is the edition year if specified. Both can be None if
    the regex didn't recognise the line — useful for surfacing parsing gaps.
    """
    raw: str
    target_id: Optional[str] = None         # e.g. 'СП 14.13330'
    year: Optional[int] = None              # e.g. 2018
    title_snippet: Optional[str] = None     # human-readable name fragment
    has_amendments: bool = False            # 'с изм. № 1', 'с изм. № 1, № 2', ...


@dataclass
class AmendmentOp:
    """A single amendment operation extracted from an Izm-к-СП-N.mmd file.

    Maps to a TAPIR ``Action`` node + a ``RESULTED_IN`` edge to one or more
    ``Component`` ids.
    """
    target_clause: str                      # 'Пункт 4.2.6' / 'Раздел 6' / 'Приложение А, А.1'
    target_component_id: Optional[str]      # '4.2.6' / '6' / 'А.1' — resolved from target_clause
    op: str                                 # one of: 'replace', 'add_clause', 'add_paragraph', 'replace_words', 'delete'
    new_text: str = ""                      # the replacement / addition text
    old_text: str = ""                      # for replace_words: the words being replaced
    raw: str = ""                           # the matched span for traceability


@dataclass
class NormMetadata:
    """Document-level metadata."""
    title: str                              # 'СП 54.13330.2022 «Здания жилые многоквартирные»'
    official_id: Optional[str] = None       # 'СП 54.13330.2022' (canonical)
    approval_date: Optional[date] = None    # date of MIN-STROY приказ
    effective_date: Optional[date] = None   # 'через 6 месяцев' date if announced
    supersedes: Optional[str] = None        # 'СП 54.13330.2016'
    is_izm: bool = False                    # True if this is an Izm-k-... file
    izm_number: Optional[int] = None        # 1, 2, 3, ... if is_izm
    izm_targets: Optional[str] = None       # 'СП 54.13330.2016' for Izm files


@dataclass
class ParsedDocument:
    file: Path
    norm: NormMetadata
    tree: list[Component]                   # top-level раздел list
    refs: list[CrossRef]
    izm_ops: list[AmendmentOp] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Regexes
# ─────────────────────────────────────────────────────────────────────────────

# Heading at any level (1-6). 'N', 'N.M', 'N.M.K', etc. Followed by Cyrillic text.
# Anchored at start-of-line; tolerates trailing whitespace/tabs from OCR.
_HEADING_RX = re.compile(
    r"^(?P<id>\d+(?:\.\d+){0,5})\s+(?P<title>[А-ЯЁ][^\n]+?)\s*$",
    re.MULTILINE,
)

# Appendix heading: 'А.1 ...' or 'Приложение А ...'
_APPENDIX_HEAD_RX = re.compile(
    r"^(?P<letter>[А-ЯЁ])\.?(?P<rest>\d+(?:\.\d+)*)?\s+(?P<title>[А-ЯЁ][^\n]+?)\s*$",
    re.MULTILINE,
)
_APPENDIX_DECLARATION_RX = re.compile(
    r"^Приложение\s+(?P<letter>[А-ЯЁ])\b[^\n]*",
    re.MULTILINE,
)

# Markdown emphasis around a whole heading line, e.g. SberOCR renders section
# headings as **7.12 Метод ...** (bold) or *...* (italic). The heading regexes
# are anchored at a leading DIGIT/letter, so a leading '**' makes them miss the
# heading entirely — the heading then gets absorbed into the previous clause's
# body and its real local_id is lost (the bug behind clauses like 7.12 being
# stored as 7.11.14). Strip surrounding emphasis + whitespace before matching.
def _strip_emphasis(line: str) -> str:
    """Remove leading/trailing markdown emphasis (**bold**, *italic*, __x__) and
    surrounding whitespace so a heading line matches the heading regexes."""
    s = line.strip()
    # Strip matched leading/trailing bold/italic markers (one pass is enough for
    # the **...** / *...* / __...__ forms OCR produces).
    for mark in ("***", "**", "*", "___", "__", "_"):
        if s.startswith(mark) and s.endswith(mark) and len(s) > 2 * len(mark):
            s = s[len(mark):-len(mark)].strip()
            break
    else:
        # Leading-only emphasis (rare OCR artifact): drop a leading run of * or _.
        s = s.lstrip("*_ \t")
    return s


# Definition entries inside the "Термины и определения" section. They are NOT
# matched by _HEADING_RX because the term after the id is lowercase (e.g.
# "3.1.1 горячая зона: …") or the id sits alone on its line with the term on the
# next line (e.g. "3.1.12" ⏎ "электрогенераторная установка: …"). We require an
# id of depth >= 3 (>= 2 dots) so section ids like "3.1" and page numbers never
# match. Only applied while inside the terms section (see _collect_headings).
_DEF_ENTRY_RX = re.compile(r"^(?P<id>\d+(?:\.\d+){2,})(?:\s+(?P<rest>\S.*))?$")

# A heading whose title names the terms-and-definitions section, used to switch
# definition-entry detection on.
_TERMS_TITLE_RX = re.compile(r"термин", re.IGNORECASE)

# Page marker from SberOCR
_PAGE_RX = re.compile(r"^#\s+Page\s+(?P<n>\d+)\s*$", re.MULTILINE)

# Document-id patterns: 'СП 54.13330.2022', 'СП 54.13330', 'СНиП 31-01-2003'
_SP_ID_RX = re.compile(
    r"\b(?P<id>(?:СП|СНиП|ГОСТ|ГОСТ\s*Р|МДС|РД|ВСН|СНиП)\s+\d+(?:[.\-]\d+)*(?:\.\d{4})?)\b"
)

# Russian date 'от "DD" MM YYYY г.' / '"DD" Mонтн YYYY г.' / 'DD Mонтн YYYY'
_RU_MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
_RU_DATE_RX = re.compile(
    r"(?:от\s+)?[\"«]?(?P<day>\d{1,2})[\"»]?\s+"
    r"(?P<month>январ[яе]|феврал[яе]|март[ае]?|апрел[яе]|ма[яе]|июн[яе]|"
    r"июл[яе]|август[ае]?|сентябр[яе]|октябр[яе]|ноябр[яе]|декабр[яе])"
    r"\s+(?P<year>\d{4})",
    re.IGNORECASE,
)

# Cross-reference in `2 Нормативные ссылки`: e.g.
#   "СП 14.13330.2018 «СНиП II-7-81* Строительство в сейсмических районах» (с изм. № 1, № 2)"
_NSSYLKA_LINE_RX = re.compile(
    r"^(?P<id>(?:СП|СНиП|ГОСТ(?:\s*Р)?|МДС|РД|ВСН|ТУ)\s+\d+(?:[.\-]\d+)*(?:\.(?P<year>\d{4}))?)"
    r"(?P<rest>[^\n]*)$",
    re.MULTILINE,
)

# Izm operation prefixes. The canonical form is:
#   "Пункт N.M.K. Изложить в новой редакции:"
#   "Раздел N. Дополнить пунктом N.M в следующей редакции:"
#   "В пункте N.M слова «...» заменить словами «...»"
#   "Пункт N.M. Исключить."
_IZM_TARGET_RX = re.compile(
    r"(?P<kind>Пункт|Подпункт|Раздел|Подраздел|Приложение|Абзац|Таблица|Рисунок|Формула)\s+"
    r"(?P<id>(?:[А-ЯЁ]\.)?\d+(?:\.\d+){0,5}(?:\s*-\s*(?:[А-ЯЁ]\.)?\d+(?:\.\d+){0,5})?)",
    re.IGNORECASE,
)
_IZM_OP_VERBS = {
    "replace":        re.compile(r"Излож(?:ить|ив)\s+в\s+(?:нов(?:ой|ого|ом)\s+редакции|редакции)", re.IGNORECASE),
    "add_clause":     re.compile(r"Дополнит[ьыь]\s+пункт(?:ом|ами)", re.IGNORECASE),
    "add_paragraph":  re.compile(r"Дополнит[ьыь]\s+(?:абзац(?:ем|ами)|подпункт(?:ом|ами))", re.IGNORECASE),
    "replace_words":  re.compile(r"(?:слова\s+«[^»]+»\s+заменит[ьы]|Заменит[ьы]\s+слова)", re.IGNORECASE),
    "delete":         re.compile(r"\bИсключит[ьы]\b", re.IGNORECASE),
}

# Header line of an Izm file: 'Изменение № 2 к СП 54.13330.2016'
_IZM_HEADER_RX = re.compile(
    r"Изменени(?:е|я)\s+№\s*(?P<n>\d+)\s+к\s+(?P<target>СП\s+\d+(?:[.\-]\d+)*(?:\.\d{4})?)",
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_ru_date(text: str) -> Optional[date]:
    m = _RU_DATE_RX.search(text)
    if not m:
        return None
    month_word = m.group("month").lower()
    # Match against month dict by prefix (handle inflection)
    month_num = None
    for k, v in _RU_MONTHS.items():
        if month_word.startswith(k[:5]):
            month_num = v
            break
    if month_num is None:
        return None
    try:
        return date(int(m.group("year")), month_num, int(m.group("day")))
    except ValueError:
        return None


def _extract_official_id(text: str) -> Optional[str]:
    """Pull the canonical 'СП NN.NNNNN.YYYY' identifier.

    The id usually appears in the running header (СВОД ПРАВИЛ ...) and on
    every subsequent page. Searches the whole document; takes the most
    fully-qualified form (with year suffix).
    """
    # Most-qualified: 'СП X.YYYYY.YYYY' (id with 4-digit year suffix)
    m = re.search(r"СП\s+\d+\.\d+\.\d{4}", text)
    if m:
        return m.group(0).replace("  ", " ").strip()
    # Fallback: 'СП X.YYYYY' (no year)
    m = re.search(r"СП\s+\d+\.\d+", text)
    if m:
        return m.group(0).strip()
    # Generic 'СП NNN' (less qualified)
    m = re.search(r"СП\s+\d+", text)
    return m.group(0).strip() if m else None


def _extract_title(text: str, official_id: Optional[str]) -> str:
    """Extract the human title from the prelude.

    Russian СП documents have the canonical title set on a line like
        'СВОД ПРАВИЛ СП NNN.NNNNN.YYYY'
        '«Свод правил по ...»'
    The title in quotes is usually on a 'свод правил «...»' or
    'Об утверждении свода правил «...»' line in the приказ.
    """
    # Try: 'Об утверждении свода правил «<title>»'
    m = re.search(r"Об\s+утверждении\s+свода\s+правил\s+«([^»]+)»",
                   text[:5000], re.IGNORECASE)
    if m:
        title = m.group(1).strip()
        if official_id:
            return f"{official_id} «{title}»"
        return f"«{title}»"
    # Try: «...» appearing right after СВОД ПРАВИЛ line
    m = re.search(r"СВОД\s+ПРАВИЛ[^\n]+\n[^«]*«([^»]+)»", text[:5000])
    if m:
        title = m.group(1).strip()
        return f"{official_id} «{title}»" if official_id else title
    return official_id or "СП (untitled)"


def _find_body_start_line(lines: list[str]) -> int:
    """Detect the line index where the real body (after foreword + TOC) starts.

    The foreword has numbered preface items '1 ИСПОЛНИТЕЛЬ', '2 ВНЕСЕН',
    '3 ПОДГОТОВЛЕН', '4 УТВЕРЖДЕН', '5 ЗАРЕГИСТРИРОВАН' which collide with
    раздел numbering. The TOC follows, with dotted-leader entries.

    Strategy: find the SECOND occurrence of '1 Область применения' (the first
    is in the TOC, the second starts the real body). Fallback: first heading
    after a 'Содержание' marker.
    """
    candidates: list[int] = []
    for i, line in enumerate(lines):
        # 'Область применения' is the canonical first body section
        if re.match(r"^1\s+Область\s+применения\s*$", line.strip()):
            candidates.append(i)
        # Or 'Область применения' as a standalone heading (no number)
        elif re.match(r"^Область\s+применения\s*$", line.strip()):
            candidates.append(i)
    if candidates:
        # Skip the TOC entry (first match) and return the body entry (second match).
        return candidates[1] if len(candidates) > 1 else candidates[0]
    # Fallback: find 'Содержание' (TOC heading) and skip its block.
    for i, line in enumerate(lines):
        if "Содержание" in line and i < len(lines) // 3:
            # Skip ahead until we hit a real section break (a numeric heading
            # followed by Cyrillic, not dotted-leader)
            for j in range(i + 1, min(i + 500, len(lines))):
                if _HEADING_RX.match(lines[j]) and "...." not in lines[j]:
                    return j
            return i + 1
    # Last resort: start from the beginning
    return 0


def _supersedes_from_head(text: str) -> Optional[str]:
    """Detect '(Пересмотр СП X.YYYY)' or 'СП X (Y) взамен СП X (Z)' in the prelude."""
    head = text[:5000]
    m = re.search(r"(?:Пересмотр|взамен)\s+(СП\s+\d+(?:\.\d+){0,2}(?:\.\d{4})?)", head)
    return m.group(1).strip() if m else None


def _detect_izm(file: Path, text: str) -> tuple[bool, Optional[int], Optional[str]]:
    """Return (is_izm, izm_number, izm_target_id)."""
    if "izm" in file.stem.lower():
        m = _IZM_HEADER_RX.search(text[:8000])
        if m:
            return True, int(m.group("n")), m.group("target").strip()
        # Filename-driven fallback: 'Izm2-k-SP-54' → izm 2, target unknown
        m2 = re.search(r"izm(\d+)", file.stem.lower())
        if m2:
            return True, int(m2.group(1)), None
        return True, None, None
    # Or even non-Izm-named file that announces itself in body (rare)
    m = _IZM_HEADER_RX.search(text[:8000])
    if m:
        return True, int(m.group("n")), m.group("target").strip()
    return False, None, None


def _strip_dotted_leader(text: str) -> str:
    """OCR'd TOC entries have long runs of dots — collapse them so we can match.

    Input:  '5.4.2 Подраздел ..................................'
    Output: '5.4.2 Подраздел'
    """
    return re.sub(r"\s*\.{3,}\s*", "", text)


def _approx_level_of(comp_id: str) -> int:
    """Number of segments in a dotted id ('5.4.2' → 3). Appendix ids count by dots."""
    # Strip Cyrillic appendix prefix ('А.', 'Б.') — that's structural, not level-bearing
    body = re.sub(r"^[А-ЯЁ]\.", "", comp_id)
    return body.count(".") + 1


def _collect_headings(body_lines: list[str]) -> list[tuple]:
    """Single pass over body lines → ordered heading records.

    Returns ``[(line_idx, cid, title, level, is_appendix, page)]`` for every
    heading: numeric headings, appendix headings, and — only while inside the
    'Термины и определения' section — definition entries (which _HEADING_RX
    misses: lowercase term, or a bare id with the term on the next line).

    Both the component-building pass and the body-assignment pass consume this,
    so they can never disagree on what counts as a heading.
    """
    out: list[tuple] = []
    page: Optional[int] = None
    in_terms = False
    seen: set[str] = set()
    n = len(body_lines)

    for i, line in enumerate(body_lines):
        pm = _PAGE_RX.match(line)
        if pm:
            page = int(pm.group("n"))
            continue
        norm = _strip_emphasis(line)

        hm = _HEADING_RX.match(norm)
        if hm:
            cid = hm.group("id").strip()
            title = hm.group("title").strip()
            # Enter the terms section on its heading; leave it on the next
            # section/subsection heading (level <= 2) that is not a terms heading.
            if _TERMS_TITLE_RX.search(title):
                in_terms = True
            elif _approx_level_of(cid) <= 2:
                in_terms = False
            if cid not in seen:
                seen.add(cid)
                out.append((i, cid, title, _approx_level_of(cid), False, page))
            continue

        am = _APPENDIX_HEAD_RX.match(norm)
        if am:
            in_terms = False
            letter = am.group("letter")
            rest = am.group("rest") or ""
            cid = f"{letter}{('.' + rest) if rest else ''}"
            if cid not in seen and len(cid) <= 12:
                seen.add(cid)
                out.append((i, cid, am.group("title").strip(),
                            _approx_level_of(cid), True, page))
            continue

        # Definition entries — only inside the terms section.
        if in_terms:
            dm = _DEF_ENTRY_RX.match(norm)
            if dm:
                cid = dm.group("id").strip()
                if cid in seen:
                    continue
                rest = (dm.group("rest") or "").strip()
                if rest:
                    # "3.1.1 горячая зона: …" — full text is the title; the body
                    # (lines after) is empty, so the loader's title-fallback keeps
                    # the definition retrievable.
                    title = rest
                else:
                    # "3.1.12" alone — term is on the next non-empty line; use the
                    # term (up to the colon) as a clean title. Full definition text
                    # is captured by the body-assignment pass.
                    title = ""
                    for j in range(i + 1, min(i + 4, n)):
                        nxt = _strip_emphasis(body_lines[j]).strip()
                        if nxt:
                            title = nxt.split(":", 1)[0].strip()
                            break
                seen.add(cid)
                out.append((i, cid, title, _approx_level_of(cid), False, page))

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main parse
# ─────────────────────────────────────────────────────────────────────────────

def parse_sp_document(file: str | Path) -> ParsedDocument:
    """Parse a single .mmd file into a ParsedDocument."""
    file = Path(file)
    text = file.read_text(encoding="utf-8")

    # ── 1. Document metadata ─────────────────────────────────────────────
    is_izm, izm_n, izm_target = _detect_izm(file, text)

    official_id = _extract_official_id(text) if not is_izm else izm_target

    # Title: prefer the «...» title inside the приказ; else use the СВОД ПРАВИЛ line.
    if is_izm and izm_target:
        title = f"Изменение № {izm_n} к {izm_target}"
    else:
        title = _extract_title(text, official_id)

    approval_date = _parse_ru_date(text[:3000])
    supersedes = _supersedes_from_head(text) if not is_izm else None

    norm = NormMetadata(
        title=title,
        official_id=official_id,
        approval_date=approval_date,
        supersedes=supersedes,
        is_izm=is_izm,
        izm_number=izm_n,
        izm_targets=izm_target,
    )

    # ── 2. Hierarchy tree ────────────────────────────────────────────────
    # Skip the foreword (1 ИСПОЛНИТЕЛЬ ... 5 ЗАРЕГИСТРИРОВАН) and the TOC,
    # so we only pick up real body headings. The body starts at the SECOND
    # occurrence of '1 Область применения' (first is in TOC).
    body = _strip_dotted_leader(text)
    body_lines_full = body.split("\n")
    if is_izm:
        # Izm files don't have a foreword + TOC of the same shape.
        body_start = 0
    else:
        body_start = _find_body_start_line(body_lines_full)
    # Operate on lines from body_start onwards
    body_lines = body_lines_full[body_start:]

    # Single heading collection (numeric + appendix + definition entries) so the
    # build pass and the body-assignment pass below agree exactly.
    headings = _collect_headings(body_lines)

    components: list[Component] = []
    for (_idx, cid, title, level, is_appendix, page) in headings:
        components.append(Component(
            id=cid,
            title=title,
            level=level,
            page=page,
            is_appendix=is_appendix,
        ))

    # Build parent_id pointers from level structure
    stack: list[Component] = []
    for c in components:
        # Pop stack to the right parent (strictly higher level = smaller number)
        while stack and stack[-1].level >= c.level:
            stack.pop()
        if stack:
            c.parent_id = stack[-1].id
            stack[-1].children.append(c)
        stack.append(c)

    # Top-level tree = components with no parent
    tree = [c for c in components if c.parent_id is None]

    # ── 3. Section text bodies ────────────────────────────────────────────
    # Reuse the SAME heading records (line index ↔ component, paired by order) so
    # body extraction can never disagree with component building.
    heading_lines: list[tuple[int, Component]] = [
        (rec[0], comp) for rec, comp in zip(headings, components)
    ]
    for i, (start_line, comp) in enumerate(heading_lines):
        end_line = heading_lines[i + 1][0] if i + 1 < len(heading_lines) else len(body_lines)
        # Take lines AFTER the heading itself, up to (not including) next heading
        section_lines = body_lines[start_line + 1: end_line]
        comp.text = "\n".join(section_lines).strip()

    # ── 4. Cross-references from 'Нормативные ссылки' section ─────────────
    refs: list[CrossRef] = []
    # Find the section by id (usually '2'). Fallback: first heading with 'Нормативные'.
    nrm_section = next((c for c in components
                        if "Нормативные" in c.title and "ссылк" in c.title), None)
    if nrm_section is None:
        nrm_section = next((c for c in components if c.title.startswith("Нормативные ссылки")), None)
    if nrm_section and nrm_section.text:
        for line in nrm_section.text.split("\n"):
            line = line.strip()
            if not line or len(line) < 10:
                continue
            m = _NSSYLKA_LINE_RX.search(line)
            if m:
                refs.append(CrossRef(
                    raw=line,
                    target_id=m.group("id").strip(),
                    year=int(m.group("year")) if m.group("year") else None,
                    title_snippet=(m.group("rest") or "").strip().lstrip("*« \t")[:160],
                    has_amendments=bool(re.search(r"с\s+изм\.?\s*№", line)),
                ))

    # ── 5. Amendment operations (Izm files only) ─────────────────────────
    izm_ops: list[AmendmentOp] = []
    if is_izm:
        # Walk paragraph-by-paragraph. An op is a paragraph that starts with a
        # target clause + one of the closed verbs.
        paragraphs = re.split(r"\n\s*\n", text)
        for para in paragraphs:
            para_stripped = para.strip()
            if not para_stripped or len(para_stripped) < 8:
                continue
            target_m = _IZM_TARGET_RX.search(para_stripped[:200])
            if not target_m:
                continue
            target_clause = target_m.group(0)
            target_id = target_m.group("id").strip()
            # Which verb fired?
            op_label: Optional[str] = None
            for label, rx in _IZM_OP_VERBS.items():
                if rx.search(para_stripped[: min(len(para_stripped), 400)]):
                    op_label = label
                    break
            if op_label is None:
                continue  # Mentions a clause but no clear verb — skip silently
            # Extract new_text: text after the verb / after the colon
            new_text = ""
            after_colon = para_stripped.split(":", 1)
            if len(after_colon) == 2:
                new_text = after_colon[1].strip()
            # For replace_words: capture the «...» pair
            old_text = ""
            if op_label == "replace_words":
                qm = re.search(r"слов[ао]?\s+«([^»]+)»", para_stripped)
                if qm:
                    old_text = qm.group(1)
                qm2 = re.search(r"заменит[ьы]\s+слов[ао]?[ми]?\s+«([^»]+)»", para_stripped, re.IGNORECASE)
                if qm2:
                    new_text = qm2.group(1)
            izm_ops.append(AmendmentOp(
                target_clause=target_clause,
                target_component_id=target_id,
                op=op_label,
                new_text=new_text[:2000],
                old_text=old_text[:500],
                raw=para_stripped[:500],
            ))

    return ParsedDocument(file=file, norm=norm, tree=tree, refs=refs, izm_ops=izm_ops)


def parse_sp_corpus(ocr_dir: str | Path) -> dict[str, ParsedDocument]:
    """Parse every .mmd file in ``ocr_dir``. Returns a dict keyed by stem."""
    ocr_dir = Path(ocr_dir)
    out: dict[str, ParsedDocument] = {}
    for f in sorted(ocr_dir.glob("*.mmd")):
        out[f.stem] = parse_sp_document(f)
    return out
