# TAPIR / SAT-Graph-RAG Applicability Assessment — Russian СП Construction Standards Corpus

**Date:** 2026-05-18
**Corpus:** 11 OCR'd `.mmd` files in `Construction_Documents/ocr/` (SP-54 + 3 Izm
+ 6 other СП + 1 registration doc; ~20 k lines total)
**Reference architecture:** TAPIR / SAT-Graph-RAG with the LRMoo-derived schema
(`Norm → Component → CTV → CLV → TextUnit` + `Action → RESULTED_IN → CTV`,
`SUPERSEDES`, `AGGREGATES`, `HAS_CHILD`, `REFERENCES`) as validated on TLR-Bench
v2 (Brazilian Federal Constitution, n=218 questions, 95% pass-rate).
**Verdict (TL;DR):** **The hierarchy + amendment-provenance machinery transfers
cleanly to Russian СП. The version-chain machinery applies to exactly one
document in this corpus (SP-54) and the OCR'd corpus is mis-aligned with the
amendment chain in a way the user must resolve before benchmarking.** Roughly
**1–2 person-weeks** to make TAPIR usable on СП 54.

---

## Q1 — Does the document structure support TAPIR's hierarchical decomposition?

**Answer: YES, with high confidence.** The Russian СП hierarchy is in fact
*better* suited to TAPIR's `Component` / `HAS_CHILD` schema than the Brazilian
Constitution, because it uses purely numeric dotted paths (no Roman-numeral
Title / Capítulo / Seção mixing). The 1842-line OCR of SP-54 contains 127
two-level (`N.M`), 98 three-level (`N.M.K`), and 55 four-level (`N.M.K.L`)
numbered headings — every one of which is recoverable by a one-line regex.

### Concrete hierarchical patterns

The actual structure is **6 levels deep**:

| Level | Pattern | Example from `SP-54.mmd` |
|---|---|---|
| 1 — Раздел (top section) | `^N <title>` | `4 Общие положения` (L466), `5 Требования к зданиям и помещениям` (L566), `6 Обеспечение надежности и безопасности здания` (L680) |
| 2 — Подраздел | `^N.M <title>` (bold in source) | `**6.2 Требования пожарной безопасности**` (L736); `**6.4 Требования к безопасной эксплуатации**` (L908) |
| 3 — Подподраздел | `^N.M.K <title>` (bold) | `**6.2.1 Предотвращение распространения пожара**` (L738); `**6.2.3 Противопожарные требования к инженерным системам и оборудованию здания**` (L831) |
| 4 — Пункт | `^N.M[.K] ` followed by text | `4.1 Строительство и реконструкция многоквартирных жилых зданий должны...` (L467); `6.1.5 Строительные конструкции и основания...` (L704) |
| 5 — Подпункт | `^N.M.K.L ` | `6.2.1.7 Межсекционные, межквартирные стены...` (L752); `6.2.2.6 В многоквартирных жилых зданиях высотой менее 28 м...` (L801) |
| 6 — Bullet inside пункт | `^- ` after a colon | `- секционных трех- и более этажных` (L920) under пункт 6.4.2 |

Definitions get a separate scheme: `3.1.1 антресоль* в жилом многоквартирном
здании: <text>` (L352), with a definiendum + colon + definiens pattern that is
trivial to grammar-parse — and which actually maps to LRMoo `TextUnit` of a
defined-term type.

### Appendices, tables, figures

- **Appendices**: `Приложение А`, `Приложение Б`, `Приложение В` (L1493,
  L1597, L1780 in `SP-54.mmd`) with their own re-rooted numbering
  (`А.1.1`, `А.1.7`, `А.2.3`, `Б.1`, etc.). This is identical to the Brazilian
  Constitution's `ADCT` (Ato das Disposições Constitucionais Transitórias)
  pattern — same `Component` node type, different namespace.
- **Tables**: `Таблица 5.1` (L580), `Таблица 6.1` (L914), `Таблица 7.1` (L1066),
  `Таблица Б.1` (L1601). SberOCR rendered them as GitHub-flavoured Markdown
  pipe tables — high quality, ingestible as-is. Quote (L580–584):
  ```
  Таблица 5.1
  | Число жилых комнат              | 1   | 2   | 3   | 4   | 5   | 6   |
  | Минимальная площадь квартир, м² | 28  | 44  | 56  | 70  | 84  | 103 |
  ```
- **Footnotes**: marked with `*` and resolved at the bottom of the page
  (L388 `* Не является этажом.`, L523 `* Время ограничения функционирования
  может уточняться местными органами самоуправления.`).
- **Figures**: I found very few in the structured-text core of SP-54 (the OCR
  rendered most graphics as table-or-prose); `СП 542` has prose references like
  "по таблице 7.1" but no embedded `Рисунок N` headings in this corpus. If
  figures matter for downstream QA, plan for a small image-OCR pass.

### OCR fidelity

The page-break artefacts (`# Page N`, isolated page numbers like `19` on L3 of
`Izm1`) are noise but **not damaging** — the page markers are the only `#`-
headings in the file, so a parser that ignores them and keys off the
`^N.M(.K)?(.L)?` regex recovers the true structure cleanly. Tables survive
intact, definitions survive intact, bullet lists survive intact. The OCR is
markedly cleaner than what we wrestled with on the Brazilian Constitution PDF.

**One soft caveat:** numeric markers like `1`, `2`, `3` after the table of
contents heading "Сведения о своде правил" (L104–108 of `SP-54.mmd`: `1
ИСПОЛНИТЕЛЬ – ...`, `4 УТВЕРЖДЕН приказом ...`) collide with the top-level
"раздел 1, раздел 2, ..." numbering. Disambiguation is straightforward (these
appear only in `Предисловие` before раздел 1 begins) but the ingestion code
must scope the regex to "after first occurrence of `1 Область применения`".

### Cross-document references

**Present and abundant.** SP-54.mmd contains 72 occurrences of `СП 54.` (mostly
self-reference to its own version string), but more importantly the
"2 Нормативные ссылки" section (L174–337) lists **dozens** of cross-references
to other СП and ГОСТ documents — these are explicit, dated, and machine-
parseable. Two layers of references:

1. **Document-level (the `Нормативные ссылки` block)**: lines like
   `СП 14.13330.2018 «СНиП II-7-81* Строительство в сейсмических районах»
   (с изменением № 2)` (L253) — a regex matches `СП NNN.NNNNN(.YYYY)?
   «...» (с изменени(ями|ем) № N[, № N]*)?` and you get (referenced_norm,
   year, list_of_known_amendments) for free.
2. **Inline references inside пункты**: `согласно ГОСТ 27751, СП 15.13330,
   СП 16.13330, СП 20.13330, СП 22.13330, СП 63.13330` (L682). These give
   you the actual `REFERENCES` edges from a specific Component to specific
   referenced Norms.

Cross-references between the SP-54 family and the other СП in the corpus
exist (e.g. `СП 545.mmd` mentions `СП 54` 118 times; `СП 547.mmd` 51 times) —
plenty to test multi-hop traversal once the corpus is ingested.

**Verdict on Q1:** TAPIR's `Component` + `HAS_CHILD` + `REFERENCES` schema is
a near-perfect fit. The Russian СП hierarchy is *more* regular than the
Brazilian Constitution's (purely numeric, consistent across documents). A
parser modelled on `src/parser/api_doc_parser.py` with a new regex set should
work end-to-end. **No schema changes required**, only parser regex changes.

---

## Q2 — Does the corpus contain version information TAPIR can exploit?

**Answer: PARTIALLY — and there is a corpus-alignment problem the user needs
to know about up front.**

The Russian СП model is **structurally identical** to the Brazilian
Constitution amendment model: a numbered Norm with explicit effective dates,
ordered "Изменения" (amendments) that target specific clauses, and explicit
supersession when a new edition is issued. Quote evidence:

### 2a — Effective date and version on the main SP-54

`SP-54.mmd` carries unambiguous version metadata in the preamble. L168:
`Дата введения – 2022–06–14`. L107: `4 УТВЕРЖДЕН приказом Министерства
строительства и жилищно-коммунального хозяйства Российской Федерации от
13 мая 2022 г. № 361/пр и введен в действие с 14 июня 2022 г.` And critically
L108: `5 ЗАРЕГИСТРИРОВАН Федеральным агентством по техническому регулированию
и метрологии (Росстандарт). Пересмотр СП 54.13330.2016 «СНиП 31-01-2003
Здания жилые многоквартирные»` — this is the explicit `SUPERSEDES` edge,
encoded in natural language: **SP-54.13330.2022 supersedes SP-54.13330.2016**.

The "ministerial decree" prelude is even more explicit (L35–40):
`2. С даты введения в действие СП 54.13330.2022 «СНиП 31-01-2003 Здания
жилые многоквартирные» признать не подлежащим применению СП 54.13330.2016
«СНиП 31-01-2003 Здания жилые многоквартирные»` — "as of the effective date
of SP-54.13330.2022, treat SP-54.13330.2016 as not subject to application." A
deterministic regex over the Предисловие section recovers
`(version_string, approval_date, effective_date, superseded_version?)` for
every СП in the corpus.

The other СП docs match the same pattern: `СП 547.1325800.2025` —
`введен в действие с 23 октября 2025 г.` (L111) + `6 ВВЕДЕН ВПЕРВЫЕ` (L113,
flagging *no* supersession, "introduced for the first time"). `СП 542` (L107
+ L111), `СП 541`, `СП 544`, `СП 545`, `СП 546` all the same. **Every doc has
an effective date; one (SP-54) has a SUPERSEDES edge.**

### 2b — Izm files: explicit `Action → RESULTED_IN → Component` edges

This is the killer evidence. The Izm files are not "amended texts" — they are
**diff documents that name the target clause and prescribe the operation**.
Quote `Izm3-k-SP-54.mmd` L132–134:

```
Пункт 4.2.6. Изложить в новой редакции:
«4.2.6 Подъезды пожарных автомобилей к многоквартирным жилым зданиям, а
также параметры ширины и высоты сквозных проездов (арок) следует принимать
согласно СП 4.13130.».
```

That single fragment encodes:
- **Action**: `Изложить в новой редакции` (set forth in new wording, an LRMoo
  Action of type `RESTATEMENT`)
- **Target Component**: пункт 4.2.6 of SP-54.13330.**2016**
- **Result CTV**: the quoted new text
- **Effective date**: `Дата введения 2020-06-20` (L80 of Izm3)
- **Action provenance**: Приказ Минстроя от 19 декабря 2019 г. № 823/пр (L60)

A grep against Izm3 alone finds 24+ such operations (`grep -E "Пункт
[0-9]+\.[0-9]+|Изложить в новой редакции|Дополнить пунктом|Заменить|Исключить"`),
each one a candidate `Action` node with a definite target `Component`.

The action vocabulary is small and closed:
- `Изложить в новой редакции` → `RESTATE`
- `Дополнить пунктом X.Ya в следующей редакции` → `INSERT`
- `Заменить слова «A» на «B»` → `REPLACE_PHRASE`
- `Исключить слово/абзац` → `DELETE`
- `Дополнить абзацем/примечанием` → `APPEND`

This is **richer** than what the Brazilian Constitution provides: Brazilian
Emendas Constitucionais usually give you a new article text but rarely the
word-level `REPLACE` operation. The Russian Izm format is essentially a
diff-script, ideal for `change_type` annotations on the `SUPERSEDES` edge.

Izm2 is the cleanest example (only 127 lines): a one-line decree, then
`Дата введения – 2020–02–10` (L96), then exactly two operations —
`Пункт 4.6. Изложить в новой редакции` (L105) and `Пункт 4.7. Первое
предложение изложить в новой редакции` (L119). Trivially ingestible.

### 2c — THE CORPUS-ALIGNMENT PROBLEM (this matters)

**All three Izm files in the OCR target SP-54.13330.2016, not the SP-54.13330.2022
that is in the OCR.** Quotes:

- `Izm1-k-SP-54.mmd` L19: `Об утверждении Изменения № 1 к СП 54.13330.2016`,
  effective 2020-04-15 (L92)
- `Izm2-k-SP-54.mmd` L21: `Об утверждении Изменения № 2 к СП 54.13330.2016`,
  effective 2020-02-10 (L96)
- `Izm3-k-SP-54.mmd` L15: `Об утверждении Изменения № 3 к СП 54.13330.2016`,
  effective 2020-06-20 (L80)

But `SP-54.mmd` is the **2022 edition** (L98, L168 — Дата введения
2022-06-14), which was approved by Приказ № 361/пр of 13 May 2022. The 2022
edition is the *successor* document that already incorporates the three
Izmenенения plus further changes (the 2022 Предисловие L108 explicitly
says "Пересмотр СП 54.13330.2016", and a Пересмотр rolls the previous
amendments into a fresh consolidation).

In TAPIR-graph terms, what the user has is:

```
Norm: SP-54.13330  (Russia, residential multiapartment buildings)
├── Component-version: SP-54.13330.2016  (effective 2017-01-04, NOT in OCR)
│   ├── Action: Изменение №1   (2020-04-15)  ──┐
│   ├── Action: Изменение №2   (2020-02-10)   ├── target: SP-54.13330.2016 пункты
│   └── Action: Изменение №3   (2020-06-20)  ──┘
└── Component-version: SP-54.13330.2022  (effective 2022-06-14, IN OCR as SP-54.mmd)
    └── SUPERSEDES: SP-54.13330.2016 (Пересмотр)
```

So the Izm files describe operations on a version of SP-54 that **is not in
this corpus**. To build a meaningful temporal track:

- **Option A** (faithful): obtain `SP-54.13330.2016.pdf` and OCR it; then the
  Izm files become valid `Action → RESULTED_IN → CTV` edges and the
  SP-54.13330.2016 → .2022 supersession is a clean `Пересмотр` event.
- **Option B** (synthetic but cheap): treat SP-54.mmd (the 2022 edition) as
  the only Component, and re-purpose the Izm files as **negative/historical**
  examples — "this clause once was X (per Izm 3 on the 2016 edition) but in
  the 2022 edition it reads Y." This gives you `cross_version` and
  `version_change` questions, but `point_in_time` queries against
  2020-04-15..2022-06-13 will lack ground-truth text.
- **Option C** (mechanical): pretend the Izm files target SP-54.13330.2022.
  **Don't do this** — the пункт numbers shifted between 2016 and 2022 (the
  2022 edition renumbered раздел 7 "Пожарная безопасность" into 6.2; Izm3
  references `Пункт 6.8` and `Пункт 7.2.14` which mean different things in
  the 2022 edition). Pretending will silently corrupt the amendment-attribution
  ground truth.

### 2d — Equivalent of "Emenda Constitucional N"?

**Yes, near-perfect mapping.** The Russian artefact is the "Приказ Минстроя
№ NNN/пр об утверждении Изменения № N к СП XX.YYYYY.ZZZZ". Each Izm file
gives:

- Issuing authority (Minstroy)
- Decree number + date
- Target Norm + version + clause-level target list
- Effective date (with the explicit "через 6 месяцев со дня издания" lag
  rule, L37–38 of Izm1)
- Approval signature (Министр / И.о. Министра)

This is *more* structured than Brazilian Emendas — every operation is
self-labeling. The `Action` node maps trivially:
`Action(id="Izm-3-к-СП-54.13330.2016", date=2020-06-20, decree="№ 823/пр",
authority="Минстрой России")`.

**Verdict on Q2:** Version + amendment metadata is present, clean, and richer
than the Brazilian baseline — **for the SP-54 family only**. The other 6 СП
docs are all `ВВЕДЕН ВПЕРВЫЕ` (first-time issue, no version chain). The
temporal track in this corpus collapses to one normative document with
3 amendments, plus the 2016→2022 Пересмотр (revision). **The corpus is also
mis-aligned** — the 2016 base text is missing — and this must be fixed (Option
A above) before any TLR-Bench-equivalent can be defensibly run.

---

## Q3 — Which TLR-Bench v2 task types are realistically supportable here?

Verdicts are for the SP-54 family (the only family with versions); the other
six СП can only contribute to the four "topical / point-in-time" tasks where
TAPIR ties VersionRAG-Style on Brazilian Constitution. n=1 normative document
with n=3 amendments cannot saturate a 25-question per-task tier the way 137
articles × decades of amendments did on the Constitution.

| TLR-Bench v2 Task | Brazil (TAPIR vs dense) | Russia verdict | Justification grounded in OCR |
|---|---|---|---|
| **amendment_attribution** | 100% vs 0% | **SUPPORTABLE** | Izm files literally name target пункты (`Пункт 4.2.6. Изложить в новой редакции`, Izm3 L132). Construct ground truth by parsing operation verbs. |
| **cross_version** | 100% vs 0% | **SUPPORTABLE iff 2016 base recovered** | Need both SP-54.2016 *and* SP-54.2022 text + the Izm diff to compare clauses across versions. Option A required. |
| **multi_hop_temporal** | 100% vs 0% | **PARTIAL** | Need ≥2 cascading edits to a single clause; Izm1+Izm3 do both touch the same раздел (e.g. Приложение А item А.1.6 is touched by Izm3 L261). Few but real; small n. |
| **negative_temporal** | 100% vs 5% | **SUPPORTABLE** | "Was clause 4.6 about оптические сети in 2018?" is answerable: Izm2 (effective 2020-02-10) introduced that requirement (Izm2 L107–117). Absence-before-effective-date check works. |
| **hierarchical_cascade** | 92% vs 0% | **SUPPORTABLE** | Russian СП hierarchy is 6 levels deep (раздел → подраздел → подподраздел → пункт → подпункт → bullet); deeper than Brazilian Constitution. AGGREGATES propagation is well-defined; "what changed in раздел 6.2 between 2016 and 2022?" requires traversal. |
| **causal_lineage** | 100% vs 30% | **PARTIAL** | Chain "Приказ № 823/пр (2019) → Изменение № 3 (2020) → пункт 4.10 of SP-54.2016 → superseded by пункт 4.X of SP-54.2022" is recoverable but the 2016 base text is missing in the OCR. Once Option A done: SUPPORTABLE. |
| **version_change** | 70% vs 0% | **SUPPORTABLE** | `change_type` is *directly named* in the Izm verb vocabulary (`Изложить в новой редакции` = RESTATE, `Дополнить` = APPEND, `Заменить слова` = REPLACE_PHRASE, `Исключить` = DELETE). Likely higher pass-rate than Brazil because change_type is explicit. |
| **temporal_difference** | 100% vs 87% | **SUPPORTABLE** | "Compare clause 4.7 between Izm2 (2020-02-10) and Izm3 (2020-06-20)" — both Izms touch overlapping clauses; two CTVs retrievable. |
| **point_in_time** | 100% tie | **SUPPORTABLE** | Effective dates are explicit (`Дата введения – 2022-06-14`). Once Izm operations are folded into a CTV-per-clause-per-date model, time-slice queries work. |
| **temporal_consistency** | 100% tie | **SUPPORTABLE** | Boolean "is there a valid version of пункт X.Y at date D" reduces to interval intersection on the effective-date set. |
| **content_retrieval** | 100% tie | **SUPPORTABLE** | "What does current пункт 6.2.1.7 say about межсекционные стены?" — dense retrieval over the 2022 active version solves this; TAPIR ties as expected. |
| **hierarchical_impact** | 100% tie | **SUPPORTABLE** | "Which пункты of раздел 6.2 reference СП 4.13130?" — graph traversal over `REFERENCES` edges. |

Net: **8 of 12 task types are unconditionally SUPPORTABLE**, **3 are
PARTIAL** (gated on recovering the 2016 base text), **1 is SUPPORTABLE-with-
small-n** caveat (multi_hop_temporal, gated on Option A). **None are
NOT_SUPPORTABLE**. The 8 high-win Brazil tasks all carry over — the
underlying mechanism (Action node naming target Component + explicit
effective date + SUPERSEDES edge) is present.

The biggest risk to a published benchmark is **statistical power**: 1 Norm
with 3 amendments + 1 revision gives you a few dozen amendment_attribution
items at most, not the 20-per-task tiers TLR-Bench v2 used on the
Constitution's 137 articles × multiple Emendas. **You will need to source more
amendment-bearing СП** to reach Wilson ±10pp per task.

---

## Concrete next-action list (priority order)

### 1. Fix the corpus alignment — half a day
- **Obtain `SP-54.13330.2016.pdf`** and run it through SberOCR so the three
  Izm files have a valid base text to operate on. Without this you cannot
  ground-truth cross_version, causal_lineage, or full multi_hop_temporal.
- Alternative if 2016 PDF is unobtainable: re-scope to Option B (use the
  Izm files as historical metadata only); flag in any future paper.

### 2. Ingestion code changes — 3–5 days
Modelled on `src/parser/api_doc_parser.py` (rename to e.g. `sp_parser.py`):

- **Preamble parser** (per-document, before раздел 1): extract
  `(version_string, approval_decree, effective_date, superseded_version)`
  from the Предисловие "Сведения о своде правил" block. Regex anchors:
  `Дата введения\s*[-–]\s*(\d{4}[-–]\d{2}[-–]\d{2})`, `введен в действие
  с (\d{1,2} [а-я]+ \d{4})`, `Пересмотр СП ([\d.]+) «...»`, `ВВЕДЕН ВПЕРВЫЕ`.
- **Hierarchy parser**: regex `^(\d+(?:\.\d+){0,3})\s+(.*)$` to extract пункты
  (excluding the `# Page N` and preamble `1 ИСПОЛНИТЕЛЬ` noise; scope by
  "after first match of `^1 Область применения$`"). For appendices switch the
  regex root prefix from `\d+` to `[А-Я]`.
- **Definition parser**: pattern `^3\.1\.\d+\s+([^:]+):\s+(.*)$` to extract
  defined-term TextUnits as a distinct Component subtype.
- **Table parser**: SberOCR already emits pipe-tables. Treat the whole table
  block as a leaf TextUnit child of the enclosing пункт (e.g. Таблица 5.1 is
  child of пункт 5.2).
- **REFERENCES extractor**: inline pattern
  `(СП \d+(?:\.\d+)*(?:\.\d{4})?|ГОСТ(?: Р)? [\w\.\-]+|СанПиН [\d.\-]+)`
  emits `REFERENCES` edges with the referenced norm string + optional year.
- **Izm parser** (new module, no Brazilian equivalent): scan for action
  verbs (`Изложить в новой редакции|Дополнить пунктом|Заменить слова|
  Исключить|Дополнить абзацем|Дополнить примечанием`), associate each with
  the preceding `Пункт N.M(.K)?[.] ?` mention, materialize an `Action` node
  pointing at the target Component. Capture quoted-text payload as the new
  CTV body.

Schema additions: **none required**. The `change_type` taxonomy expands to
include `RESTATE | INSERT | REPLACE_PHRASE | DELETE | APPEND` — these are
the Russian action verbs and they are richer than the Brazilian default, but
they fit in the existing `Action.change_type` enum field.

### 3. Metadata you'll likely need to add by hand — 1–2 days
- **Effective-date arithmetic**: Izm files quote both the decree date
  (Приказ от 14 октября 2019 г.) and the lag rule (`через 6 месяцев со
  дня издания`). Code the lag explicitly so the effective date computed is
  2020-04-15 (Izm1) not 2019-10-14. Already extractable but worth a sanity
  test against the explicit `Дата введения` line.
- **Renumbering map 2016 → 2022**: SP-54.13330.2022's "Пересмотр"
  renumbered раздел 7 "Пожарная безопасность" into раздел 6.2. If you want
  cross_version questions to track a clause across the supersession boundary,
  you need a manual (or LLM-assisted) crosswalk of пункт numbers. Estimate
  ~150 пункты to align; ~1 day with an LLM-in-the-loop, half a day to QC.
- **TLR-Bench-equivalent gold set**: hand-author ~50 questions (mix of the
  12 task types) using Izm1/Izm2/Izm3 as the amendment source. Tractable in
  a day if you reuse the v2 templates.

### 4. Order-of-magnitude effort estimate

| Scope | Effort |
|---|---|
| Parser for hierarchy + references (any СП, no temporal) | **3 days** |
| Add Izm parser + SUPERSEDES + effective dates for SP-54 family | **+3 days** |
| Recover the 2016 base text (OCR + sanity) | **+1 day** |
| Author 50-question pilot benchmark | **+2 days** |
| Re-run TAPIR vs VersionRAG-Style on the pilot | **+1 day** |
| **Total to "TAPIR runs on СП 54 and we have numbers"** | **~10 working days ≈ 2 person-weeks** |

If you only want the **non-temporal track** (Q1 + topical content_retrieval +
hierarchical_impact), drop steps 3a, 3b, 3c and the Izm parser: **3–4 days**.

---

## Honest caveats (what makes this harder than the Brazilian case)

1. **The corpus is unbalanced for temporal work.** 10 of 11 documents have
   no version chain (`ВВЕДЕН ВПЕРВЫЕ`). The temporal track is effectively a
   *single-document study* of SP-54, where the Brazilian study had 137
   articles × decades of amendments. Per-task n will be small (Wilson
   ±15pp on most tiers); a workshop-grade publication needs more
   amendment-bearing СП. Realistic acquisition target: ~5 more СП with
   Izm chains (e.g. СП 1.13130, СП 4.13130, СП 7.13130 all advertise "с
   изменениями № 1, № 2" per the SP-54 normative-references list,
   L247–249).

2. **The Izm files are mis-aligned with the SP-54 text actually in the OCR.**
   Izm1/2/3 amend the 2016 edition; the OCR has the 2022 edition. The user
   must decide whether to OCR the 2016 base or rescope to Option B.

3. **OCR noise on the Предисловие numerals**. The "1 ИСПОЛНИТЕЛЬ ... 5
   ЗАРЕГИСТРИРОВАН" enumeration in the foreword collides with the раздел
   numbering and needs scoping; not a hard problem but the kind of thing
   that bites end-to-end pipelines if not caught early.

4. **Renumbering across editions**. The 2016 → 2022 Пересмотр reordered
   sections; пункт IDs are *not* stable across versions in the way Brazilian
   article numbers are. The graph schema is fine (CTVs have their own IDs)
   but ground-truth authoring requires a crosswalk. This is a real cost the
   Brazilian case did not have.

5. **Language model on the QA side.** The Brazilian setup leaned on Qwen for
   judging. Qwen handles Russian, but if the judge is multilingual-but-not-
   tuned for Russian legal-style text, you may need a brief calibration pass
   to confirm `must_contain` matches and version-string matches don't false-
   negative on typographic variants (`СП 54.13330.2016` vs `СП 54.13330–2016`
   vs `СП54.13330.2016`). 1 day of judge-tuning at worst.

### Bottom line

The architecture transfers. **The corpus does not** — not in its current
form. Spend a week getting the 2016 text + writing the Izm parser, and you
have a credible second-domain validation of TAPIR's structural cleavage
thesis. Spend a month and you can get 5–6 more amendment-bearing СП and a
full TLR-Bench-equivalent on construction standards. Either way, the
hardest engineering — the LRMoo schema, the Cypher dispatch, the
Action/CTV/SUPERSEDES vocabulary — is already paid for.
