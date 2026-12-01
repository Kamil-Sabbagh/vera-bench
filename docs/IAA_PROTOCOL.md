# Human-Agreement (IAA) Study — Rater Protocol

Two small rating studies validate the benchmark's machine-derived gold and its
deterministic scorer against human judgment. **Two raters** rate independently — do not
discuss items until both are done. Total time: **≈2 hours per rater**, one sitting each.

## Easiest way: the app (recommended)
Open the benchmark app (`streamlit run app_v4.py`, port 8508) → tab **“⑩ ⭐ Rating Task”**.
Type your name, pick Study A or B, and click YES / NO / UNCLEAR one card at a time — progress
auto-saves per name, you can stop and resume anytime, and the export button produces the
analysis-ready CSV (`games_bench/data/iaa/rater_<name>_<study>.csv`). The phrasing task has
its own tab (**“⑪ ✍️ Phrasing Task”**) with the same auto-saving. The CSV route below remains
available if you prefer a spreadsheet.

## Setup (the benchmark maintainer does this)
1. `python -m games_bench.iaa_harness --build` (already done — sheets are in
   `games_bench/data/iaa/`).
2. Give each rater their own COPY of `study_A.csv` and `study_B.csv`
   (e.g. `rater1_A.csv`, `rater2_A.csv`, …). Any spreadsheet app works.
3. **Nobody opens `_study_keys.json` until both raters have finished** (it contains the
   scorer's verdicts; seeing it would bias ratings).

## Study A — 99 items, ~50 minutes
Each row has a **question** about an invented board game's rules and a **gold answer**.
Rate: *is the gold a correct and complete answer to the question?*
- **yes** — the gold answers exactly what was asked.
- **no** — the gold answers something else, is incomplete for what was asked, or
  contradicts the question.
- **unclear** — you cannot tell (ambiguous question, gold cut off, etc.).

Notes: you do NOT need any outside knowledge — judge only whether the gold text is a
proper answer *to that question*. Long gold texts that contain the asked fact plus
surrounding rule text count as **yes** (completeness means the asked fact is present,
not that there is no extra text).

## Study B — 150 items, ~75 minutes
Each row adds a **model_answer** (a real system's answer, possibly cut off at ~120–160
characters — flagged in the `answer_may_be_truncated` column).
Rate: *is the model's answer correct, given the question and the gold?*
- **yes** — the answer conveys the gold's key fact (paraphrase is fine; it does not
  need the gold's wording).
- **no** — wrong fact, wrong value, wrong rule, or only points elsewhere ("see section
  X") without stating the asked content.
- **unclear** — the truncation cuts off the part you would need, or the item is
  otherwise unjudgeable.

## Analysis (maintainer, after both raters finish)
```
python -m games_bench.iaa_harness --analyze rater1_A.csv rater2_A.csv rater1_B.csv rater2_B.csv
```
Outputs: Cohen's kappa per study (target ≥ 0.7), the gold-faithfulness rate (study A),
and human-consensus vs containment-scorer agreement with the scorer's FP/FN on real
free-form answers (study B), broken out by stratum (disputed / strong-model / regular).
These numbers go into `docs/V4_VALIDITY.md` as the study's results, whatever they are.
