# Removed: real-data anchor split

The `real_anchor_rows.INVALID.jsonl` file here is **archived, not used**.

It was built from Изм № 1–3, which amend **СП 54.13330.2016**. That edition is
not loaded in the corpus (it was officially superseded by the 2022 re-issue).
The loader had been layering those 2016 amendments onto **СП 54.13330.2022**
components by clause number — but the editions renumbered, so e.g. Изм №1's
clause 4.13 (evacuation) was mapped onto 2022 clause 4.13 (typological groups),
a different clause. This produced:
  - active versions whose text was the raw amendment directive «OLD» на «NEW»,
  - dated 2019 (older than the 2022 base they sat on),
  - and blank text on ~half the document.

The ground-truth answers built from this were invalid (partial fragments /
directives / cross-edition mismatches), so the anchor split was removed.

This corpus has **no genuine same-edition amendment chain** (the only Изм
target an edition we don't have). A real anchor can be added later if/when a
true same-edition amendment pair is loaded. Until then the benchmark is the
synthetic split only (`benchmark_rows.jsonl`).

Loader fix that prevents recurrence: src/ingestion/sp_graph_loader.py
(cross-edition Izm layering disabled; single-line clause text fallback).
