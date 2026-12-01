# SAT-Graph — Where Structure Is Necessary (consolidated findings)

A long, adversarial, self-checking investigation (with several of our own scoring/throughput
artifacts caught and corrected along the way) converged on a precise, honest boundary for where a
structured temporal graph is *necessary* over (a) a full-context LLM and (b) "date-filter +
similarity search." This note records the result and the exact claims it supports.

Reproduce: `python scripts/sat_reference_eval.py` · `python scripts/retrieval_reference_probe.py` ·
`python scripts/implicit_default_probe.py`. All deterministic (no LLM) except where noted.

## 1. What does NOT beat a full-context LLM (measured ~12 ways)

When the data fits in the prompt and the model has tokens to enumerate, a frontier LLM solves
**everything** we tried: point-in-time lookups, multi-hop, composition, supersession, provenance,
composite counting-as-of-date (12/12), citation, paraphrase-consistency, counterfactual replay,
and cross-corpus per-rule max-count (with adequate tokens). The only cracks were *very large* exact
aggregation (a 3% miscount) — closed by a code-using LLM — and "list-all" completeness. **Conclusion:
do not claim a capability win over a full-context LLM on in-context tasks.** The structure's value is
elsewhere: scale (corpus too big to dump), efficiency (O(query) vs re-reading), and verifiable
guarantees.

## 2. The realistic setting: retrieval, with IMPLICIT references by default

Real legal prose refers to other provisions **by concept** ("the standard sanction"), not always by
a section number. Explicit numbered references are the *easy* case — a regex text-parser ties the
graph. So the benchmark's **default is implicit references**; explicit is a labelled control.

Consolidated reference table (`sat_reference_eval.py`, 12 games, retrieval setting, deterministic):

**IMPLICIT references (default):**

| question type | date-blind+sim | date-filter+sim | text-parser | graph (naive) | **graph + planner** |
|---|---|---|---|---|---|
| as_of (version) | 0% | 100% | 100% | 100% | 100% |
| multi-hop | 0% | **0%** | **0%** | 100% | 100% |
| stop-early | 100% | 100% | 100% | **0%** | 100% |
| **OVERALL** | 33% | 66% | 66% | 66% | **100%** |

**EXPLICIT references (easy control):** multi-hop — text-parser **100%** (ties the graph).

### Reading
- **Structure is necessary** for implicit reference-following: similarity-search and text-parser
  both score **0%** on implicit multi-hop; only the graph reaches the answer. The explicit control
  shows the win is *specifically* the implicit case (with section numbers the text-parser ties).
- **Naive structure-use is not enough**: on `stop_early` (the answer is the located clause's *own*
  content), the naive graph **over-traverses → 0%**, worse than the dumb baseline. A **planner**
  that decides *whether* to follow the edge fixes it.
- **Only "graph + planner" scores 100% overall**; every simpler system fails ≥1 category.
- `as_of` (pure version) is handled by date-filter+similarity — structure isn't needed there.

## 2b. The END-TO-END (un-saturated) headline — `sat_endtoend_eval.py`

The §2 table *gives* the curated edges, so the graph hits 100% — that is an ORACLE CEILING, not a
system score. Graded end-to-end (a system must obtain its structure from the text), the picture is
honestly un-saturated:

| question type | date-filter+sim | text-parser | graph-INDUCED | ‖ | graph-curated+planner | CEILING (curated+oracle) |
|---|---|---|---|---|---|---|
| | *realistic* | *realistic* | *realistic* | | *given edges* | *upper bound — not a result* |
| as_of (version) | 100% | 100% | 100% | ‖ | 100% | 100% |
| multi-hop (implicit) | **0%** | **0%** | **0%** | ‖ | 100% | 100% |
| stop-early | 100% | 100% | 100% | ‖ | 100% | 100% |
| **OVERALL** | **66%** | **66%** | **66%** | ‖ | 100% | 100% |

**The realistic systems cap at 66%** — including the graph that must *extract* edges from text — because
implicit reference extraction is unsolved (held-out 0/43). The 100% is the *given-curated-edges* ceiling,
reported as an upper bound, never as the headline. The gap **66% → 100% is the benchmark's headroom**, and it
maps to named open problems (extraction; robust planning). The benchmark is therefore **not saturated**.

(Honest note on richness: difficulty is currently concentrated in the implicit-multi-hop category; as_of and
stop_early are easy for everyone. Broadening the hard categories — branch-selection, relative-date routing,
renumber-identity, and extraction variants — is the next step to give the benchmark robust, multi-category
headroom.)

## 3. The dual contribution (and exactly what we do NOT claim)

1. **Structure matters** — *given* the cross-reference structure, implicit versioned references are
   resolvable exactly where text-only methods are useless. (Realistic: legal databases maintain
   curated cross-reference metadata.)
2. **Planning the traversal matters** — using the structure is not "follow the edge"; it requires
   decidable judgments (stop vs follow; which branch; relative-date routing; identity across
   renumbering) where naive policies fail (e.g. `stop_early` naive 0/24; relative-date; label-lookup
   0/56). This is the method's genuine job: **the LLM plans the traversal, the graph executes it
   exactly and verifiably.**

**Do NOT claim:** a system that reads raw prose end-to-end and beats RAG/LLMs; a graph win over SQL
on clean aggregates; a graph win over a text-parser on *explicit* references; or that implicit-edge
extraction is solved.

## 4. Two numbers to always report side by side

| | what it measures | result |
|---|---|---|
| **Resolution (given curated edges)** | use the structure to answer | graph(+planner) wins big on implicit refs (above) |
| **Extraction (held-out)** | build the structure automatically from prose | cue-linker recovers **0/43** on held-out phrasings — open problem |

Reporting both prevents mistaking one for the other: structure, when present, is decisive;
acquiring it automatically from prose is unsolved, and the benchmark drives that.

## 5. Caveats kept explicit
- `graph + planner`'s decider here is a **heuristic stand-in** for an LLM-planner; making that
  decision robustly across phrasings is the method contribution to demonstrate.
- The graph uses **curated typed edges** (task A); extraction is the separate open problem (§4).
- Numbers are on synthetic invented-game corpora (contamination-free) with a small real-law anchor;
  scale, multi-model, and human-agreement items remain (tracked elsewhere).
