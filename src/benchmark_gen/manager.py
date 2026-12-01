"""Manager — orchestrates the 6-agent pipeline.

The Manager is a deterministic Python class, NOT an LLM. It:
  - drives the chain E → D → Q → V → A → S
  - applies the leakage guard (Questioner gets ChangeSpec, never Drafter text)
  - persists Drafter outputs, ChangeSpecs, BenchmarkRows
  - tracks taxonomy counts so the run hits its target distribution
  - supports resume from data/benchmark_synth/state.json
"""
from __future__ import annotations
import itertools
import logging
from pathlib import Path
from typing import Optional

from src.benchmark_gen.schemas import (
    ChangeSpec, BenchmarkRow, WrongAnswer, PipelineState,
)

logger = logging.getLogger(__name__)


class Manager:
    def __init__(self, *, editor, drafter, questioner, validator,
                 annotator, sanity_checker, output_dir: Path,
                 require_sanity_reachable: bool = True):
        self.editor = editor
        self.drafter = drafter
        self.questioner = questioner
        self.validator = validator
        self.annotator = annotator
        self.sanity_checker = sanity_checker
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "change_specs").mkdir(exist_ok=True)
        (self.output_dir / "synthetic_docs").mkdir(exist_ok=True)
        self.rows_path = self.output_dir / "benchmark_rows.jsonl"
        self.state_path = self.output_dir / "state.json"
        self.require_sanity_reachable = require_sanity_reachable
        self.state = self._load_state()

    def _load_state(self) -> PipelineState:
        if self.state_path.exists():
            return PipelineState.model_validate_json(self.state_path.read_text())
        return PipelineState()

    def _save_state(self) -> None:
        self.state_path.write_text(self.state.model_dump_json(indent=2))

    def _persist_row(self, row: BenchmarkRow) -> None:
        with self.rows_path.open("a", encoding="utf-8") as f:
            f.write(row.model_dump_json() + "\n")

    def _persist_spec(self, spec: ChangeSpec) -> None:
        p = self.output_dir / "change_specs" / f"{spec.change_id}.json"
        p.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    def _persist_draft(self, change_id: str, payload: dict) -> None:
        p = self.output_dir / "synthetic_docs" / f"{change_id}.md"
        body = (
            f"# {payload.get('title','')}\n\n"
            f"{payload.get('preamble','')}\n\n"
            f"{payload.get('body','')}\n"
        )
        p.write_text(body, encoding="utf-8")

    def process_one(self, *, real_clauses: list[dict],
                    target_question_type: str, target_change_type: str,
                    change_id: str,
                    corpus_scope: list[str]) -> Optional[BenchmarkRow]:
        """Run one change through the full chain. Returns the row or None
        (None = chain rejected this change)."""
        # A0: Editor
        ed = self.editor.run(real_clauses=real_clauses,
                              target_question_type=target_question_type,
                              target_change_type=target_change_type,
                              change_id=change_id)
        if not ed.ok:
            logger.info("editor failed for %s: %s", change_id, ed.error)
            return None
        spec = ChangeSpec.model_validate(ed.payload)
        self._persist_spec(spec)

        # A1: Drafter (its output is persisted but NOT passed to Questioner)
        dr = self.drafter.run(spec=spec)
        if not dr.ok:
            logger.info("drafter failed for %s: %s", change_id, dr.error)
            return None
        self._persist_draft(change_id, dr.payload)

        # A2: Questioner — receives ONLY the spec (leakage guard)
        q = self.questioner.run(spec=spec)
        if not q.ok:
            return None
        question = q.payload["question"]

        # A3: Validator
        v = self.validator.run(question=question, spec=spec)
        if not v.ok or v.payload.get("verdict") != "PASS":
            logger.info("validator rejected %s: %s",
                        change_id, v.payload.get("reason"))
            return None

        # A4: Annotator
        an = self.annotator.run(question=question, spec=spec)
        if not an.ok:
            return None

        # A5: SanityChecker
        sc = self.sanity_checker.run(
            question=question,
            gold_clause_id=an.payload["gold_clause_id"],
            corpus_scope=corpus_scope,
        )
        if self.require_sanity_reachable and (
            not sc.ok or not sc.payload.get("reachable")
        ):
            logger.info("gold unreachable for %s", change_id)
            return None

        wrongs = [WrongAnswer(**w) for w in an.payload.get("wrong_answers", [])]
        row = BenchmarkRow(
            row_id=f"row_{change_id}",
            change_id=spec.change_id,
            question=question,
            question_type=spec.question_type,
            gold_clause_id=an.payload["gold_clause_id"],
            gold_answer=an.payload["gold_answer"],
            wrong_answers=wrongs,
            source_norm=spec.target_norm,
            notes=f"sanity_rank={sc.payload.get('rank_of_gold')}",
        )
        self._persist_row(row)
        self.state.completed_change_ids.append(spec.change_id)
        self.state.taxonomy_counts[spec.question_type] = (
            self.state.taxonomy_counts.get(spec.question_type, 0) + 1
        )
        self._save_state()
        return row

    def run_until_targets_met(self, *,
                              real_clauses_fn,
                              corpus_scope: list[str],
                              per_type_targets: dict[str, int],
                              change_type_pool: list[str],
                              max_attempts: int = 1000) -> int:
        """Generate rows until each question_type hits its target.

        real_clauses_fn() -> list[dict] of sample clauses each call (so the
        caller can rotate which doc the editor is shown).
        """
        ct_cycle = itertools.cycle(change_type_pool)
        attempt = 0
        produced = 0
        existing = dict(self.state.taxonomy_counts)
        while attempt < max_attempts:
            attempt += 1
            # Pick the most-under-target question type
            deficits = {
                qt: per_type_targets.get(qt, 0) - existing.get(qt, 0)
                for qt in per_type_targets
            }
            if all(v <= 0 for v in deficits.values()):
                break
            qt = max(deficits, key=deficits.get)
            ct = next(ct_cycle)
            cid = f"chg_{len(self.state.completed_change_ids)+attempt:04d}"
            row = self.process_one(
                real_clauses=real_clauses_fn(),
                target_question_type=qt,
                target_change_type=ct,
                change_id=cid,
                corpus_scope=corpus_scope,
            )
            if row is not None:
                existing[qt] = existing.get(qt, 0) + 1
                produced += 1
        return produced
