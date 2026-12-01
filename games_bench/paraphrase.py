#!/usr/bin/env python3
"""Games benchmark — DETERMINISTIC query PARAPHRASER (H5 router-paraphrase robustness).

WHY THIS EXISTS (honest framing of the reviewer critique)
---------------------------------------------------------
The honest router in evaluate_honest.py (`parse_version`, `classify_mode`) regex-matches the
generator's OWN canonical templates:
    * version is parsed as  r"version\\s+(\\d+)"     ->  needs the literal word "version <n>"
    * mode is classified by literal trigger phrases ("what changed about", "references another
      rule", "in which version did", "how many versions", "between version N and version M", ...)
Because the templates and the regexes were authored together, router accuracy is ~100% — which is
CIRCULAR: it measures template-matching, not language understanding. A reviewer rightly objects.

This module rewrites each canonical query into a NON-CANONICAL paraphrase that the router was NOT
authored against, WITHOUT changing the question's meaning, its gold, its game, its version, or its
gtype/subtype. We deliberately:
    * replace the literal "version <n>" anchor with phrasings that DON'T contain the word "version"
      followed by a digit — ordinals ("the third edition"), update-relative ("as it stood after the
      third update"), dated revisions ("the rev-2026.03 release") — so the version REGEX fails and we
      see how far OURS falls back toward version-blind on exactly those queries;
    * replace each mode trigger phrase with a synonym the classifier does not key on ("what changed
      about X" -> "how was X modified"; "references another rule" -> "points to which provision";
      "in which version did X first appear" -> "at what point in the history was X introduced").

DETERMINISM / REPRODUCIBILITY
-----------------------------
Pure-Python, seeded. Each query selects its paraphrase variant from a fixed bank via a hash of its
qid + a global seed (default 13), so the paraphrased set is byte-stable across runs and machines (no
LLM call, no network). An OpenAI-based richer paraphraser is intentionally NOT used here so the
artifact is free and reproducible; the deterministic bank is sufficient to break the regex router.

The version number itself is NEVER removed from the *meaning* — it is re-encoded as an ordinal/dated
form. The eval still knows the gold version from the question's `version` field (untouched); only the
DISPLAYED query text is paraphrased, so router parse/classify is tested against language it did not
author, while gold remains a pure function of the log.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ── ordinal / word forms for the version number (NONE contain "version <digit>") ──────────────
ORD = {0: "initial", 1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
       6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
CARD = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
        6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _ordinal(n: int) -> str:
    return ORD.get(n, f"{n}th")


def _ver_phrase(n: int, variant: int) -> str:
    """Non-canonical ways to name version <n> — none match r'version\\s+\\d+'."""
    bank = [
        f"the {_ordinal(n)} edition",                 # "the third edition"
        f"as it stood after the {_ordinal(n)} update", # "...after the third update"
        f"the rev-2026.{n:02d} release",              # dated revision tag
        f"revision {CARD.get(n, n)}",                 # "revision three"  (word, not digit)
        f"the {_ordinal(n)}-issue text",              # "the third-issue text"
    ]
    return bank[variant % len(bank)]


def _between_phrase(a: int, b: int, variant: int) -> str:
    """Non-canonical 'between version a and version b' — avoids 'between version N and version M'."""
    bank = [
        f"going from the {_ordinal(a)} edition to the {_ordinal(b)} edition",
        f"across the span from revision {CARD.get(a, a)} through revision {CARD.get(b, b)}",
        f"between the {_ordinal(a)}-issue and {_ordinal(b)}-issue texts",
    ]
    return bank[variant % len(bank)]


def _seed_variant(qid: str, seed: int, mod: int = 5) -> int:
    """Deterministic per-question variant index in [0, mod)."""
    h = 0
    for ch in f"{seed}:{qid}":
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h % mod


# ── per-gtype paraphrase templates (placeholders filled from the parsed canonical query) ─────────
def _parse_canonical(it: dict):
    """Pull the human-visible slots out of a canonical query so we can re-template it.
    Returns a dict of slots or None if we don't recognize the template (then we leave it verbatim)."""
    q = it["query"]; gt = it["gtype"]; sub = it.get("subtype")
    m_game = re.search(r"\bIn ([^,]+?), ", q) or re.search(r"\bof ([A-Z][^.?]+?)\b", q)
    if gt == "point_in_time" and sub == "hierarchy":
        m = re.search(r"In the (.+?) chapter of (.+?), as of version (\d+), what is the rule on (.+?)\?$", q)
        if m:
            return {"kind": "hier", "section": m.group(1), "game": m.group(2),
                    "v": int(m.group(3)), "topic": m.group(4)}
    if gt == "point_in_time" and it.get("anchor") == "explicit":
        m = re.search(r"In (.+?), what does §(.+?) say at version (\d+)\?$", q)
        if m:
            return {"kind": "pit_expl", "game": m.group(1), "label": m.group(2), "v": int(m.group(3))}
    if gt == "point_in_time":
        m = re.search(r"In (.+?), what is the rule on (.+?), as of version (\d+)\?$", q)
        if m:
            return {"kind": "pit_impl", "game": m.group(1), "topic": m.group(2), "v": int(m.group(3))}
    if gt == "change_explicit":
        m = re.search(r"In (.+?), what changed about the rule on (.+?) at version (\d+)\?$", q)
        if m:
            return {"kind": "change_expl", "game": m.group(1), "topic": m.group(2), "v": int(m.group(3))}
    if gt == "change_implicit":
        m = re.search(r"In (.+?), which rules changed between version (\d+) and version (\d+)\?$", q)
        if m:
            return {"kind": "change_impl", "game": m.group(1), "a": int(m.group(2)), "b": int(m.group(3))}
    if gt == "cross_ref_temporal" and sub == "penalty":
        m = re.search(r"In (.+?), the rule on (.+?) references another rule\. "
                      r"What does that referenced rule state, as of version (\d+)\?$", q)
        if m:
            return {"kind": "xref_pen", "game": m.group(1), "topic": m.group(2), "v": int(m.group(3))}
    if gt == "cross_ref_temporal" and sub == "multihop":
        m = re.search(r"In (.+?), as of version (\d+), what does the rule referenced by the rule "
                      r"cross-referenced from the rule on (.+?) say\?$", q)
        if m:
            return {"kind": "xref_mh", "game": m.group(1), "v": int(m.group(2)), "topic": m.group(3)}
    if gt == "first_appearance":
        m = re.search(r"In (.+?), in which version did the rule on (.+?) first appear\?$", q)
        if m:
            return {"kind": "first_app", "game": m.group(1), "topic": m.group(2)}
    if gt == "version_index":
        m = re.search(r"How many versions of (.+?) exist, and what are they\?$", q)
        if m:
            return {"kind": "ver_idx", "game": m.group(1)}
    return None


def paraphrase_query(it: dict, seed: int = 13) -> str:
    """Return a NON-CANONICAL paraphrase of it['query'] (same meaning, no canonical trigger words /
    no 'version <digit>'). Falls back to the original text only if the template is unrecognized."""
    slots = _parse_canonical(it)
    if slots is None:
        return it["query"]
    var = _seed_variant(it["qid"], seed)
    g = slots.get("game")
    k = slots["kind"]
    vp = lambda n: _ver_phrase(n, var)  # noqa: E731

    if k == "pit_impl":
        bank = [
            f"For {g}, how does {slots['topic']} read in {vp(slots['v'])}?",
            f"Tell me what {slots['topic']} amounts to in {g} under {vp(slots['v'])}.",
            f"In {g}, taking {vp(slots['v'])}, what is stated about {slots['topic']}?",
        ]
        return bank[var % len(bank)]
    if k == "pit_expl":
        bank = [
            f"For {g}, what is the wording of §{slots['label']} under {vp(slots['v'])}?",
            f"In {g}, what does the provision numbered {slots['label']} read in {vp(slots['v'])}?",
        ]
        return bank[var % len(bank)]
    if k == "hier":
        bank = [
            f"Within the {slots['section']} chapter of {g}, under {vp(slots['v'])}, "
            f"how does {slots['topic']} read?",
            f"Looking at the {slots['section']} chapter of {g} in {vp(slots['v'])}, "
            f"what is stated about {slots['topic']}?",
        ]
        return bank[var % len(bank)]
    if k == "change_expl":
        # break "what changed about" -> "how was X modified" / "what was altered in"
        bank = [
            f"In {g}, how was {slots['topic']} modified at {vp(slots['v'])}?",
            f"For {g}, what was altered in {slots['topic']} when {vp(slots['v'])} landed?",
            f"In {g}, describe the amendment to {slots['topic']} introduced by {vp(slots['v'])}.",
        ]
        return bank[var % len(bank)]
    if k == "change_impl":
        bp = _between_phrase(slots["a"], slots["b"], var)
        bank = [
            f"In {g}, which provisions were amended {bp}?",
            f"For {g}, list the rules that shifted {bp}.",
            f"In {g}, what set of rules differs {bp}?",
        ]
        return bank[var % len(bank)]
    if k == "xref_pen":
        # break "references another rule" -> "points to which provision" / "directs you to which rule"
        bank = [
            f"In {g}, the rule on {slots['topic']} points to which provision, and what does that "
            f"provision state under {vp(slots['v'])}?",
            f"For {g}, the {slots['topic']} rule directs you to another rule — what does that rule "
            f"say in {vp(slots['v'])}?",
        ]
        return bank[var % len(bank)]
    if k == "xref_mh":
        # break "cross-referenced from" + double hop
        bank = [
            f"In {g}, under {vp(slots['v'])}, follow the pointer out of {slots['topic']} and then the "
            f"pointer out of that rule — what does the rule you land on state?",
            f"For {g} in {vp(slots['v'])}, the {slots['topic']} rule points to a rule that itself "
            f"points to a third rule; what does that third rule say?",
        ]
        return bank[var % len(bank)]
    if k == "first_app":
        # break "in which version did ... first appear"
        bank = [
            f"At what point in {g}'s history was the rule on {slots['topic']} introduced?",
            f"When in the evolution of {g} did {slots['topic']} get added?",
        ]
        return bank[var % len(bank)]
    if k == "ver_idx":
        # break "how many versions ... what are they"
        bank = [
            f"Enumerate the editions of {g} that have been issued.",
            f"Which releases of {g} exist?",
        ]
        return bank[var % len(bank)]
    return it["query"]


def paraphrase_items(items: list, seed: int = 13) -> list:
    """Return a deep-ish copy of items with query replaced by its paraphrase. version/gtype/subtype/
    gold are UNTOUCHED (gold stays a pure function of the log; only the displayed query changes)."""
    out = []
    for it in items:
        nit = dict(it)
        nit["query"] = paraphrase_query(it, seed)
        nit["canonical_query"] = it["query"]  # keep the original for audit
        out.append(nit)
    return out


def main():
    ap = argparse.ArgumentParser(description="deterministic query paraphraser (H5 robustness)")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--out", default="games_bench/data/questions_paraphrased.json")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    items = json.loads((REPO / args.questions).read_text())
    para = paraphrase_items(items, args.seed)
    # sanity: paraphrase must NOT reintroduce the canonical version anchor or canonical triggers
    VER_RE = re.compile(r"version\s+\d+", re.I)
    bad = [p["qid"] for p in para if VER_RE.search(p["query"])]
    n_changed = sum(1 for p in para if p["query"] != p["canonical_query"])
    outp = REPO / args.out
    outp.write_text(json.dumps(para, indent=0))
    print(f"paraphrased {len(para)} questions ({n_changed} actually rewritten); "
          f"{len(bad)} still contain literal 'version <n>' (should be 0): {bad[:5]}")
    print(f"wrote {outp}")


if __name__ == "__main__":
    raise SystemExit(main())
