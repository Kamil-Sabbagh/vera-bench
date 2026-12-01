#!/usr/bin/env python3
"""Games benchmark — ROUTER-PARAPHRASE ROBUSTNESS (H5).

Honest answer to the reviewer critique that the honest router's regexes (parse_version / classify_mode
in evaluate_honest.py) match the generator's OWN templates, so router=100% is circular.

What this does (reproducible, no LLM):
  1. Builds a deterministic paraphrased question set (games_bench.paraphrase) that rewrites every query
     into a NON-CANONICAL phrasing the router was not authored against (ordinal/dated version forms,
     synonymous mode triggers) — same meaning, same gold, same version/gtype.
  2. Measures, on CANONICAL vs PARAPHRASED:
        * router mode-accuracy        (classify_mode == gold gtype)
        * router version-parse-acc    (parse_version == gold version, over versioned Qs)
        * OURS retrieval acc@1 OVERALL          (via evaluate_honest --json -> retr_overall_ours)
        * OURS retrieval acc@1 on VERSION-AWARE categories (point_in_time + change_explicit, the
          categories whose correctness depends on resolving the asked version; computed from
          per_category_ours).
  3. Prints a canonical-vs-paraphrased table with the honest DELTA, and (with --json) emits the block
        {"paraphrase_robustness": {"canonical": {...}, "paraphrased": {...}, "delta": {...}}}
     for both main and held-out corpora.

This does NOT touch evaluate_honest's --json guard contract: it shells out to evaluate_honest as a
subprocess and reads its existing JSON, then computes the router metrics itself.
"""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
from games_bench.evaluate_honest import parse_version, classify_mode
from games_bench.paraphrase import paraphrase_items

# Version-aware retrieval categories: their acc@1 depends on resolving the asked version.
VERSION_AWARE_CATS = ("point_in_time", "change_explicit")


def _load_env() -> dict:
    env = os.environ.copy()
    envf = REPO / ".env"
    if envf.exists():
        for line in envf.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


ENV = _load_env()


def router_metrics(items: list) -> dict:
    """Router mode-accuracy and version-parse-accuracy (real regex parse vs gold)."""
    mode_ok = ver_ok = ver_tot = 0
    for it in items:
        if classify_mode(it["query"]) == it["gtype"]:
            mode_ok += 1
        if it.get("version") is not None:
            ver_tot += 1
            if parse_version(it["query"]) == it["version"]:
                ver_ok += 1
    return {
        "n": len(items),
        "mode_acc": 100.0 * mode_ok / max(len(items), 1),
        "version_parse_acc": 100.0 * ver_ok / max(ver_tot, 1),
        "n_versioned": ver_tot,
    }


def ours_acc(corpus: str, questions_path: Path, embedder: str) -> dict:
    """Run evaluate_honest --json and read OURS overall + version-aware-cat acc@1."""
    r = subprocess.run(
        [sys.executable, "-m", "games_bench.evaluate_honest", "--corpus", corpus,
         "--questions", str(questions_path), "--embedder", embedder, "--json"],
        cwd=str(REPO), env=ENV, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"evaluate_honest failed on {questions_path}:\n{(r.stdout + r.stderr)[-800:]}")
    d = json.loads(lines[-1])
    per = d.get("per_category_ours", {})
    # version-aware acc@1: weight the two version-aware categories by their question counts so the number
    # is the OURS acc@1 restricted to version-aware retrieval (recomputed from the per-category means and
    # the retr counts is not directly available, so we report the simple mean of the present cats and the
    # raw per-cat values for transparency).
    va = [per[c] for c in VERSION_AWARE_CATS if c in per]
    return {
        "overall_acc1": d["retr_overall_ours"],
        "version_aware_cats_acc1": (sum(va) / len(va)) if va else 0.0,
        "per_category": {c: per.get(c) for c in per},
        "version_filter": d.get("version_filter"),
        "dense_flat": d.get("dense_flat"),
        "router_version_acc": d.get("router_version_acc"),
        "router_mode_acc": d.get("router_mode_acc"),
    }


def robustness_for(corpus: str, questions: str, embedder: str, seed: int) -> dict:
    canon_path = REPO / questions
    canon_items = json.loads(canon_path.read_text())
    para_items = paraphrase_items(canon_items, seed)
    # write the paraphrased set next to the canonical one (audit + reproducibility)
    para_path = canon_path.with_name(canon_path.stem + "_paraphrased.json")
    para_path.write_text(json.dumps(para_items, indent=0))

    rc, rp = router_metrics(canon_items), router_metrics(para_items)
    oc = ours_acc(corpus, canon_path, embedder)
    op = ours_acc(corpus, para_path, embedder)

    canonical = {
        "router_mode_acc": rc["mode_acc"],
        "router_version_parse_acc": rc["version_parse_acc"],
        "ours_overall_acc1": oc["overall_acc1"],
        "ours_version_aware_cats_acc1": oc["version_aware_cats_acc1"],
        "n": rc["n"], "n_versioned": rc["n_versioned"],
        "ours_per_category": oc["per_category"],
    }
    paraphrased = {
        "router_mode_acc": rp["mode_acc"],
        "router_version_parse_acc": rp["version_parse_acc"],
        "ours_overall_acc1": op["overall_acc1"],
        "ours_version_aware_cats_acc1": op["version_aware_cats_acc1"],
        "n": rp["n"], "n_versioned": rp["n_versioned"],
        "ours_per_category": op["per_category"],
    }
    delta = {k: paraphrased[k] - canonical[k] for k in
             ("router_mode_acc", "router_version_parse_acc", "ours_overall_acc1",
              "ours_version_aware_cats_acc1")}
    return {"canonical": canonical, "paraphrased": paraphrased, "delta": delta,
            "paraphrased_file": str(para_path), "seed": seed}


def _fmt_row(name: str, c, p) -> str:
    return f"{name:<34}{c:>12.1f}{p:>14.1f}{p - c:>13.1f}"


def print_report(tag: str, rb: dict):
    c, p = rb["canonical"], rb["paraphrased"]
    print("=" * 100)
    print(f"ROUTER-PARAPHRASE ROBUSTNESS — {tag}  (canonical templates vs deterministic paraphrases, seed={rb['seed']})")
    print("Honest test: the regex router (parse_version/classify_mode) was authored against the canonical")
    print("templates. Paraphrasing into non-canonical phrasings the router never saw shows how much of the")
    print("'100% router' and the OURS version-aware advantage was template-matching vs language understanding.")
    print("=" * 100)
    print(f"{'metric':<34}{'canonical':>12}{'paraphrased':>14}{'Δ (para−canon)':>13}")
    print(_fmt_row("router mode-acc (%)", c["router_mode_acc"], p["router_mode_acc"]))
    print(_fmt_row("router version-parse-acc (%)", c["router_version_parse_acc"], p["router_version_parse_acc"]))
    print(_fmt_row("OURS retrieval overall acc@1 (%)", c["ours_overall_acc1"], p["ours_overall_acc1"]))
    print(_fmt_row("OURS version-aware-cats acc@1 (%)", c["ours_version_aware_cats_acc1"], p["ours_version_aware_cats_acc1"]))
    print(f"  (version-aware cats = {', '.join(VERSION_AWARE_CATS)};  n={c['n']}, versioned={c['n_versioned']})")
    print(f"  paraphrased set written to: {rb['paraphrased_file']}")
    print()


def main():
    ap = argparse.ArgumentParser(description="router-paraphrase robustness (H5)")
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--corpus-heldout", default="games_bench/data/corpus_heldout.json")
    ap.add_argument("--questions-heldout", default="games_bench/data/questions_heldout.json")
    ap.add_argument("--embedder", default="te3-small")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-heldout", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()

    rb_main = robustness_for(args.corpus, args.questions, args.embedder, args.seed)
    rb_held = None if args.no_heldout else robustness_for(
        args.corpus_heldout, args.questions_heldout, args.embedder, args.seed)

    if args.as_json:
        out = {"paraphrase_robustness": {"main": rb_main}}
        if rb_held is not None:
            out["paraphrase_robustness"]["heldout"] = rb_held
        print(json.dumps(out))
        return 0

    print_report("MAIN", rb_main)
    if rb_held is not None:
        print_report("HELD-OUT", rb_held)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
