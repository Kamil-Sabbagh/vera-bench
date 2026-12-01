#!/usr/bin/env python3
"""Post-hoc confidence intervals for a tgrag_ectqa_*.json artifact (read-only; safe to run while a
harness run is still writing — operates on the saved rows, not the live process).

For each mode present (naive / vaware / tgrag) reports mean accuracy + a percentile bootstrap 95% CI,
and for the key contrasts reports the PAIRED delta + CI (same resampled questions on both sides):
  vaware - naive   : how much the temporal filter buys over version-blind
  tgrag  - vaware  : how much the GRAPH buys OVER the graph-free temporal filter  <- the load-bearing one
  tgrag  - naive   : total graph-system lift

Cluster option (--by-company) resamples whole companies, not i.i.d. questions, for a conservative CI.

Usage:
  python scripts/tgrag_ci.py games_bench/data/tgrag_ectqa_deepseek-chat_e5-large.json
  python scripts/tgrag_ci.py <artifact> --by-company --nboot 10000
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

MODES = ("naive", "vtext", "vaware", "tgrag", "hipporag", "lightrag")
PAIRS = [("vaware", "naive"), ("vtext", "naive"), ("vaware", "vtext"),
         ("tgrag", "vaware"), ("tgrag", "vtext"), ("tgrag", "naive"),
         ("hipporag", "naive"), ("hipporag", "vaware"),
         ("lightrag", "naive"), ("lightrag", "vaware")]


def _score(cell):
    """Per-question accuracy in [0,1]. Schema-aware (audit round-2 A-F3/B-F5): full-rubric rows carry
    {correct,refusal,incorrect} element counts -> normalize; legacy scalar rows carry only a 'correct'
    fraction -> return it as-is (normalizing would binarize 0.5 to 1.0)."""
    if not isinstance(cell, dict):
        return None
    if "refusal" not in cell and "incorrect" not in cell:
        return float(cell.get("correct", 0.0))            # legacy scalar schema
    c = float(cell.get("correct", 0.0)); r = float(cell.get("refusal", 0.0)); i = float(cell.get("incorrect", 0.0))
    tot = c + r + i
    return (c / tot) if tot > 0 else 0.0


_COMPANIES = None
def _company_list():
    """The 24 ECT-QA company names, read from the corpus (cluster keys for --by-company)."""
    global _COMPANIES
    if _COMPANIES is None:
        root = Path(__file__).resolve().parent.parent
        committed = root / "games_bench" / "data" / "ectqa_companies.json"
        if committed.exists():                              # auditable without the corpus (supervisor MW6)
            names = set(json.loads(committed.read_text()))
        else:
            import gzip
            corpus = root / "external_benchmarks" / "Temporal-GraphRAG" / "ect-qa" / "corpus" / "base.jsonl.gz"
            names = {json.loads(line)["company_name"] for line in gzip.open(corpus, "rt")}
        _COMPANIES = sorted(names, key=len, reverse=True)   # longest-first so substrings don't shadow
    return _COMPANIES


def _company(q):
    """Cluster key: ALL companies named in the question, as a composite key (supervisor
    MW6: first-match assignment mis-clustered 124 multi-company questions; a question
    naming companies A and B is its own cluster, correlated with both)."""
    ql = (q or "").lower()
    hits = []
    for name in _company_list():
        core = re.sub(r",? (inc|corp|corporation|company|co|plc|group|holdings)\.?$", "", name, flags=re.I).strip()
        if name.lower() in ql or (len(core) > 3 and core.lower() in ql):
            hits.append(name)
    return " + ".join(sorted(hits)) if hits else "_unmatched"


def _verabench(d, nboot, seed):
    """Direction-B artifact (rows carry system/gid/cat/hit): game-level paired bootstrap, overall and
    per-category, for tgrag-graph vs fair-flat@5. (Audit R5/A-F6: the CI script must cover the headline
    VERA artifact.)"""
    rows = [r for r in d["rows"] if r.get("hit") is not None and r["system"] != "structured"]
    rng = np.random.default_rng(seed)
    def paired_by_game(rs):
        # standard cluster bootstrap: paired per-question diffs grouped by game; resample GAMES,
        # pool their questions (question-weighted mean), so unequal per-game counts are honored.
        per = {}
        for r in rs:
            per.setdefault(r["gid"], {}).setdefault(r["system"], {})[r["qid"]] = float(bool(r["hit"]))
        game_diffs = []
        for g, v in per.items():
            if "fair-flat@5" not in v or "tgrag-graph" not in v:
                continue
            qids = sorted(set(v["fair-flat@5"]) & set(v["tgrag-graph"]))
            game_diffs.append([v["tgrag-graph"][q] - v["fair-flat@5"][q] for q in qids])
        pooled = np.concatenate([np.array(gd) for gd in game_diffs])
        idx = np.arange(len(game_diffs))
        boots = []
        for _ in range(nboot):
            pick = rng.choice(idx, len(idx), replace=True)
            boots.append(np.mean(np.concatenate([np.array(game_diffs[i]) for i in pick])))
        return pooled.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(game_diffs), len(pooled)
    m, lo, hi, ng, nq = paired_by_game(rows)
    print(f"OVERALL   tgrag − fair: {m:+.3f}  95% CI [{lo:+.3f},{hi:+.3f}]  ({ng} games, n={nq}/arm)")
    print("\nper-category (game-level paired):")
    for cat in sorted({r["cat"] for r in rows}):
        sub = [r for r in rows if r["cat"] == cat]
        m, lo, hi, ng, nq = paired_by_game(sub)
        sig = "—" if lo <= 0 <= hi else ("+" if lo > 0 else "-")
        print(f"  {cat:22s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]  n={nq}/arm  {sig}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact")
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--by-company", action="store_true", help="cluster-resample whole companies (conservative)")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()

    d = json.loads(Path(a.artifact).read_text())
    if d.get("rows") and isinstance(d["rows"][0], dict) and "system" in d["rows"][0]:
        print(f"{Path(a.artifact).name}: Direction-B artifact · nboot={a.nboot}")
        return _verabench(d, a.nboot, a.seed)
    rows = d.get("rows", [])
    modes = [m for m in MODES if any(isinstance(r.get(m), dict) for r in rows)]
    print(f"{Path(a.artifact).name}: n={len(rows)} rows · modes={modes} · reader={d.get('reader')} "
          f"embedder={d.get('embedder')} · nboot={a.nboot}{' · cluster=company' if a.by_company else ''}\n")

    # per-mode score vectors aligned by question index (None -> question dropped for that mode)
    S = {m: np.array([_score(r.get(m)) if isinstance(r.get(m), dict) else np.nan for r in rows]) for m in modes}
    clusters = np.array([_company(r.get("q", "")) for r in rows])
    uniq = np.unique(clusters)
    rng = np.random.default_rng(a.seed)

    def boot_means(vec):
        """bootstrap distribution of the mean of vec (nan-aware), i.i.d. or by cluster."""
        out = np.empty(a.nboot)
        idx_all = np.arange(len(vec))
        for b in range(a.nboot):
            if a.by_company:
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                idx = np.concatenate([idx_all[clusters == c] for c in pick])
            else:
                idx = rng.integers(0, len(vec), len(vec))
            v = vec[idx]; v = v[~np.isnan(v)]
            out[b] = v.mean() if len(v) else np.nan
        return out

    print("mode      mean    95% CI            n")
    for m in modes:
        v = S[m]; n = int((~np.isnan(v)).sum())
        bm = boot_means(v); lo, hi = np.nanpercentile(bm, [2.5, 97.5])
        print(f"{m:8s} {np.nanmean(v):.3f}   [{lo:.3f}, {hi:.3f}]   {n}")

    print("\npaired contrast        delta    95% CI              signif")
    for hi_m, lo_m in PAIRS:
        if hi_m not in modes or lo_m not in modes:
            continue
        diff = S[hi_m] - S[lo_m]                       # paired per-question; nan where either missing
        out = np.empty(a.nboot); idx_all = np.arange(len(diff))
        for b in range(a.nboot):
            if a.by_company:
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                idx = np.concatenate([idx_all[clusters == c] for c in pick])
            else:
                idx = rng.integers(0, len(diff), len(diff))
            dv = diff[idx]; dv = dv[~np.isnan(dv)]
            out[b] = dv.mean() if len(dv) else np.nan
        lo, hi = np.nanpercentile(out, [2.5, 97.5])
        sig = "—" if (lo <= 0 <= hi) else ("+" if lo > 0 else "-")
        print(f"{hi_m:>6s} - {lo_m:<6s}     {np.nanmean(diff):+.3f}   [{lo:+.3f}, {hi:+.3f}]     {sig}")

    print("\nreading: 'tgrag - vaware' CI overlapping 0  =>  the GRAPH adds nothing beyond the graph-free")
    print("         temporal filter (the thesis). A clearly + CI  =>  the graph does add capability.")


if __name__ == "__main__":
    raise SystemExit(main())
