#!/usr/bin/env python3
"""IAA (inter-annotator agreement) harness — the benchmark's needs-human study,
packaged so the humans only fill in ratings.

  STUDY A — question/gold faithfulness (n=100, stratified):
      "Is the gold a correct, complete answer to the question?"  yes / no / unclear
  STUDY B — scorer agreement on REAL model answers (n=150, stratified, blinded;
      over-samples disputed zones: judge-vs-containment disagreements and span
      categories where paraphrase scoring was contentious):
      "Is the model's answer correct given the question and gold?"  yes / no / unclear
      (the containment scorer's verdict is hidden in a separate key file)

Build:    python -m games_bench.iaa_harness --build
          -> games_bench/data/iaa/study_A.csv, study_B.csv  (one copy per rater)
          -> games_bench/data/iaa/_study_keys.json          (DO NOT open before rating)
Analyze:  python -m games_bench.iaa_harness --analyze rater1_A.csv rater2_A.csv \
              rater1_B.csv rater2_B.csv
          -> Cohen's kappa per study, human-vs-containment agreement + FP/FN (study B)

Sampling is seeded (reproducible); sheets are order-randomized and system-blinded.
Stored answers are truncated at 120-160 chars (marked); raters use 'unclear' when
the cut prevents judgment — such items are excluded from agreement denominators.
"""
from __future__ import annotations
import csv, json, random, sys, collections
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "games_bench" / "data"
IAA = DATA / "iaa"
SEED = 2026


def _kappa(a, b):
    """Cohen's kappa for two equal-length label lists."""
    assert len(a) == len(b) and a
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def build():
    from games_bench.v4_games import GAMES, _corpus, derive_gold
    from games_bench.v4h_gen import build_games, _corpus as _hc
    from games_bench.v4_validation import _row_accepts
    from games_bench.v4_score2 import ok2
    rng = random.Random(SEED)
    IAA.mkdir(exist_ok=True)

    # ── STUDY A: question/gold pairs across all three corpora ──
    pool_a = []
    for game in GAMES:
        corpus = _corpus(game)
        for q in game["questions"]:
            try:
                _v, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            pool_a.append({"corpus": "controlled-32", "category": q["category"],
                           "query": q["query"], "gold": gold})
    for fam in ("a", "b"):
        for game in build_games(family=fam):
            corpus = _hc(game)
            for q in game["questions"]:
                _v, gold = derive_gold(game, corpus, q)
                pool_a.append({"corpus": f"generated-{fam.upper()}", "category": q["category"],
                               "query": q["query"], "gold": gold})
    by_cat = collections.defaultdict(list)
    for it in pool_a:
        by_cat[it["category"]].append(it)
    per_cat = max(1, 100 // len(by_cat))
    sample_a = []
    for c, items in sorted(by_cat.items()):
        rng.shuffle(items)
        sample_a.extend(items[:per_cat])
    rng.shuffle(sample_a)
    sample_a = sample_a[:100]

    with open(IAA / "study_A.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question", "gold_answer",
                    "RATING (yes / no / unclear)", "optional_note"])
        for i, it in enumerate(sample_a):
            w.writerow([f"A{i:03d}", it["query"], it["gold"], "", ""])

    # ── STUDY B: real stored model answers, over-sampling disputed zones ──
    rows = json.loads((DATA / "v4_eval.json").read_text())["rows"]
    accepts = _row_accepts()
    seen = collections.Counter()
    pool_b = []
    for r in rows:
        idx = seen[r["game"]]; seen[r["game"]] += 1
        _qp, acc = accepts[r["game"]][idx]
        for s in ("ours", "fair"):
            ans = r.get(f"{s}_ans", "")
            det = ok2(ans, acc)
            if det is None or not ans:
                continue
            jud = str(r.get(s)).lower() in ("true", "1")
            pool_b.append({"category": r["category"], "query": r["query"],
                           "gold": r["gold"], "answer": ans,
                           "scorer": bool(det), "disputed": jud != bool(det),
                           "truncated": len(ans) >= 155})
    fr = json.loads((DATA / "v4_frontier32.json").read_text())
    # frontier rows: paraphrase-style strong-model answers (need gold per row)
    gold_map = {}
    for game in GAMES:
        corpus = _corpus(game)
        for q in game["questions"]:
            try:
                _v, g = derive_gold(game, corpus, q)
                gold_map.setdefault((game["id"], q["category"]), []).append((q["query"], g))
            except Exception:
                pass
    fr_seen = collections.Counter()
    for r in fr["rows"]:
        key = (r["game"], r["category"])
        lst = gold_map.get(key, [])
        i = fr_seen[key]; fr_seen[key] += 1
        if i >= len(lst):
            continue
        qq, g = lst[i]
        pool_b.append({"category": r["category"], "query": qq, "gold": g,
                       "answer": r["answer"], "scorer": bool(r["correct"]),
                       "disputed": False, "truncated": len(r["answer"]) >= 115,
                       "strong_model": True})
    disputed = [b for b in pool_b if b["disputed"]]
    strong = [b for b in pool_b if b.get("strong_model")]
    rest = [b for b in pool_b if not b["disputed"] and not b.get("strong_model")]
    rng.shuffle(disputed); rng.shuffle(strong); rng.shuffle(rest)
    sample_b = disputed[:60] + strong[:45] + rest[:45]
    rng.shuffle(sample_b)

    with open(IAA / "study_B.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question", "gold_answer", "model_answer",
                    "answer_may_be_truncated", "RATING (yes / no / unclear)", "optional_note"])
        for i, it in enumerate(sample_b):
            w.writerow([f"B{i:03d}", it["query"], it["gold"], it["answer"],
                        "TRUNCATED" if it["truncated"] else "", "", ""])

    (IAA / "_study_keys.json").write_text(json.dumps({
        "seed": SEED,
        "study_B_scorer_verdicts": {f"B{i:03d}": it["scorer"] for i, it in enumerate(sample_b)},
        "study_B_strata": {f"B{i:03d}": ("disputed" if it["disputed"] else
                                          "strong_model" if it.get("strong_model") else "regular")
                           for i, it in enumerate(sample_b)},
        "study_B_categories": {f"B{i:03d}": it["category"] for i, it in enumerate(sample_b)},
    }, indent=2))
    print(f"built: {IAA}/study_A.csv ({len(sample_a)} items), study_B.csv ({len(sample_b)} items)")
    print("Give each rater a COPY of each CSV; they fill the RATING column only.")
    print("Do NOT open _study_keys.json until both raters are done.")
    return 0


def _read_ratings(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rid = row["item_id"]
            rat = (row.get("RATING (yes / no / unclear)") or "").strip().lower()
            if rat in ("yes", "no", "unclear", "y", "n", "u"):
                out[rid] = {"y": "yes", "n": "no", "u": "unclear"}.get(rat, rat)
    return out


def analyze(paths):
    a1, a2 = _read_ratings(paths[0]), _read_ratings(paths[1])
    common = [k for k in a1 if k in a2 and a1[k] != "unclear" and a2[k] != "unclear"]
    print(f"STUDY A — {len(common)} doubly-rated items (unclear excluded)")
    print(f"  Cohen's kappa: {_kappa([a1[k] for k in common], [a2[k] for k in common]):.3f}")
    print(f"  both-yes (gold faithful): "
          f"{sum(1 for k in common if a1[k] == a2[k] == 'yes')}/{len(common)}")
    if len(paths) >= 4:
        b1, b2 = _read_ratings(paths[2]), _read_ratings(paths[3])
        keys = json.loads((IAA / "_study_keys.json").read_text())
        sv = keys["study_B_scorer_verdicts"]; strata = keys["study_B_strata"]
        common = [k for k in b1 if k in b2 and b1[k] != "unclear" and b2[k] != "unclear"]
        print(f"\nSTUDY B — {len(common)} doubly-rated items")
        print(f"  Cohen's kappa (rater-rater): "
              f"{_kappa([b1[k] for k in common], [b2[k] for k in common]):.3f}")
        agreed = [k for k in common if b1[k] == b2[k]]
        fp = sum(1 for k in agreed if sv[str(k)] and b1[k] == "no")
        fn = sum(1 for k in agreed if not sv[str(k)] and b1[k] == "yes")
        print(f"  human-consensus vs containment on {len(agreed)} agreed items: "
              f"match {len(agreed) - fp - fn}, scorer FP {fp}, scorer FN {fn}")
        for st in ("disputed", "strong_model", "regular"):
            ks = [k for k in agreed if strata[str(k)] == st]
            if ks:
                m = sum(1 for k in ks if (b1[k] == 'yes') == sv[str(k)])
                print(f"    [{st:<12}] scorer-human agreement {m}/{len(ks)}")
    return 0


if __name__ == "__main__":
    if "--build" in sys.argv:
        raise SystemExit(build())
    if "--analyze" in sys.argv:
        i = sys.argv.index("--analyze")
        raise SystemExit(analyze(sys.argv[i + 1:]))
    print(__doc__)
