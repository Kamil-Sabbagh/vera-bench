#!/usr/bin/env python3
"""Analytic / aggregate questions — the strongest structural-advantage category.

The answer to "which game has the most amendments?" or "how many rules are in force
on date X?" is an EMERGENT property of the whole corpus — it appears in NO single
clause. So:
  * pure RETRIEVAL (dense/BM25) is CATEGORICALLY unable to answer (it retrieves
    documents; the fact is in no document) → ~0%, not reader noise.
  * the GRAPH answers with one aggregation (COUNT/GROUP BY/ORDER BY, or a version-
    interval count) → exact, O(query), scales to any corpus.
  * a long-context LLM that reads the whole corpus can APPROXIMATE but is non-exact
    and degrades with scale.

Requires structural VARIATION across games (the 32 base games are identical, so
every aggregate would be a degenerate tie). We add it NON-BREAKINGLY: extra §3.1.1
amendments at new editions (→ more amendments / editions / changes-to-one-rule) and
extra §4 clauses (→ more rules). The base structure + the multi-hop chain are kept,
so the existing core questions still resolve. Deterministic gold is computed from
the varied corpus. Run: python -m games_bench.v4_analytic   (add --with-LC for the
long-context baseline).
"""
from __future__ import annotations
import re, sys, json, copy, collections
from pathlib import Path
import numpy as np

from games_bench.core import Corpus
from games_bench.v4_pilot import build_ops
from games_bench.v4_games import GAMES

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
        8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
        14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen"}

# ── structural variation profile per game: (extra §3.1.1 amendments, extra reissue
#    editions with no change, extra §4 clauses). Hand-assigned for a wide spread
#    with UNIQUE argmaxes on each aggregate (verified at build time).
PROFILES = {
    "veridian": (0, 4, 1), "emberwright": (1, 0, 2), "tideglass": (0, 1, 6),
    "quillmark": (2, 0, 0), "lanternfall": (0, 2, 1), "cogfair": (1, 1, 3),
    "saltreach": (0, 0, 2), "brackenmoot": (3, 0, 1), "hollowtide": (0, 3, 0),
    "spindlewick": (1, 0, 4), "gravelast": (0, 0, 1), "mirementh": (2, 1, 0),
    "verdance": (0, 0, 2), "stormhaul": (1, 2, 1), "glasswend": (0, 0, 5),
    "frostmere": (4, 0, 0), "loomhaven": (0, 1, 1), "quarrowend": (1, 0, 0),
    "thornmoot": (0, 0, 3), "pitchwell": (2, 0, 1), "verdigris": (0, 6, 0),
    "hearthmoor": (1, 0, 2), "sablewood": (0, 0, 1), "marrowdeep": (5, 0, 0),
    "inkfen": (0, 1, 0), "reedmarsh": (1, 0, 7), "tallowmere": (0, 0, 1),
    "garnetfall": (2, 0, 0), "bellwether": (0, 2, 2), "driftspar": (1, 0, 1),
    "coombe": (0, 0, 0), "oakbark": (3, 1, 1),
}


def vary(game: dict) -> dict:
    """Return a structurally-varied copy of `game` per its profile. Additive only
    (extends years/amendments/tree); never removes — so existing questions stand."""
    amends, reissues, clauses = PROFILES[game["id"]]
    g = copy.deepcopy(game)
    years = list(g["years"]); last = years[-1]
    for _ in range(amends + reissues):
        last += 5; years.append(last)
    g["years"] = years
    # §3.1.1 v0 text → new numeric variants for the extra amendments
    base = next(t for (lbl, k, p, topic, t) in game["tree"] if lbl == "3.1.1")
    seq = [13, 12, 14, 11, 15, 18][:amends]
    base_n = len(game["amendments"])                      # 4
    for k in range(amends):
        num = base_n + k + 1
        v = 4 + k + 1                                     # new edition index 5,6,…
        newtext = re.sub(r"scores \w+ points?", f"scores {NUMW[seq[k]]} points", base, count=1)
        g["amendments"].append({"v": v, "number": num, "year": years[v],
                                "changes": [("REPLACE_TEXT", "3.1.1", newtext)]})
    if clauses > 0:
        g["tree"].append(("4", "chapter", None, "Supplementary Provisions", None))
        g["tree"].append(("4.1", "section", "4", "General", None))
        for j in range(clauses):
            g["tree"].append((f"4.1.{j+1}", "article", "4.1", f"supplementary provision {j+1}",
                              f"Supplementary provision {j+1} of the {game['id']} rules, retained "
                              f"for reference and not otherwise scored."))
    return g


def build_varied():
    """[(game_varied, corpus)] with invariants checked."""
    out = []
    for game in GAMES:
        gv = vary(game)
        corpus = Corpus(build_ops(gv))
        if corpus.check_invariants():
            raise SystemExit(f"{gv['id']} INVARIANT VIOLATION after variation")
        out.append((gv, corpus))
    return out


# ── ground-truth structural metrics per game (deterministic, from the log) ───
def metrics(gv: dict, corpus: Corpus) -> dict:
    g = gv["id"]; max_v = corpus.max_v

    def articles_at(v):
        s = corpus.at(v)
        return [uid for uid, n in s.nodes.items() if n["kind"] == "article"]

    # times each clause's TEXT changed across editions (an amendment touching it)
    amend_count = collections.Counter()
    for am in gv["amendments"]:
        for ch in am["changes"]:
            lbl = ch[1] if ch[0] != "INSERT" else ch[1][0]
            amend_count[lbl] += 1
    return dict(
        id=g,
        n_amendments=len(gv["amendments"]),
        n_editions=len(gv["years"]),
        n_articles_now=len(articles_at(max_v)),
        most_amended_label=max(amend_count, key=amend_count.get),
        most_amended_count=max(amend_count.values()),
        amend_count=dict(amend_count),
        years=list(gv["years"]),
        max_v=max_v,
    )


def articles_in_force(gv, corpus, year):
    """# of articles in force in the edition active at `year`."""
    years = gv["years"]
    inforce = [v for v, y in enumerate(years) if y <= year]
    v = min(inforce[-1] if inforce else 0, corpus.max_v)
    s = corpus.at(v)
    return sum(1 for _u, n in s.nodes.items() if n["kind"] == "article")


# ── analytic question set + deterministic gold (computed below in run) ───────
ANALYTIC = [
    {"id": "most_amendments", "kind": "argmax_game",
     "query": "Across all games in the benchmark, which game has the greatest number of amendments?"},
    {"id": "most_editions", "kind": "argmax_game",
     "query": "Across all games in the benchmark, which game has the greatest number of dated editions?"},
    {"id": "most_amended_rule_game", "kind": "argmax_game",
     "query": "Across all games, which game contains the single rule that has been amended the most times?"},
    {"id": "most_rules_2015", "kind": "argmax_game",
     "query": "Across all games, which game has the greatest number of individual rules in force as of 2015?"},
    {"id": "total_amendments", "kind": "count",
     "query": "Across the entire benchmark, how many amendments are there in total?"},
    {"id": "max_amend_count", "kind": "count",
     "query": "Across the entire corpus, how many times has the single most-frequently-amended rule been amended?"},
]


def compute_gold(varied):
    M = [metrics(gv, c) for gv, c in varied]
    by_amend = max(M, key=lambda m: m["n_amendments"])
    by_edit = max(M, key=lambda m: m["n_editions"])
    by_rule = max(M, key=lambda m: m["most_amended_count"])
    rules_2015 = {m["id"]: articles_in_force(gv, c, 2015) for (gv, c), m in zip(varied, M)}
    by_rules = max(rules_2015, key=rules_2015.get)
    gold = {
        "most_amendments": by_amend["id"],
        "most_editions": by_edit["id"],
        "most_amended_rule_game": by_rule["id"],
        "most_rules_2015": by_rules,
        "total_amendments": sum(m["n_amendments"] for m in M),
        "max_amend_count": max(m["most_amended_count"] for m in M),
    }
    # uniqueness assertions (a degenerate tie => the question is ill-posed)
    def unique(keyfn, label):
        vals = sorted((keyfn(m) for m in M), reverse=True)
        if vals[0] == vals[1]:
            print(f"  !! WARNING: non-unique argmax for {label} ({vals[0]}=={vals[1]}) — tweak PROFILES")
    unique(lambda m: m["n_amendments"], "most_amendments")
    unique(lambda m: m["n_editions"], "most_editions")
    unique(lambda m: m["most_amended_count"], "most_amended_rule_game")
    rv = sorted(rules_2015.values(), reverse=True)
    if rv[0] == rv[1]:
        print(f"  !! WARNING: non-unique argmax for most_rules_2015 ({rv[0]}=={rv[1]})")
    return gold, M, rules_2015


# ── systems ──────────────────────────────────────────────────────────────────
def ours_answer(qid, varied, M):
    """OURS = exact aggregation over the graph structure (Cypher-equivalent)."""
    if qid == "most_amendments":
        return max(M, key=lambda m: m["n_amendments"])["id"]
    if qid == "most_editions":
        return max(M, key=lambda m: m["n_editions"])["id"]
    if qid == "most_amended_rule_game":
        return max(M, key=lambda m: m["most_amended_count"])["id"]
    if qid == "most_rules_2015":
        d = {m["id"]: articles_in_force(gv, c, 2015) for (gv, c), m in zip(varied, M)}
        return max(d, key=d.get)
    if qid == "total_amendments":
        return sum(m["n_amendments"] for m in M)
    if qid == "max_amend_count":
        return max(m["most_amended_count"] for m in M)


def sql_answers(varied, M):
    """SQL/metadata-index baseline (the judges' fair competent baseline). Loads the
    SAME structural facts the graph has into SQLite and answers every aggregate with
    one SELECT … GROUP BY/ORDER BY. Expected to TIE the graph — which is the honest
    point: these aggregates need STRUCTURED COMPUTATION, not a graph specifically."""
    import sqlite3
    con = sqlite3.connect(":memory:"); cur = con.cursor()
    cur.execute("CREATE TABLE games(id TEXT, n_amendments INT, n_editions INT)")
    cur.execute("CREATE TABLE clauses(game TEXT, label TEXT, n_amends INT)")
    cur.execute("CREATE TABLE live2015(game TEXT, n INT)")
    for (gv, c), m in zip(varied, M):
        cur.execute("INSERT INTO games VALUES (?,?,?)", (m["id"], m["n_amendments"], m["n_editions"]))
        for lbl, cnt in m["amend_count"].items():
            cur.execute("INSERT INTO clauses VALUES (?,?,?)", (m["id"], lbl, cnt))
        cur.execute("INSERT INTO live2015 VALUES (?,?)", (m["id"], articles_in_force(gv, c, 2015)))
    con.commit()
    q = lambda sql: cur.execute(sql).fetchone()[0]
    return {
        "most_amendments": q("SELECT id FROM games ORDER BY n_amendments DESC LIMIT 1"),
        "most_editions": q("SELECT id FROM games ORDER BY n_editions DESC LIMIT 1"),
        "most_amended_rule_game": q("SELECT game FROM clauses ORDER BY n_amends DESC LIMIT 1"),
        "most_rules_2015": q("SELECT game FROM live2015 ORDER BY n DESC LIMIT 1"),
        "total_amendments": q("SELECT SUM(n_amendments) FROM games"),
        "max_amend_count": q("SELECT MAX(n_amends) FROM clauses"),
    }


def run(with_lc: bool):
    varied = build_varied()
    gold, M, rules_2015 = compute_gold(varied)
    sql_ans = sql_answers(varied, M)
    print(f"Built {len(varied)} structurally-varied games. Aggregate gold:")
    for k, v in gold.items():
        print(f"  {k:<24} = {v}")

    # ── retrieval baseline: dense-locate the single best clause across ALL games
    #    for the analytic query, and 'answer' with the game it came from. The fact
    #    is in no clause, so this is categorically wrong (control).
    from games_bench.evaluate import make_encoder
    enc, (qp, pp) = make_encoder("te3-large")
    corpus_units, unit_game = [], []
    for gv, c in varied:
        s = c.at(c.max_v)
        for uid, n in s.nodes.items():
            if n["kind"] == "article":
                corpus_units.append(f"[{gv['id']} §{n['label']}] {s.render(uid)}")
                unit_game.append(gv["id"])
    U = enc(corpus_units, qp=pp)
    QV = enc([q["query"] for q in ANALYTIC], qp=qp)

    lc_answers = {}
    if with_lc:
        lc_answers = long_context_answers(varied)

    print("\n" + "=" * 100)
    print("ANALYTIC / AGGREGATE category — exact-match accuracy")
    print("=" * 100)
    print(f"{'question':<26}{'gold':>13}{'graph(OURS)':>13}{'SQL/meta':>10}{'retrieval':>11}" + ("{:>11}".format('long-ctx') if with_lc else ""))
    acc = {"ours": 0, "sql": 0, "retr": 0, "lc": 0}
    rows = []
    for qi, q in enumerate(ANALYTIC):
        g = gold[q["id"]]
        o = ours_answer(q["id"], varied, M)
        sq = sql_ans[q["id"]]
        sims = U @ QV[qi]; r = unit_game[int(np.argmax(sims))]
        o_ok = (str(o) == str(g)); sq_ok = (str(sq) == str(g)); r_ok = (str(r) == str(g))
        acc["ours"] += int(o_ok); acc["sql"] += int(sq_ok); acc["retr"] += int(r_ok)
        line = (f"{q['id']:<26}{str(g):>13}{('Y' if o_ok else 'n'):>13}{('Y' if sq_ok else 'n'):>10}"
                f"{('Y' if r_ok else 'n('+str(r)[:5]+')'):>11}")
        if with_lc:
            lc = lc_answers.get(q["id"], "?"); lc_ok = (str(lc) == str(g)); acc["lc"] += int(lc_ok)
            line += f"{('Y' if lc_ok else 'n('+str(lc)[:5]+')'):>11}"
            rows.append({**q, "gold": str(g), "ours": str(o), "sql": str(sq), "retrieval": r, "long_context": str(lc)})
        else:
            rows.append({**q, "gold": str(g), "ours": str(o), "sql": str(sq), "retrieval": r})
        print(line)
    n = len(ANALYTIC)
    print("-" * 100)
    o_s = f"{acc['ours']}/{n}"; sq_s = f"{acc['sql']}/{n}"; r_s = f"{acc['retr']}/{n}"; l_s = f"{acc['lc']}/{n}"
    tail = f"{l_s:>11}" if with_lc else ""
    print(f"{'TOTAL':<26}{'':>13}{o_s:>13}{sq_s:>10}{r_s:>11}{tail}")
    print("\nHONEST READ: the answer is an emergent corpus property, present in NO clause. STRUCTURED stores "
          "(graph OR a SQL/metadata index) compute it EXACTLY and TIE — so the requirement is STRUCTURED "
          "COMPUTATION, not a graph specifically. Pure RETRIEVAL is categorically unable (it retrieves "
          "documents); a long-context LLM approximates but is non-exact and degrades with scale. This category "
          "separates structured from unstructured approaches — a benchmark property, not a method claim.")
    out = {"gold": {k: str(v) for k, v in gold.items()}, "acc": acc, "n": n, "rows": rows,
           "metrics": {m["id"]: {"n_amendments": m["n_amendments"], "n_editions": m["n_editions"],
                                 "n_articles_now": m["n_articles_now"],
                                 "most_amended_count": m["most_amended_count"]} for m in M}}
    (DATA / "v4_analytic_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {DATA / 'v4_analytic_eval.json'}")
    return 0


def long_context_answers(varied):
    """Long-context baseline: hand the LLM the RAW per-game structural listing
    (edition years + amendment headers + the rules' §-labels — all present in the
    corpus files) and ask it to do the aggregation by reading. Honest competitor;
    degrades as the corpus grows."""
    from src.llm_client import call_llm
    blocks = []
    for gv, c in varied:
        am = "; ".join(f"Amendment No. {a['number']} of {a['year']} (changes "
                       f"{', '.join(ch[1] if ch[0]!='INSERT' else ch[1][0] for ch in a['changes'])})"
                       for a in gv["amendments"])
        s = c.at(c.max_v)
        arts = sorted(n["label"] for _u, n in s.nodes.items() if n["kind"] == "article")
        blocks.append(f"GAME {gv['id']}: editions {gv['years']}; amendments: {am}; "
                      f"current rules ({len(arts)}): {', '.join(arts)}")
    corpus_text = "\n".join(blocks)
    out = {}
    for q in ANALYTIC:
        prompt = (corpus_text + "\n\nQuestion: " + q["query"] +
                  "\nAnswer with ONLY the game id (one word) or the number, nothing else.")
        try:
            a = (call_llm(prompt, max_tokens=20, temperature=0.0, enable_thinking=False,
                          model_key="qwen_8b") or "").strip().split()[0].strip(".,").lower()
        except Exception as e:
            a = f"(err)"
        out[q["id"]] = a
    return out


if __name__ == "__main__":
    raise SystemExit(run("--with-LC" in sys.argv))
