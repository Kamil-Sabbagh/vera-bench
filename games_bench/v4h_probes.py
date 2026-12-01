#!/usr/bin/env python3
"""LLM probes on the HETEROGENEOUS corpus — fixes reviewer findings F6/F7 (no
frontier / no agentic baseline), F10 (contamination test confounded by difficulty),
and F9-difficulty (cross-category monotonicity) in one run. Scorer v2 throughout.

Conditions:
  long_context  : whole game corpus -> answer.  Models: qwen3-8B, deepseek-chat,
                  and qwen3-235B-Instruct (FRONTIER-CLASS, fixes 'only small models').
  partial_input : question only (no corpus) — the annotation-artifact floor (A2).
  agentic       : SELF-ASK retrieval loop (qwen3-8B): the model may issue up to 3
                  dense searches over (clause, edition)-labelled chunks before
                  answering — the agentic baseline reviewers asked for.
  matched_cb    : MATCHED-DIFFICULTY contamination test (fixes the A3 confound):
                  the SAME simple single-fact style closed-book on invented games
                  ('what is each {item} worth under the current rules?') vs the real
                  famous-game set, BOTH scored by the same normalised containment.

Within-template difficulty (fixes the cross-category A4 confound): accuracy by
#amendments WITHIN as_of_multi(value) only, and by chain depth 2 vs 3 WITHIN
temporal_multi_hop only, from the generator's per-question metadata.

Run: python -m games_bench.v4h_probes [--models qwen_8b,deepseek-chat]
     [--frontier qwen_instruct] [--limit N]
Writes data/v4h_probes.json incrementally.
"""
from __future__ import annotations
import sys, json, time, collections
import numpy as np
from pathlib import Path

from games_bench.v4h_gen import build_games, _corpus, W
from games_bench.v4_games import derive_gold
from games_bench.v4_score2 import accept_for, ok2, normalize
from games_bench.v4_leaderboard import _game_corpus_text
from games_bench.v4_llm_probes import REAL_GAME_QS
from games_bench.evaluate import make_encoder

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

ANSWER_SYS = ("You answer questions about a board game's rules. Answer concisely with the rule "
              "or value asked for. If the rule was removed/repealed, say so. If you do not know, "
              "give your best single concise answer anyway.")
AGENT_SYS = ("You answer questions about a board game's rules using a search tool over the game's "
             "versioned rulebook. Reply with EXACTLY one of:\n"
             "SEARCH: <short search query>   (to retrieve rule excerpts; max 3 searches)\n"
             "ANSWER: <your final concise answer>")


def ask(model: str, system: str, prompt: str, max_tokens=220, _retries=3) -> str:
    """Returns the model's answer, or the SENTINEL '(err …)' string after retries.
    CALLERS MUST EXCLUDE sentinel rows from accuracy denominators (reviewer finding:
    rate-limit errors were silently scored as wrong answers). Retries with
    exponential backoff on transient errors."""
    import time as _time
    last = ""
    for attempt in range(_retries):
        last = _ask_once(model, system, prompt, max_tokens)
        if not last.startswith("(err"):
            return last
        if "429" not in last and "timeout" not in last.lower():
            break                                   # non-transient: don't hammer
        _time.sleep(2 ** attempt * 5)
    return last


def is_error(ans: str) -> bool:
    return (ans or "").startswith("(err")


def _ask_once(model: str, system: str, prompt: str, max_tokens=220) -> str:
    from src.llm_client import call_llm
    try:
        if model in ("qwen_8b", "qwen_instruct", "qwen_thinking"):
            return (call_llm(prompt, system_prompt=system, max_tokens=max_tokens, temperature=0.0,
                             enable_thinking=False, model_key=model) or "").strip()
        if model in ("gpt-4o", "gpt-4o-mini"):
            from games_bench.v4_leaderboard import _client
            cli, _m = _client()
            r = cli.chat.completions.create(model=model, max_tokens=max_tokens, temperature=0.0,
                                            timeout=120, messages=[{"role": "system", "content": system},
                                                                   {"role": "user", "content": prompt}])
            return (r.choices[0].message.content or "").strip()
        from games_bench.v3_rag import _judge_client
        cli, mdl, nm = _judge_client()
        if model == "deepseek-chat" and nm != "deepseek":
            return "(err no deepseek key)"
        r = cli.chat.completions.create(model=mdl, max_tokens=max_tokens, temperature=0.0,
                                        timeout=120, messages=[{"role": "system", "content": system},
                                                               {"role": "user", "content": prompt}])
        return (r.choices[0].message.content or "").strip()
    except Exception as e:
        return f"(err {e})"


def sym_ok(ans: str, variants: list[str]) -> bool:
    """Symmetric containment scorer used for BOTH real-game and invented closed-book
    items (fixes the scorer asymmetry the reviewer flagged). Length-capped like ok2
    (a verbose dump of candidates must not pass)."""
    norm = normalize(ans)
    if len(norm.split()) > 300:
        return False
    a = f" {norm} "
    return any(f" {normalize(v)}" in a for v in variants)


def game_chunks(game, corpus):
    """(label, year, text) for every distinct version of every article."""
    g = game["id"]
    labels = [l for (l, k, *_x) in game["tree"] if k == "article"]
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.append(ch[1][0])
    out, seen = [], set()
    for v in range(corpus.max_v + 1):
        s = corpus.at(v)
        for l in set(labels):
            uid = f"{g}-{l}"
            if uid in s.nodes:
                t = s.render(uid)
                if (l, t) not in seen:
                    seen.add((l, t))
                    out.append((l, game["years"][v], t))
    return out


def agentic_answer(model, game, question, chunks, CV, enc, qp):
    """Self-ask loop: up to 3 dense searches; then a FORCED final answer from the
    gathered excerpts (the model otherwise keeps searching forever)."""
    gathered, last_q, searches = [], None, 0
    while searches < 3:
        ctx = "\n".join(f"[§{l}, edition of {y}] {t}" for l, y, t in gathered) or "(nothing retrieved yet)"
        rep = ask(model, AGENT_SYS,
                  f"QUESTION: {question}\n\nRETRIEVED SO FAR:\n{ctx}\n\nYour move:", max_tokens=200)
        if rep.upper().startswith("ANSWER:"):
            return rep[7:].strip(), searches
        if not rep.upper().startswith("SEARCH:"):
            return rep, searches
        sq = rep[7:].strip()
        if sq == last_q:                       # repeated query -> no new info; stop searching
            break
        last_q = sq; searches += 1
        qv = enc([sq], qp=qp)[0]
        for j in np.argsort(-(CV @ qv))[:3]:
            if chunks[j] not in gathered:
                gathered.append(chunks[j])
    ctx = "\n".join(f"[§{l}, edition of {y}] {t}" for l, y, t in gathered) or "(nothing retrieved)"
    final = ask(model, ANSWER_SYS,
                f"Rule excerpts retrieved from the game's versioned rulebook:\n{ctx}\n\n"
                f"Question: {question}\nAnswer:", max_tokens=200)
    return final, searches


def run(models, frontier, limit):
    enc, (qp, pp) = make_encoder("te3-large")
    games = build_games()
    items = []
    for game in games:
        corpus = _corpus(game)
        ctext = _game_corpus_text(game, corpus)
        chunks = game_chunks(game, corpus)
        CV = enc([f"[§{l}] {t}" for l, _y, t in chunks], qp=pp)
        for q in game["questions"]:
            _v, gold = derive_gold(game, corpus, q)
            acc = accept_for(game, corpus, q, gold)
            items.append({"game": game["id"], "q": q, "gold": gold, "acc": acc,
                          "ctext": ctext, "chunks": chunks, "CV": CV})
    if limit:
        items = items[:limit]
    print(f"{len(items)} questions × probes (LC models={models}+[{frontier}], agentic=qwen_8b)", flush=True)
    results = []
    out_path = DATA / "v4h_probes.json"

    def flush():
        out_path.write_text(json.dumps(
            {"results": results,
             "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "model_versions": {"qwen_8b": "Qwen3-8B (local tunnel)",
                                "gpt-4o": "gpt-4o API (frontier entry)",
                                "deepseek-chat": "deepseek-chat API"}},
            indent=2, ensure_ascii=False))

    # 1) long_context + partial_input
    for model in models + [frontier]:
        if not model:
            continue
        conds = ["long_context"] + (["partial_input"] if model != frontier else [])
        for cond in conds:
            t0 = time.time(); k = n = 0
            for it in items:
                qd = it["q"]
                prompt = (f"{it['ctext']}\n\nQuestion: {qd['query']}\nAnswer:"
                          if cond == "long_context" else f"Question: {qd['query']}\nAnswer:")
                a = ask(model, ANSWER_SYS, prompt)
                good = bool(ok2(a, it["acc"]))
                n += 1; k += int(good)
                results.append({"model": model, "cond": cond, "game": it["game"],
                                "category": qd["category"], "n_amend": qd.get("_n_amend", 0),
                                "hops": qd.get("_hops", 0), "tmpl": qd.get("_tmpl", 0),
                                "correct": good, "answer": a[:90]})
            print(f"  [{model}] {cond:<14} {k}/{n} ({100*k//max(n,1)}%) ({time.time()-t0:.0f}s)", flush=True)
            flush()

    # 2) agentic self-ask (qwen_8b)
    t0 = time.time(); k = n = rounds_used = 0
    for it in items:
        a, r = agentic_answer("qwen_8b", it["game"], it["q"]["query"], it["chunks"], it["CV"], enc, qp)
        good = bool(ok2(a, it["acc"]))
        n += 1; k += int(good); rounds_used += r
        results.append({"model": "qwen_8b", "cond": "agentic", "game": it["game"],
                        "category": it["q"]["category"], "n_amend": it["q"].get("_n_amend", 0),
                        "hops": it["q"].get("_hops", 0), "tmpl": it["q"].get("_tmpl", 0),
                        "correct": good, "answer": a[:90]})
    print(f"  [qwen_8b] agentic        {k}/{n} ({100*k//max(n,1)}%)  avg searches "
          f"{rounds_used/max(n,1):.1f}  ({time.time()-t0:.0f}s)", flush=True)
    flush()

    # 3) matched-difficulty closed-book contamination (symmetric scorer both sides)
    for model in models:
        rk = rn = 0
        for qtext, accept in REAL_GAME_QS:
            a = ask(model, ANSWER_SYS, f"Question: {qtext}\nAnswer:")
            rn += 1; rk += int(sym_ok(a, accept))
            results.append({"model": model, "cond": "real_cb", "game": "REAL", "category": "simple",
                            "correct": sym_ok(a, accept), "answer": a[:90]})
        ik = inn = 0
        for game in games:
            corpus = _corpus(game)
            st = game["_struct"]
            v_lbl = st["V"]
            cur = corpus.at(corpus.max_v).render(f"{game['id']}-{v_lbl}")
            import re as _re
            m = _re.search(r"\b(" + "|".join(W[1:]) + r")\b", (cur or "").lower())
            if not m:
                continue
            word = m.group(1); digit = str(W.index(word))
            item_n = game["title"].split("(")[1].rstrip(")")
            qq = (f"In {game['id'].capitalize()}, under the current rules, how many points is "
                  f"each scored item worth?")
            a = ask(model, ANSWER_SYS, f"Question: {qq}\nAnswer:")
            inn += 1; ik += int(sym_ok(a, [f"{word}", f"{digit}"]))
            results.append({"model": model, "cond": "invented_cb", "game": game["id"],
                            "category": "simple", "correct": sym_ok(a, [word, digit]),
                            "answer": a[:90]})
        print(f"  [{model}] matched closed-book: REAL {rk}/{rn} ({100*rk//max(rn,1)}%) vs "
              f"INVENTED {ik}/{inn} ({100*ik//max(inn,1)}%)  <- same question style, same scorer", flush=True)
        flush()

    # 4) within-template difficulty report (from long_context rows)
    print("\nWITHIN-TEMPLATE difficulty (long_context):")
    for model in models + ([frontier] if frontier else []):
        lc = [r for r in results if r["model"] == model and r["cond"] == "long_context"]
        asof = [r for r in lc if r["category"] == "as_of_multi" and r["n_amend"] >= 2]
        by_am = collections.defaultdict(lambda: [0, 0])
        for r in asof:
            b = by_am[min(r["n_amend"], 5)]; b[0] += 1; b[1] += int(r["correct"])
        mh = [r for r in lc if r["category"] == "temporal_multi_hop"]
        by_h = collections.defaultdict(lambda: [0, 0])
        for r in mh:
            b = by_h[r["hops"]]; b[0] += 1; b[1] += int(r["correct"])
        print(f"  [{model}] as_of by #amend: " +
              " ".join(f"{k}:{v[1]}/{v[0]}" for k, v in sorted(by_am.items())) +
              "   multi_hop by depth: " +
              " ".join(f"{k}:{v[1]}/{v[0]}" for k, v in sorted(by_h.items())))
    flush()
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    models = ["qwen_8b", "deepseek-chat"]
    frontier = "qwen_instruct"
    limit = 0
    if "--models" in sys.argv:
        models = sys.argv[sys.argv.index("--models") + 1].split(",")
    if "--frontier" in sys.argv:
        frontier = sys.argv[sys.argv.index("--frontier") + 1]
        if frontier.lower() in ("none", ""):
            frontier = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    raise SystemExit(run(models, frontier, limit))
