#!/usr/bin/env python3
"""Test the architecture levers where a full-context LLM might genuinely fall short:

  B  COMPLETENESS  — "list EVERY game amended >= K times" : does the LLM enumerate the full set,
                     or miss items? (recall/precision/exact-set vs the deterministic set)
  C1 VERIFIABILITY — require a CITATION (value + which amendment set it + year). Score the answer
                     and the citation separately: the gap = right answer, wrong/again-unverifiable citation.
  C2 CONSISTENCY   — ask the SAME as-of question in several phrasings : are the answers identical?
  D1 COUNTERFACTUAL— "if Amendment N had never been enacted, what would §X say as of Y?" : replay
                     the log minus one event (trivial for structure; the LLM must simulate it).

Structure is exact/consistent by construction; we measure the LLM. Gold is deterministic.
"""
import sys, re, time, collections, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_probes import ask, ANSWER_SYS, is_error
from games_bench.v4_score2 import NUM_WORDS
from scripts.wedge_probe import build_corpus, ledger, _name

WORD = {v: k for k, v in NUM_WORDS.items()}
NUMWORD_RE = re.compile(r"\b(" + "|".join(sorted(NUM_WORDS, key=len, reverse=True)) + r")\b", re.I)


def _val_word(text):
    m = NUMWORD_RE.search(text or "")
    return m.group(1).lower() if m else None


def _ask(prompt, mt=900):
    a = ask("gpt-4o", ANSWER_SYS, prompt, max_tokens=mt)
    time.sleep(3)
    return a


def test_B_completeness(built):
    print("\n#### B · COMPLETENESS — 'list EVERY game amended >= K times' ####")
    led = ledger(built)
    counts = {_name(g): s["n_amend"] for g, _c, s in built}
    K = sorted(counts.values())[len(counts) // 3]               # ~2/3 of games qualify
    gold = {n for n, c in counts.items() if c >= K}
    q = (f"List the NAME of EVERY game in the ledger that has been amended AT LEAST {K} times. "
         f"List all of them, comma-separated, on the ANSWER line.")
    a = _ask(f"{led}\n\nQuestion: {q}\nEnd with 'ANSWER: <comma-separated names>'.")
    if is_error(a):
        print("  [rate-limit]"); return
    fin = re.search(r"ANSWER:\s*(.+)", a, re.I)
    found = {n for n in counts if n.lower() in (fin.group(1) if fin else a).lower()}
    rec = len(found & gold) / max(len(gold), 1)
    prec = len(found & gold) / max(len(found), 1)
    print(f"  gold set: {len(gold)} games (>= {K} amendments)")
    print(f"  LLM found: {len(found)}  |  recall {rec:.2f}  precision {prec:.2f}  exact-set: {found == gold}")
    print(f"  missed: {sorted(gold - found)}   spurious: {sorted(found - gold)}")
    print(f"  structure: recall 1.00 precision 1.00 exact-set True (by construction)")


def _target(g, s):
    """The most-amended (value) rule + its amendment numbers/years, in order."""
    apr = s["apr"]
    if not apr:
        return None
    tgt = apr.most_common(1)[0][0]
    ev = [(am["number"], am["year"], am["v"]) for am in g["amendments"]
          if any((ch[1] if ch[0] != "INSERT" else ch[1][0]) == tgt and ch[0] == "REPLACE_TEXT"
                 for ch in am["changes"])]
    return tgt, sorted(ev, key=lambda x: x[2])


def test_C1_verifiability(built, corpus_map):
    print("\n#### C1 · VERIFIABILITY — require value + which amendment set it ####")
    ans_ok = cite_ok = n = 0
    for g, c, s in built[:6]:
        t = _target(g, s)
        if not t or len(t[1]) < 2:
            continue
        tgt, ev = t
        years = g["years"]; last_no, last_yr, last_v = ev[-1]
        asof = years[-1]
        gold_val = _val_word(c.at(c.max_v).render(f"{g['id']}-{tgt}") if f"{g['id']}-{tgt}" in c.at(c.max_v).nodes else "")
        q = (f"In {_name(g)}, as the rules stand now, how many points does rule §{tgt} specify? Also "
             f"state which amendment NUMBER most recently set that value, and in which YEAR.")
        a = _ask(f"In {_name(g)}:\n{_dump(g,c)}\n\nQuestion: {q}\nEnd with 'ANSWER: <value> points; "
                 f"Amendment <no> of <year>'.")
        if is_error(a):
            print(f"  {_name(g):<12} [rate-limit]"); continue
        fin = (re.search(r"ANSWER:\s*(.+)", a, re.I) or [None, a])[1]
        n += 1
        a_ok = bool(gold_val) and (gold_val in fin.lower() or str(NUM_WORDS.get(gold_val, -9)) in fin)
        nums = re.findall(r"amendment\s+(?:no\.?\s*)?(\d+)", fin, re.I)
        c_ok = a_ok and bool(nums) and int(nums[0]) == last_no and str(last_yr) in fin
        ans_ok += int(a_ok); cite_ok += int(c_ok)
        print(f"  {_name(g):<12} answer_ok={a_ok!s:<5} citation_ok={c_ok!s:<5} "
              f"(gold: {gold_val} pts, Amend {last_no} of {last_yr})  llm: {fin[:46]!r}")
    print(f"  -> LLM: answer {ans_ok}/{n}, full citation {cite_ok}/{n}  |  structure: {n}/{n} both (verifiable)")


def test_C2_consistency(built):
    print("\n#### C2 · CONSISTENCY — same as-of question, 4 phrasings ####")
    g, c, s = next((x for x in built if _target(x[0], x[2]) and len(_target(x[0], x[2])[1]) >= 2), built[0])
    tgt, ev = _target(g, s)
    years = g["years"]; mid = years[len(years) // 2]
    inforce_v = max(v for v, y in enumerate(years) if y <= mid)
    gold = _val_word(c.at(inforce_v).render(f"{g['id']}-{tgt}"))
    phr = [f"In {_name(g)}, under the rules in force in {mid}, how many points does §{tgt} give?",
           f"For {_name(g)}, what value did rule §{tgt} carry as of {mid}?",
           f"As {_name(g)} stood in {mid}, state the points specified by §{tgt}.",
           f"In the {mid} edition of {_name(g)}, how many points does rule §{tgt} assign?"]
    outs = []
    for p in phr:
        a = _ask(f"In {_name(g)}:\n{_dump(g,c)}\n\nQuestion: {p}\nEnd with 'ANSWER: <value> points'.", mt=300)
        if is_error(a):
            outs.append("[err]"); continue
        fin = (re.search(r"ANSWER:\s*(.+)", a, re.I) or [None, a])[1]
        outs.append(_val_word(fin) or fin[:12])
    ok = [o == gold for o in outs]
    print(f"  gold={gold} | answers across 4 phrasings: {outs}")
    print(f"  consistent & correct: {sum(ok)}/4   |  structure: identical every phrasing (by construction)")


def test_D1_counterfactual(built):
    print("\n#### D1 · COUNTERFACTUAL — 'if Amendment N never enacted, what would §X say as of Y?' ####")
    ok = n = 0
    for g, c, s in built:
        t = _target(g, s)
        if not t or len(t[1]) < 2:
            continue
        tgt, ev = t
        years = g["years"]; last_no, last_yr, last_v = ev[-1]
        asof = years[-1]
        cf = _val_word(c.at(last_v - 1).render(f"{g['id']}-{tgt}") if f"{g['id']}-{tgt}" in c.at(last_v - 1).nodes else "")
        if not cf:
            continue
        n += 1
        q = (f"In {_name(g)}, if Amendment No. {last_no} had NEVER been enacted, how many points would "
             f"rule §{tgt} specify as the rules stand in {asof}?")
        a = _ask(f"In {_name(g)}:\n{_dump(g,c)}\n\nQuestion: {q}\nEnd with 'ANSWER: <value> points'.", mt=500)
        if is_error(a):
            print(f"  {_name(g):<12} [rate-limit]"); continue
        fin = (re.search(r"ANSWER:\s*(.+)", a, re.I) or [None, a])[1]
        good = (cf in fin.lower()) or (str(NUM_WORDS.get(cf, -9)) in fin)
        ok += int(good)
        print(f"  {_name(g):<12} ok={good!s:<5} (gold counterfactual: {cf} pts)  llm: {fin[:34]!r}")
        if n >= 4:
            break
    print(f"  -> LLM: {ok}/{n}  |  structure: {n}/{n} (replay log minus the event)")


def _dump(g, c):
    from games_bench.v4_leaderboard import _game_corpus_text
    return _game_corpus_text(g, c)


def run(n=24):
    built = build_corpus(n)
    cmap = {g["id"]: c for g, c, _s in built}
    print(f"corpus: {len(built)} games")
    test_B_completeness(built)
    test_C1_verifiability(built, cmap)
    test_C2_consistency(built)
    test_D1_counterfactual(built)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
