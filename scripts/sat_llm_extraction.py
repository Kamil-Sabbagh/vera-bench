#!/usr/bin/env python3
"""The make-or-break test: can a FRONTIER LLM extract the cross-reference structure from prose,
where the heuristic cue-linker scores 0/43 on held-out phrasings?

If yes  -> implicit-edge extraction is essentially solved by LLMs; the benchmark's last open
           problem evaporates and there is no durable method/extraction contribution.
If no   -> implicit cross-reference resolution from prose is a genuine open problem -> the
           defensible headline for a Datasets&Benchmarks paper.

Task (deterministic scoring, no LLM judge -> no model-division conflict): give the LLM every
section's label+text of one rulebook; for a source section that refers to another provision,
ask which section it refers to. Score the parsed label against the gold edge (game['refs']).

Three reference regimes (classified by the SOURCE clause text):
  explicit            : src text contains 'section X.Y.Z'                 (regex-trivial control)
  implicit (in-dist)  : concept reference, phrasing the cue-linker saw    (OFFENSE_IMPL_T)
  implicit (HELD-OUT) : concept reference, phrasing authored AFTER the    (OFFENSE_IMPL_HELDOUT)
                        cue lexicon was frozen -> the 0/43 case

Baseline: the cue-linker (game_view induced_refs), same edges.
Run: python scripts/sat_llm_extraction.py [--model gpt-4o] [--limit 24]
Writes games_bench/data/sat_llm_extraction.json
"""
from __future__ import annotations
import sys, re, json, argparse, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from games_bench.v4h_gen import build_games, _corpus
from games_bench.v4h_eval import game_view
from games_bench.v4h_probes import ask, is_error
from games_bench.evaluate import make_encoder

REPO = Path(__file__).resolve().parent.parent
def _out(model):
    return REPO / "games_bench" / "data" / f"sat_llm_extraction_{model.replace('/', '_')}.json"
_LBL = re.compile(r"\b(\d+\.\d+\.\d+)\b")
SYS = ("You analyze a versioned rulebook. Each section has a label (e.g. 2.1.2) and text. "
       "Some sections rely on a rule defined in ANOTHER section, sometimes by concept without "
       "naming its number. Resolve such references to the section that DEFINES the referenced rule.")


def latest_clauses(game, corpus):
    s = corpus.at(corpus.max_v); out = {}
    for (lbl, k, *_r) in game["tree"]:
        if k == "article":
            uid = f"{game['id']}-{lbl}"
            if uid in s.nodes:
                out[lbl] = s.render(uid)
    return out


def regime(src_text):
    return "explicit" if re.search(r"section\s+\d", src_text or "", re.I) else "implicit"


def run(model="gpt-4o", limit=24, n=40):
    enc, (qp, pp) = make_encoder("all-MiniLM-L6-v2")
    # held-out implicit phrasings is the decisive set; in-dist for contrast. n large enough to
    # accumulate ~30+ implicit edges (implicit rate ~0.4) to match the 0/43 held-out scale.
    sets = {"held-out": build_games(family="a", n=n, heldout_implicit=True) + build_games(family="b", n=n, heldout_implicit=True),
            "in-dist":  build_games(family="a", n=n, heldout_implicit=False) + build_games(family="b", n=n, heldout_implicit=False)}
    res = {"model": model, "rows": []}
    # accumulators: (set, regime, system) -> [n, correct]
    acc = collections.defaultdict(lambda: [0, 0])
    for setname, games in sets.items():
        for game in games[:limit]:
            corpus = _corpus(game)
            clauses = latest_clauses(game, corpus)
            view = game_view(game, corpus, enc, pp)
            induced = view["induced_refs"]                       # cue-linker baseline
            listing = "\n".join(f"§{l}: {t}" for l, t in clauses.items())
            # group gold edges by source clause
            by_src = collections.defaultdict(list)
            for (s, d, _ph) in game.get("refs", []):
                if s in clauses and d in clauses:
                    by_src[s].append(d)
            for src, golds in by_src.items():
                reg = regime(clauses[src])
                # test ALL implicit srcs (decisive); cap the trivial explicit control
                if reg == "explicit" and acc[(setname, "explicit", "llm")][0] >= 24:
                    continue
                # --- LLM extraction ---
                prompt = (f"{listing}\n\nSection §{src} refers to one or more OTHER sections of this "
                          f"rulebook (possibly by concept, without giving the number). List the label(s) "
                          f"of the section(s) it refers to, comma-separated (e.g. 2.1.2). If none, say none.")
                ans = ask(model, SYS, prompt, max_tokens=40)
                if is_error(ans):
                    continue
                got = set(_LBL.findall(ans))
                ind = set(induced.get(src, []))
                for d in golds:
                    acc[(setname, reg, "llm")][0] += 1
                    acc[(setname, reg, "llm")][1] += int(d in got)
                    acc[(setname, reg, "cue-linker")][0] += 1
                    acc[(setname, reg, "cue-linker")][1] += int(d in ind)
                    res["rows"].append({"set": setname, "regime": reg, "game": game["id"],
                                        "src": src, "gold": d, "llm_got": sorted(got),
                                        "llm_hit": int(d in got), "cue_hit": int(d in ind)})
    # report
    P = lambda x: f"{100*x[1]//x[0]}% ({x[1]}/{x[0]})" if x[0] else "—"
    print(f"LLM cross-reference EXTRACTION from prose — model={model}\n")
    print(f"{'set / regime':<26}{'LLM ('+model+')':>22}{'cue-linker':>18}")
    print("-" * 66)
    for setname in ("held-out", "in-dist"):
        for reg in ("explicit", "implicit"):
            l = acc[(setname, reg, "llm")]; c = acc[(setname, reg, "cue-linker")]
            if l[0]:
                print(f"{setname+' / '+reg:<26}{P(l):>22}{P(c):>18}")
    print("\nDecisive read: the HELD-OUT / implicit row is the 0/43 case. If the LLM scores high there,")
    print("implicit-edge extraction is solved by LLMs (no durable open problem). If it scores low, it is")
    print("a genuine open problem and the defensible benchmark headline.")
    res["summary"] = {f"{s}|{r}|{sy}": acc[(s, r, sy)] for (s, r, sy) in acc}
    out = _out(model)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out.relative_to(REPO)}  ({len(res['rows'])} edges tested)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--limit", type=int, default=999)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    run(args.model, args.limit, args.n)
