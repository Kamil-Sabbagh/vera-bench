#!/usr/bin/env python3
"""v3 evaluation — honest, deterministic-gold, DATE-aware (TEXT-match metric).

Clean temporal core (point_in_time as-of-date · change-by-amendment · provenance). Real, fallible router:
parses a YEAR or "Amendment No. k of YEAR" from the query (no gold) → edition.

HONEST METRIC = did the system return the rule TEXT in force at the asked date.
Why text, not exact (uid,version): for an UNAMENDED rule the text is identical in every edition, so returning
any edition is the correct answer and version-awareness is irrelevant — an exact (uid,version) metric would
WRONGLY penalise a date-blind baseline for returning a different edition of an unchanged rule (it shows the same
text). We therefore score by text and report the version-SENSITIVE subset (rules amended across editions)
separately — that is where date-awareness actually matters. Exact-edition (uid,version) is a secondary stat.

Systems: closed-book floor · flat dense (date-blind) · OURS = date-filter (date-AWARE; for the clean core OURS
IS the date-filter — the value measured is date/version-awareness, not structure) · oracle ceiling.
Writes a per-question dump (games_bench/data/qa_dump_v3*.json) for the Streamlit explorer (text-based ✓/✗).
Run: python -m games_bench.evaluate_v3
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
from games_bench.core import load_corpus
from games_bench.evaluate import make_encoder, paired_ci

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/v3_corpus.json")
    ap.add_argument("--questions", default="games_bench/data/v3_questions.json")
    ap.add_argument("--dates", default="games_bench/data/v3_dates.json")
    ap.add_argument("--amendments", default="games_bench/data/v3_amendments.json")
    ap.add_argument("--embedder", default="te3-small")
    ap.add_argument("--dump", default="games_bench/data/qa_dump_v3.json")
    args = ap.parse_args()

    corpus = load_corpus(REPO / args.corpus)
    items = json.loads((REPO / args.questions).read_text())
    dates = json.loads((REPO / args.dates).read_text())
    amends = json.loads((REPO / args.amendments).read_text())
    chash = corpus.content_hash()

    units = []
    for v in range(corpus.max_v + 1):
        s = corpus.at(v)
        for uid, n in s.nodes.items():
            if n["kind"] != "article":
                continue
            units.append(dict(game=n["game"], uid=uid, version=v, label=n["label"],
                              text=f"[§{n['label']}] {s.render(uid)}"))
    by_game = {}
    for i, u in enumerate(units):
        by_game.setdefault(u["game"], []).append(i)
    uidver = {(u["game"], u["uid"], u["version"]): i for i, u in enumerate(units)}

    def amended(uid):
        """Does the rule's TEXT differ across the editions it is live in? (version-sensitive vs not)"""
        return len({corpus.at(v).render(uid) for v in range(corpus.max_v + 1)
                    if uid in corpus.at(v).nodes}) > 1

    def route_version(it):
        q, g = it["query"], it["game"]; ys = dates[g]
        ma = re.search(r"Amendment No\.\s*(\d+)\s+of\s+(\d{4})", q, re.I)
        if ma:
            num = int(ma.group(1))
            for am in amends.get(g, []):
                if am["number"] == num:
                    return am["version"]
        yrs = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", q)]
        if yrs:
            qy = max(yrs); inforce = [i for i, y in enumerate(ys) if int(y) <= qy]
            return inforce[-1] if inforce else 0
        return None

    enc, (qp, pp) = make_encoder(args.embedder)
    ecache = DATA / f"_v3units_{args.embedder}_{chash}.npy"
    U = np.load(ecache) if ecache.exists() else enc([u["text"] for u in units], qp=pp)
    if not ecache.exists():
        np.save(ecache, U)
    Q = enc([it["query"] for it in items], qp=qp)

    def dense_top(qi, cand):
        cand = np.asarray(cand); i = cand[int(np.argmax(U[cand] @ Q[qi]))]
        return (units[i]["uid"], units[i]["version"]), i

    cats = ("point_in_time", "change")
    SYS = ["flat dense (date-blind)", "OURS (date-aware)"]
    txt = {s: {c: [] for c in cats} for s in SYS}     # TEXT-match acc (primary)
    txt_vs = {s: [] for s in SYS}                      # TEXT-match on version-SENSITIVE (amended) subset
    uvm = {s: [] for s in SYS}                          # secondary: exact (uid,version)
    prov_ours = []
    dump = []

    for qi, it in enumerate(items):
        g, gt = it["game"], it["gtype"]
        rv = route_version(it)
        rec = {"idx": qi, "game": g, "gtype": gt, "anchor": it.get("anchor"), "query": it["query"],
               "router_version": rv, "router_year": (dates[g][rv] if rv is not None and rv < len(dates[g]) else None)}

        if gt == "provenance":
            gold_year = it["gold_answer"]; latest = corpus.max_v
            cand = [i for i in by_game[g] if units[i]["version"] == latest]
            (puid, _), _ = dense_top(qi, cand) if cand else ((None, None), None)
            fa = None
            if puid is not None:
                lv = sorted(u["version"] for u in units if u["game"] == g and u["uid"] == puid)
                fa = dates[g][lv[0]] if lv else None
            ok = (fa == gold_year); prov_ours.append(1.0 if ok else 0.0)
            rec.update({"category_kind": "provenance", "version_sensitive": True,
                        "gold_text": f"first introduced in the {gold_year} edition", "gold_year": gold_year,
                        "ours_text": f"predicted first edition: {fa}", "ours_correct": bool(ok),
                        "tier2_text": None, "tier2_correct": None})
            dump.append(rec); continue

        gold = {tuple(x) for x in it["gold_units"]}
        guid, gv = it["gold_units"][0]
        gi = uidver.get((g, guid, gv)); gold_txt = units[gi]["text"] if gi is not None else it["gold_answer"]
        vsens = amended(guid)
        flat_top, flat_i = dense_top(qi, by_game[g])
        if rv is not None:
            cand = [i for i in by_game[g] if units[i]["version"] == rv]
            ours_top, ours_i = dense_top(qi, cand) if cand else (flat_top, flat_i)
        else:
            ours_top, ours_i = flat_top, flat_i
        ours_txt = units[ours_i]["text"] if ours_i is not None else None
        flat_txt = units[flat_i]["text"] if flat_i is not None else None
        o_ok, f_ok = (ours_txt == gold_txt), (flat_txt == gold_txt)   # TEXT-match (honest)
        txt["OURS (date-aware)"][gt].append(1.0 if o_ok else 0.0)
        txt["flat dense (date-blind)"][gt].append(1.0 if f_ok else 0.0)
        uvm["OURS (date-aware)"].append(1.0 if ours_top in gold else 0.0)
        uvm["flat dense (date-blind)"].append(1.0 if flat_top in gold else 0.0)
        if vsens:
            txt_vs["OURS (date-aware)"].append(1.0 if o_ok else 0.0)
            txt_vs["flat dense (date-blind)"].append(1.0 if f_ok else 0.0)
        rec.update({"category_kind": "retrieval", "version_sensitive": bool(vsens),
                    "gold_text": gold_txt, "gold_uid": guid, "gold_version": gv,
                    "ours_text": ours_txt, "ours_correct": bool(o_ok), "ours_pred": list(ours_top),
                    "ours_exact_edition": bool(ours_top in gold),
                    "tier2_text": flat_txt, "tier2_correct": bool(f_ok), "tier2_pred": list(flat_top),
                    "tier2_exact_edition": bool(flat_top in gold)})
        dump.append(rec)

    def mean(xs): return 100 * float(np.mean(xs)) if xs else 0.0
    n_vs = len(txt_vs["OURS (date-aware)"])
    print(f"v3 corpus {chash}: {len(units)} leaf-units, {len(items)} questions, embedder={args.embedder}")
    print("HONEST metric = returned the rule TEXT in force at the asked date (text-match).")
    print("=" * 78)
    print(f"{'system':<26}{'point_in_time':>15}{'change':>10}{'provenance':>13}")
    for s in SYS:
        prov = f"{mean(prov_ours):.1f}" if s == "OURS (date-aware)" else "—"
        print(f"{s:<26}{mean(txt[s]['point_in_time']):>15.1f}{mean(txt[s]['change']):>10.1f}{prov:>13}")
    print("=" * 78)
    print(f"VERSION-SENSITIVE subset (rules amended across editions; n={n_vs}) — where date-awareness matters:")
    print(f"   OURS(date-aware) {mean(txt_vs['OURS (date-aware)']):.1f}   vs   "
          f"flat(date-blind) {mean(txt_vs['flat dense (date-blind)']):.1f}")
    dm, dl, dh = paired_ci(txt_vs["OURS (date-aware)"], txt_vs["flat dense (date-blind)"])
    print(f"   Δ = {dm:+.1f}  95%CI[{dl:.1f},{dh:.1f}]  {'*' if dl>0 else '(n.s.)'}")
    print("(On UNAMENDED rules version-awareness is irrelevant — text identical across editions — so both tie.)")
    print(f"Secondary (exact (uid,version), OVER-penalises date-blind on unchanged rules): "
          f"OURS {mean(uvm['OURS (date-aware)']):.1f} / flat {mean(uvm['flat dense (date-blind)']):.1f}")

    (REPO / args.dump).write_text(json.dumps(
        {"corpus_hash": chash, "embedder": args.embedder, "version": "v3", "metric": "text-match",
         "n": len(dump), "questions": dump}, indent=2))
    print(f"\nwrote per-question dump: {args.dump} ({len(dump)} questions)")


if __name__ == "__main__":
    raise SystemExit(main())
