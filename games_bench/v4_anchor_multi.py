#!/usr/bin/env python3
"""REAL-statute external-validity anchor — MULTIPLE UK statutes (generalises v4_anchor.py).

Same methodology as the single-statute CMA-1990 anchor, applied across several amended UK Acts
from legislation.gov.uk (Open Government Licence). For each statute we: fetch point-in-time section
text, build an event-sourced op-log through the SAME core engine the synthetic games use,
CROSS-CHECK that the engine reproduces the official as-held text (at version boundaries AND at
intermediate probe dates the log was not built from), and emit point_in_time / change / cross_ref
questions whose gold is the OFFICIAL text. Expands the real anchor well beyond one statute.

Run: python -m games_bench.v4_anchor_multi            (add --no-net to use only the cache)
"""
from __future__ import annotations
import sys, re, json, time, hashlib, urllib.request
from pathlib import Path
from games_bench.core import Corpus, Op, INSERT, REPLACE_TEXT

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
CACHE = DATA / "anchor_cache"
BASE = "https://www.legislation.gov.uk"
CANARY = "SAT-GRAPH-RAG TEMPORAL-LEGAL QA v4 CANARY a1f4c2e9-7b30-4d6e-9c2a-benchmark-do-not-train"
UA = {"User-Agent": "vera-bench-benchmark/1.0 (research; contact via repo)"}
PROBE_DATES = ["2005-01-01", "2012-06-15", "2018-03-01", "2022-09-01", "2024-06-01"]

# (act_path, title, game_id, candidate sections). Candidates are well-known, often-amended
# sections; sections with no point-in-time data are silently skipped.
STATUTES = [
    ("ukpga/1990/18", "Computer Misuse Act 1990", "cma1990", ["1", "2", "3", "3ZA"]),
    ("ukpga/1971/38", "Misuse of Drugs Act 1971", "mda1971", ["4", "5", "23", "28", "37"]),
    ("ukpga/1968/60", "Theft Act 1968", "theft1968", ["1", "9", "12", "21", "22", "25"]),
    ("ukpga/1988/52", "Road Traffic Act 1988", "rta1988", ["1", "2", "3", "4", "5", "7"]),
    ("ukpga/2002/29", "Proceeds of Crime Act 2002", "poca2002", ["327", "328", "329", "330"]),
]


def _fetch(url, no_net):
    CACHE.mkdir(exist_ok=True)
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".xml")
    if key.exists():
        return key.read_text()
    if no_net:
        return None
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25).read().decode("utf-8", "ignore")
        key.write_text(data); time.sleep(0.4); return data
    except Exception as e:
        print(f"  fetch failed {url}: {e}", flush=True); return None


def _plain(xml):
    m = re.search(r"<Section\b.*?</Section>", xml, re.S) or re.search(r"<P1group\b.*?</P1group>", xml, re.S)
    body = m.group(0) if m else xml
    out = []
    for t in re.findall(r"<Text>(.*?)</Text>", body, re.S):
        t = re.sub(r"<CommentaryRef[^>]*/>", "", t)
        t = re.sub(r"<[^>]+>", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        t = re.sub(r"\s+([,.;:)])", r"\1", t)
        if t:
            out.append(t)
    return " ".join(out)


def _title(xml):
    titles = re.findall(r"<Title>(.*?)</Title>", xml, re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", titles[-1])).strip().rstrip(".") if titles else ""


def _timeline(act_path, section, no_net):
    xml = _fetch(f"{BASE}/{act_path}/section/{section}/data.xml", no_net)
    if not xml:
        return "", []
    dates = sorted(set(re.findall(r'rel="http://purl.org/dc/terms/hasVersion" href="[^"]*/(\d{4}-\d{2}-\d{2})"', xml)))
    title, out = "", []
    for d in dates:
        x = _fetch(f"{BASE}/{act_path}/section/{section}/{d}/data.xml", no_net)
        if not x:
            continue
        title = title or _title(x)
        txt = _plain(x)
        if txt and not (out and out[-1][1] == txt):
            out.append((d, txt))
    return title, out


def build_statute(act_path, title, game, sections, no_net):
    timelines = {}
    for sec in sections:
        t, tl = _timeline(act_path, sec, no_net)
        if tl:
            timelines[sec] = {"title": t, "versions": tl}
    if not timelines:
        return None
    all_dates = sorted({d for s in timelines.values() for d, _ in s["versions"]})
    date_to_v = {d: i for i, d in enumerate(all_dates)}
    log = []
    for sec, s in timelines.items():
        for j, (d, txt) in enumerate(s["versions"]):
            v = date_to_v[d]; uid = f"{game}-{sec}"
            log.append(Op(v, INSERT, game, uid=uid, parent=None, kind="section", label=sec, tmpl=txt, topic=s["title"])
                       if j == 0 else Op(v, REPLACE_TEXT, game, uid=uid, tmpl=txt))
    corpus = Corpus(log)
    norm = lambda s: re.sub(r"\s+", " ", (s or "")).strip()
    in_force = lambda ds: max([v for d, v in date_to_v.items() if d <= ds], default=None)

    cc1 = [0, 0]
    for sec, s in timelines.items():
        for d, txt in s["versions"]:
            v = date_to_v[d]; uid = f"{game}-{sec}"; cc1[1] += 1
            r = corpus.at(v).render(uid) if uid in corpus.at(v).nodes else None
            cc1[0] += int(r is not None and norm(r) == norm(txt))
    cc2 = [0, 0]
    for sec in timelines:
        for pd in PROBE_DATES:
            v = in_force(pd); uid = f"{game}-{sec}"
            if v is None or uid not in corpus.at(v).nodes:
                continue
            x = _fetch(f"{BASE}/{act_path}/section/{sec}/{pd}/data.xml", no_net)
            off = _plain(x) if x else None
            if not off:
                continue
            cc2[1] += 1; cc2[0] += int(norm(corpus.at(v).render(uid)) == norm(off))

    rows = []
    src_act = f"{title} (legislation.gov.uk, OGL)"
    for sec, s in timelines.items():
        for j, (d, txt) in enumerate(s["versions"]):
            url = f"{BASE}/{act_path}/section/{sec}/{d}"
            rows.append({"id": f"{game}-point_in_time-{sec}-{d}", "canary": CANARY, "source": src_act,
                         "act": title, "category": "point_in_time", "section": sec, "as_of_date": d,
                         "query": f"Under the {title}, what did section {sec} provide as in force on {d}?",
                         "gold_text": txt, "source_url": url, "deterministically_scorable": True,
                         "needs_human_verification": True})
            if j > 0:
                rows.append({"id": f"{game}-change-{sec}-{d}", "canary": CANARY, "source": src_act,
                             "act": title, "category": "change", "section": sec, "as_of_date": d,
                             "query": f"With effect from {d}, the {title} amended section {sec}. What did "
                                      f"section {sec} provide as a result?", "gold_text": txt,
                             "source_url": url, "deterministically_scorable": True, "needs_human_verification": True})
    return {"act": title, "act_url": f"{BASE}/{act_path}", "game": game, "license": "Open Government Licence v3.0",
            "editions": all_dates, "sections": list(timelines), "cc_boundary": cc1, "cc_intermediate": cc2,
            "rows": rows}


def build(no_net=False):
    all_rows, summary = [], []
    for act_path, title, game, sections in STATUTES:
        r = build_statute(act_path, title, game, sections, no_net)
        if not r:
            print(f"  {title}: no data", flush=True); continue
        all_rows.extend(r["rows"]); summary.append(r)
        print(f"  {title:<32} sections={r['sections']}  versions={len(r['editions'])}  "
              f"Q={len(r['rows'])}  cc-boundary={r['cc_boundary'][0]}/{r['cc_boundary'][1]}  "
              f"cc-intermediate={r['cc_intermediate'][0]}/{r['cc_intermediate'][1]}", flush=True)
    if not all_rows:
        print("No data (run once with network)."); return None
    DATA.joinpath("anchor_multi_questions.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n")
    DATA.joinpath("anchor_multi.json").write_text(json.dumps(
        {"statutes": [{k: s[k] for k in ("act", "act_url", "game", "editions", "sections",
                                         "cc_boundary", "cc_intermediate")} for s in summary],
         "n_questions": len(all_rows)}, indent=2, ensure_ascii=False))
    import collections
    cats = collections.Counter(r["category"] for r in all_rows)
    ccb = [sum(s["cc_boundary"][0] for s in summary), sum(s["cc_boundary"][1] for s in summary)]
    cci = [sum(s["cc_intermediate"][0] for s in summary), sum(s["cc_intermediate"][1] for s in summary)]
    print("\n" + "=" * 80)
    print(f"REAL-STATUTE ANCHOR (MULTI) — {len(summary)} statutes, {len(all_rows)} questions  "
          f"({dict(cats)})")
    print(f"engine==official text:  boundaries {ccb[0]}/{ccb[1]}   intermediate dates {cci[0]}/{cci[1]}")
    print(f"statutes: {[s['act'] for s in summary]}")
    print("wrote data/anchor_multi_questions.jsonl · data/anchor_multi.json")
    return summary


if __name__ == "__main__":
    raise SystemExit(0 if build("--no-net" in sys.argv) is not None else 1)
