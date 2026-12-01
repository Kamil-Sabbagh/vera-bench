#!/usr/bin/env python3
"""REAL-statute external-validity anchor — Computer Misuse Act 1990.

The benchmark core is synthetic (invented games). Reviewers of a *legal* benchmark
expect a small slice of REAL amended law with human-verifiable gold. This module builds
exactly that, from official point-in-time legislation (legislation.gov.uk, Open
Government Licence):

  * fetch the as-held text of ss. 1, 2, 3, 3ZA of the Computer Misuse Act 1990 at every
    point-in-time version (1991 → 2007 → 2015 → 2023), via the data API;
  * extract the operative prose and build an event-sourced op-log (INSERT + REPLACE_TEXT)
    through the SAME core engine the synthetic games use;
  * CROSS-CHECK that the deterministic engine reproduces the official as-held text — at
    every version boundary AND at intermediate query dates the log was not built from.
    This shows the same methodology applies to real statutes;
  * emit point-in-time / change / cross-reference questions whose gold is the OFFICIAL
    text (authoritative), plus a light human-verification sheet (confirm well-posed +
    text matches source). Gold is real; a human only verifies, not authors.

Networked at build time; fetches are cached to data/anchor_cache/ for reproducibility.
Run: python -m games_bench.v4_anchor            (add --no-net to use only the cache)
"""
from __future__ import annotations
import sys, re, json, time, hashlib, urllib.request
from pathlib import Path

from games_bench.core import Corpus, Op, INSERT, REPLACE_TEXT

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"
CACHE = DATA / "anchor_cache"
BASE = "https://www.legislation.gov.uk"
ACT_PATH = "ukpga/1990/18"
ACT_TITLE = "Computer Misuse Act 1990"
GAME = "cma1990"
SECTIONS = ["1", "2", "3", "3ZA"]
# intermediate query dates (NOT version boundaries) for the strong point-in-time cross-check
PROBE_DATES = ["2000-01-01", "2010-06-15", "2018-03-01", "2024-06-01"]
CANARY = "SAT-GRAPH-RAG TEMPORAL-LEGAL QA v4 CANARY a1f4c2e9-7b30-4d6e-9c2a-benchmark-do-not-train"
UA = {"User-Agent": "sat-graph-rag-benchmark/1.0 (research; contact via repo)"}


def _fetch(url: str, no_net: bool) -> str | None:
    CACHE.mkdir(exist_ok=True)
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".xml")
    if key.exists():
        return key.read_text()
    if no_net:
        return None
    try:
        req = urllib.request.Request(url, headers=UA)
        data = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")
        key.write_text(data)
        time.sleep(0.5)
        return data
    except Exception as e:
        print(f"  fetch failed {url}: {e}", flush=True)
        return None


def _plain(xml: str) -> str:
    """Operative prose of the section: concatenate <Text> nodes, strip inner tags and
    footnote-ref markers, normalise whitespace."""
    m = re.search(r"<Section\b.*?</Section>", xml, re.S) or re.search(r"<P1group\b.*?</P1group>", xml, re.S)
    body = m.group(0) if m else xml
    out = []
    for t in re.findall(r"<Text>(.*?)</Text>", body, re.S):
        t = re.sub(r"<CommentaryRef[^>]*/>", "", t)
        t = re.sub(r"<[^>]+>", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        # de-space the punctuation that tag-stripping leaves (" ," -> ",")
        t = re.sub(r"\s+([,.;:)])", r"\1", t)
        if t:
            out.append(t)
    return " ".join(out)


def _title(xml: str) -> str:
    # the section data.xml carries the group cross-heading then the section heading;
    # the LAST <Title> is the section-level one.
    titles = re.findall(r"<Title>(.*?)</Title>", xml, re.S)
    if not titles:
        return ""
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", titles[-1])).strip()
    return t.rstrip(".")


def _versions(section: str, no_net: bool):
    """List of point-in-time dates available for the section (chronological)."""
    xml = _fetch(f"{BASE}/{ACT_PATH}/section/{section}/data.xml", no_net)
    if not xml:
        return []
    ds = re.findall(r'rel="http://purl.org/dc/terms/hasVersion" href="[^"]*/(\d{4}-\d{2}-\d{2})"', xml)
    return sorted(set(ds))


def _section_timeline(section: str, no_net: bool):
    """Distinct textual versions: [(start_date, text)], deduping consecutive equal text."""
    title = ""
    out = []
    for d in _versions(section, no_net):
        xml = _fetch(f"{BASE}/{ACT_PATH}/section/{section}/{d}/data.xml", no_net)
        if not xml:
            continue
        title = title or _title(xml)
        txt = _plain(xml)
        if not txt:
            continue
        if out and out[-1][1] == txt:           # unchanged at this boundary (e.g. commencement)
            continue
        out.append((d, txt))
    return title, out


def build(no_net: bool):
    timelines = {}
    for sec in SECTIONS:
        title, tl = _section_timeline(sec, no_net)
        if tl:
            timelines[sec] = {"title": title, "versions": tl}
            print(f"  s.{sec:<4} {len(tl)} distinct version(s): {[d for d, _ in tl]}  — {title}", flush=True)
    if not timelines:
        print("No data (cache empty and --no-net?). Run once with network.", flush=True)
        return None

    # merged edition timeline: all distinct version-start dates across sections
    all_dates = sorted({d for s in timelines.values() for d, _ in s["versions"]})
    date_to_v = {d: i for i, d in enumerate(all_dates)}

    # op-log through the SAME core engine
    log = []
    for sec, s in timelines.items():
        for j, (d, txt) in enumerate(s["versions"]):
            v = date_to_v[d]
            uid = f"{GAME}-{sec}"
            if j == 0:
                log.append(Op(v, INSERT, GAME, uid=uid, parent=None, kind="section",
                              label=sec, tmpl=txt, topic=s["title"]))
            else:
                log.append(Op(v, REPLACE_TEXT, GAME, uid=uid, tmpl=txt))
    corpus = Corpus(log)

    def norm(s):
        return re.sub(r"\s+", " ", (s or "")).strip()

    def edition_in_force(date_str):
        es = [v for d, v in date_to_v.items() if d <= date_str]
        return max(es) if es else None

    # ── CROSS-CHECK 1: engine reproduces official text at every version boundary ──
    cc1 = {"pass": 0, "total": 0, "fail": []}
    for sec, s in timelines.items():
        for d, txt in s["versions"]:
            v = date_to_v[d]
            rendered = corpus.at(v).render(f"{GAME}-{sec}") if f"{GAME}-{sec}" in corpus.at(v).nodes else None
            cc1["total"] += 1
            if rendered is not None and norm(rendered) == norm(txt):
                cc1["pass"] += 1
            else:
                cc1["fail"].append((sec, d))

    # ── CROSS-CHECK 2 (strong): engine's point-in-time text == official as-held text
    #     at INTERMEDIATE dates the log was NOT built from ──
    cc2 = {"pass": 0, "total": 0, "fail": []}
    for sec in timelines:
        for pd in PROBE_DATES:
            v = edition_in_force(pd)
            if v is None:
                continue
            uid = f"{GAME}-{sec}"
            if uid not in corpus.at(v).nodes:
                continue
            engine_txt = corpus.at(v).render(uid)
            xml = _fetch(f"{BASE}/{ACT_PATH}/section/{sec}/{pd}/data.xml", no_net)
            if not xml:
                continue
            official = _plain(xml)
            if not official:
                continue
            cc2["total"] += 1
            if norm(engine_txt) == norm(official):
                cc2["pass"] += 1
            else:
                cc2["fail"].append((sec, pd))

    # ── questions: point_in_time / change / cross_ref ; gold = OFFICIAL text ──
    rows = []

    def add(cat, sec, date, gold, query, src):
        qid = f"{GAME}-{cat}-{sec}-{date}"
        rows.append({"id": qid, "canary": CANARY, "source": "Computer Misuse Act 1990 (legislation.gov.uk, OGL)",
                     "category": cat, "section": sec, "as_of_date": date, "query": query,
                     "gold_text": gold, "source_url": src, "deterministically_scorable": True,
                     "needs_human_verification": True})

    for sec, s in timelines.items():
        vers = s["versions"]
        for j, (d, txt) in enumerate(vers):
            src = f"{BASE}/{ACT_PATH}/section/{sec}/{d}"
            add("point_in_time", sec, d, txt,
                f"Under the {ACT_TITLE}, what did section {sec} provide as in force on {d}?", src)
            if j > 0:
                add("change", sec, d, txt,
                    f"With effect from {d}, the {ACT_TITLE} amended section {sec}. "
                    f"What did section {sec} provide as a result?", src)
    # cross-reference: s.2 builds on the s.1 offence; ask for s.1 as in force at s.2's latest date
    if "1" in timelines and "2" in timelines:
        d1, t1 = timelines["1"]["versions"][-1]
        add("cross_ref", "1", d1, t1,
            f"Section 2 of the {ACT_TITLE} concerns committing or facilitating a further offence by means "
            f"of the offence in section 1. What does that section 1 offence provide, as in force on {d1}?",
            f"{BASE}/{ACT_PATH}/section/1/{d1}")

    # ── write artifacts ──
    corpus_out = {"act": ACT_TITLE, "act_url": f"{BASE}/{ACT_PATH}", "license": "Open Government Licence v3.0",
                  "game_id": GAME, "editions": all_dates,
                  "sections": {sec: {"title": s["title"],
                                     "versions": [{"start_date": d, "text": t} for d, t in s["versions"]]}
                               for sec, s in timelines.items()},
                  "cross_check_boundary": cc1, "cross_check_intermediate": cc2}
    (DATA / "anchor_cma1990.json").write_text(json.dumps(corpus_out, indent=2, ensure_ascii=False))
    (DATA / "anchor_questions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")

    # human-verification sheet
    vsheet = ["# Anchor verification sheet — Computer Misuse Act 1990",
              "", "Gold text is the **official as-held text** from legislation.gov.uk (OGL). For each row, a "
              "human confirms: (a) the question is well-posed, (b) the gold text matches the cited source URL "
              "at the stated date, (c) the date→version mapping is right. Tick or note.", "",
              "| id | category | §/date | question | gold (first 90 chars) | source | well-posed? | gold matches source? |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        vsheet.append(f"| {r['id']} | {r['category']} | s.{r['section']} {r['as_of_date']} | "
                      f"{r['query'][:70]}… | {r['gold_text'][:90]}… | [link]({r['source_url']}) |  |  |")
    (DATA / "anchor_verification.md").write_text("\n".join(vsheet) + "\n")

    # ── report ──
    print("\n" + "=" * 84)
    print(f"REAL-STATUTE ANCHOR — {ACT_TITLE} (legislation.gov.uk, Open Government Licence)")
    print("=" * 84)
    print(f"sections: {list(timelines)}  ·  editions (dates): {all_dates}")
    print(f"questions generated: {len(rows)} "
          f"({sum(r['category']=='point_in_time' for r in rows)} point_in_time, "
          f"{sum(r['category']=='change' for r in rows)} change, "
          f"{sum(r['category']=='cross_ref' for r in rows)} cross_ref)")
    print(f"\nCROSS-CHECK 1 (engine == official text at version boundaries): "
          f"{cc1['pass']}/{cc1['total']}" + (f"  FAIL {cc1['fail']}" if cc1['fail'] else "  ✓ all match"))
    print(f"CROSS-CHECK 2 (engine point-in-time == official as-held at INTERMEDIATE dates): "
          f"{cc2['pass']}/{cc2['total']}" + (f"  FAIL {cc2['fail']}" if cc2['fail'] else "  ✓ all match"))
    print("\nGold = official as-held text (authoritative). Human verification sheet: "
          "data/anchor_verification.md (confirm well-posed + text matches source).")
    print(f"wrote data/anchor_cma1990.json · data/anchor_questions.jsonl · data/anchor_verification.md")
    return corpus_out


if __name__ == "__main__":
    raise SystemExit(0 if build("--no-net" in sys.argv) is not None else 1)
