#!/usr/bin/env python3
"""Build a SECOND versioned-document benchmark from Python stdlib docs (3.8-3.12).

Why: generalize the VersionQA finding (version-aware routing helps point-in-time/version-
specific retrieval) to an independent versioned corpus. Python docs are ideal: the SAME
module across versions is near-identical text (so version-blind retrieval is confused),
and the docs carry explicit 'Changed in version 3.X' / 'New in version 3.X' / 'Deprecated
since version 3.X' annotations → DETERMINISTIC, non-circular version-specific gold (no
LLM-generated questions, no survivorship filter).

Output (to the external drive): corpus (module×version sections) + question set.
  corpus item: {module, version, anchor, text}
  question:    {q, gold, kind, module, version}  where:
     - 'changed'  : "In Python 3.X, what changed about <anchor> in <module>?" gold=changed-note (post-3.X)
     - 'added'    : "In which Python version was <anchor> added to <module>?"  gold="3.X"
     - 'deprecated': "In which Python version was <anchor> deprecated in <module>?" gold="3.X"

Usage: .venv/bin/python3 scripts/pyver_corpus.py --build
"""
from __future__ import annotations
import argparse, json, os, re, time
from pathlib import Path

_EXT_ROOT = Path(os.environ.get("SAT_BENCH_EXT_ROOT", str(Path(__file__).resolve().parent.parent / "external_benchmarks/sat-benchmarks")))
EXT = _EXT_ROOT / "datasets/pyver"
VERSIONS = ["3.8", "3.9", "3.10", "3.11", "3.12"]
MODULES = ["functools", "pathlib", "asyncio-task", "dataclasses", "enum", "statistics", "typing", "contextlib"]
VER_RE = re.compile(r"(New in version|Changed in version|Deprecated since version)\s+(\d+\.\d+)")


def fetch_html(module, version):
    import requests
    url = f"https://docs.python.org/{version}/library/{module}.html"
    r = requests.get(url, timeout=30, headers={"User-Agent": "research-bench/1.0"})
    r.raise_for_status()
    return r.text


def parse_defs(html):
    """Return list of {anchor, text, annotations:[(kind,ver),...]} from <dl> definition blocks."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for dl in soup.find_all("dl"):
        dt = dl.find("dt")
        if not dt:
            continue
        anchor = (dt.get("id") or dt.get_text(" ", strip=True))[:120]
        if not anchor:
            continue
        text = dl.get_text(" ", strip=True)
        anns = [(m.group(1), m.group(2)) for m in VER_RE.finditer(text)]
        out.append({"anchor": anchor, "text": text[:4000], "annotations": anns})
    return out


def build():
    EXT.mkdir(parents=True, exist_ok=True)
    corpus, raw = [], {}
    for mod in MODULES:
        for v in VERSIONS:
            cache = EXT / f"{mod}__{v}.html"
            try:
                html = cache.read_text() if cache.exists() else fetch_html(mod, v)
                if not cache.exists():
                    cache.write_text(html); time.sleep(0.5)
            except Exception as e:
                print(f"  fetch fail {mod} {v}: {e}"); continue
            defs = parse_defs(html)
            raw[(mod, v)] = {d["anchor"]: d for d in defs}
            for d in defs:
                corpus.append({"module": mod, "version": v, "anchor": d["anchor"], "text": d["text"]})
            print(f"  {mod} {v}: {len(defs)} defs", flush=True)

    # Build deterministic version-specific questions from annotations
    qs = []
    for (mod, v), defs in raw.items():
        for anchor, d in defs.items():
            short = anchor.split(".")[-1]
            for kind, annv in d["annotations"]:
                if annv not in VERSIONS:
                    continue
                if kind == "New in version":
                    qs.append({"kind": "added", "module": mod, "version": annv,
                               "q": f"In which Python version was {short} added to the {mod.replace('-task','')} module?",
                               "gold": f"Python {annv}", "anchor": anchor})
                    # version-SELECTION (availability) questions: gold differs by version → routing must scope.
                    # One clean Yes/No pair per feature: at the add-version (Yes) and at 3.8 (No iff added later).
                    av = float(annv.split(".")[1])
                    probe = sorted({VERSIONS[0], annv})
                    for V in probe:
                        present = float(V.split(".")[1]) >= av
                        qs.append({"kind": "available", "module": mod, "version": V,
                                   "q": f"In Python {V}, is {short} available in the {mod.replace('-task','')} module? Answer yes or no.",
                                   "gold": ("Yes" if present else "No") + f" ({short} was added in Python {annv})",
                                   "gold_short": "Yes" if present else "No", "anchor": anchor})
                elif kind == "Deprecated since version":
                    qs.append({"kind": "deprecated", "module": mod, "version": annv,
                               "q": f"In which Python version was {short} in the {mod.replace('-task','')} module deprecated?",
                               "gold": f"Python {annv}", "anchor": anchor})
                elif kind == "Changed in version":
                    # the changed note text follows the annotation
                    m = re.search(rf"Changed in version {re.escape(annv)}\s*:?\s*(.+?)(?:Changed in version|New in version|Deprecated since|$)", d["text"])
                    note = (m.group(1).strip()[:300] if m else "")
                    if len(note) > 25:
                        qs.append({"kind": "changed", "module": mod, "version": annv,
                                   "q": f"In Python {annv}, what changed about {short} in the {mod.replace('-task','')} module?",
                                   "gold": note, "anchor": anchor})
    # dedup questions
    seen, uq = set(), []
    for q in qs:
        k = (q["kind"], q["module"], q["anchor"], q["version"])
        if k in seen: continue
        seen.add(k); uq.append(q)

    (EXT / "corpus.json").write_text(json.dumps(corpus))
    (EXT / "questions.json").write_text(json.dumps(uq, indent=1))
    import collections
    print(f"\ncorpus: {len(corpus)} versioned sections over {len(MODULES)} modules × {len(VERSIONS)} versions")
    print(f"questions: {len(uq)} | by kind: {dict(collections.Counter(q['kind'] for q in uq))}")
    print(f"saved → {EXT}/corpus.json , questions.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.parse_args()
    build()
