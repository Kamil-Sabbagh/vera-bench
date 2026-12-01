#!/usr/bin/env python3
"""Validate that ECT-QA's temporal scope is recoverable from transcript TEXT alone (no metadata).

For every doc in the ECT-QA base corpus, parse (company, year, quarter) from the transcript's own
header text (Motley Fool format) and compare against the file's metadata fields. Writes the audit
artifact games_bench/data/tgrag_header_parse.json cited by the cross-eval docs ("384/384").
"""
from __future__ import annotations
import gzip, json, re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "external_benchmarks" / "Temporal-GraphRAG" / "ect-qa" / "corpus" / "base.jsonl.gz"
OUT = REPO / "games_bench" / "data" / "tgrag_header_parse.json"


def parse_header(raw: str):
    head = (raw or "")[:500]
    m = re.search(r"Q([1-4])\s+(20\d\d)", head)
    year, quarter = (m.group(2), f"q{m.group(1)}") if m else ("", "")
    cm = re.search(r"Motley Fool\.?\s*(.+?)\s*\(\s*[A-Za-z.]{1,6}", head, re.S)
    company = re.sub(r"\s+", " ", cm.group(1)).strip() if cm else ""
    return company, year, quarter


def main():
    n = yq_parsed = comp_parsed = yq_match = 0
    mismatches = []
    for line in gzip.open(CORPUS, "rt"):
        d = json.loads(line); n += 1
        c, y, q = parse_header(d["raw_content"])
        if y and q: yq_parsed += 1
        if c: comp_parsed += 1
        if y == str(d["year"]) and q == str(d["quarter"]).lower():
            yq_match += 1
        else:
            mismatches.append({"meta": [d["company_name"], d["year"], d["quarter"]], "parsed": [c, y, q]})
    res = {"corpus": CORPUS.name, "docs": n,
           "year_quarter_parsed": yq_parsed, "company_parsed": comp_parsed,
           "year_quarter_matches_metadata": yq_match, "mismatches": mismatches}
    OUT.write_text(json.dumps(res, indent=2))
    print(f"docs={n}  (yr,qtr) parsed={yq_parsed}  company parsed={comp_parsed}  "
          f"(yr,qtr)==metadata: {yq_match}/{n}")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
