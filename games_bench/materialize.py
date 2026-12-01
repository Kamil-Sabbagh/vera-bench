#!/usr/bin/env python3
"""Materialize the corpus as REAL-WORLD-shaped files (so ingestion is robust to real data):

  corpus_files/<game>/v0.md, v1.md, ...        ← one full rulebook SNAPSHOT per version (like editions)
  corpus_files/<game>/amendments_v1.md, ...    ← explicit AMENDMENT/changelog per version (like СП "Изм №k")
  corpus_files/<game>/base.md  (= v0)          ← the base document

Real versioned corpora ship as separate per-version editions and/or a base doc + amendment files; a robust
version-aware RAG must ingest THOSE, not a clean internal structure. The amendment files also make the
change-extraction task realistic (a VersionRAG-style system reads them) and make amendments visible.
All content is derived deterministically from the log via core.Corpus (no LLM).
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from games_bench.core import load_corpus, INSERT, REPLACE_TEXT, REPEAL, RENUMBER, SPLIT, MERGE

REPO = Path(__file__).resolve().parent.parent


def gname(corpus, game):
    for o in corpus.log:
        if o.game == game and o.op == INSERT and o.kind == "chapter":
            m = re.search(r" in ([^.]+)\.", o.tmpl)
            if m: return m.group(1)
    return game


def render_snapshot(corpus, game, v, name):
    snap = corpus.at(v)
    lines = [f"# {name} — Official Rules (Version {v})\n"]
    chs = sorted([u for u, n in snap.nodes.items() if n["game"] == game and n["kind"] == "chapter"],
                 key=lambda u: [int(x) for x in snap.nodes[u]["label"].split(".")])
    for ch in chs:
        lines.append(f"\n## Chapter {snap.nodes[ch]['label']} — {snap.nodes[ch]['topic'].title()}")
        arts = sorted([u for u, n in snap.nodes.items() if n["game"] == game and n["parent"] == ch],
                      key=lambda u: [int(x) for x in snap.nodes[u]["label"].split(".")])
        for a in arts:
            lines.append(f"\n### §{snap.nodes[a]['label']}\n{snap.render(a)}")
    return "\n".join(lines) + "\n"


# ── reissue-chapter detection (label prefix 500 — where generate.plant_reissue_categories lives) ───────
# These helpers read ONLY the ingested log (INSERT records carry parent + topic), so every continuity
# statement we emit below is derivable by an ingester from the SAME documents the FAIR tier-2 baseline
# parses. We do NOT consult corpus.lineage/xrefs/intervals here.
REISSUE_PREFIX = "500"


def _chapter_label_of(corpus, uid):
    """The §-label of an article's parent chapter, from the INSERT record (ingested structure)."""
    parent = None
    for o in corpus.log:
        if o.op == INSERT and o.uid == uid:
            parent = o.parent; break
        if o.op == MERGE and o.result.get("uid") == uid and o.sources:
            # a MERGE result inherits its first source's parent (same convention as core.at)
            return _chapter_label_of(corpus, o.sources[0])
    if parent is None:
        return None
    for o in corpus.log:
        if o.op == INSERT and o.uid == parent and o.kind == "chapter":
            return o.label
    return None


def _role(corpus, uid):
    """The role suffix '(…)' baked into an article's topic by the generator (ingested-derivable)."""
    import re as _re
    t = corpus.uid_topic.get(uid) or ""
    m = _re.search(r"\(([^)]*)\)\s*$", t)
    return m.group(1) if m else ""


def render_amendments(corpus, game, v, name):
    """Explicit changelog of the amendments applied AT version v (like a real amendment document).

    Ops in the dedicated REISSUE chapter (label prefix 500) are rendered as REALISTIC LEGAL STATEMENTS the
    way actual amendments/reissues read — "Article <old> is repealed and re-enacted as Article <new>",
    "This edition supersedes the prior edition; Article <old> becomes Article <new>", "Article <x> is
    superseded by Article <y>" — so the FAIR tier-2 baseline can parse the old→new continuity from the
    ingested amendment file and resolve queries with parity of information to OURS. All other (main-loop)
    ops keep their existing changelog phrasing."""
    prev, cur = corpus.at(v - 1), corpus.at(v)
    def lbl(snap, uid): return snap.nodes[uid]["label"] if uid in snap.nodes else "?"
    in_reissue = []   # ops at version v that touch the 500-chapter (rendered as legal statements)
    other = []        # all remaining ops at version v (existing changelog phrasing)
    for o in corpus.amend_index.get(v, []):
        if o.game != game:
            continue
        touched = o.uid or (o.result.get("uid") if o.op == MERGE else None)
        is_reissue = touched is not None and _chapter_label_of(corpus, touched) == REISSUE_PREFIX
        (in_reissue if is_reissue else other).append(o)

    entries = []
    # ── reissue-chapter: realistic legal continuity statements ──
    # C3 — repeal→re-enact: a REPEAL(T) paired with a MERGE([T], result=T') at this version.
    repealed_uids = {o.uid for o in in_reissue if o.op == REPEAL}
    merges = [o for o in in_reissue if o.op == MERGE]
    handled = set()       # uids whose statement is already emitted (so we don't double-report)
    for mo in merges:
        new_uid = mo.result["uid"]; src = mo.sources[0] if mo.sources else None
        if _role(corpus, new_uid) == "re-enacted":
            # C3: "Article <old §> is repealed and re-enacted as Article <new §>." (identity continuity)
            entries.append(
                f"- **Article §{lbl(prev, src)} is repealed and re-enacted as Article §{lbl(cur, new_uid)}.** "
                f"The re-enacted provision reads: \"{cur.render(new_uid)}\" Any cross-reference to the former "
                f"Article §{lbl(prev, src)} is to be read as a reference to Article §{lbl(cur, new_uid)}.")
            handled.add(src); handled.add(new_uid)
        elif _role(corpus, new_uid) == "reissued":
            # C9: complete reissue — "This edition supersedes the prior edition; Article <old> becomes
            # Article <new>." (heavy renumber under identity continuity)
            entries.append(
                f"- **This edition supersedes the prior edition. Former Article §{lbl(prev, src)} becomes "
                f"Article §{lbl(cur, new_uid)} in the reissued edition** (text consolidated). Consolidated "
                f"text: \"{cur.render(new_uid)}\" References to former Article §{lbl(prev, src)} are to be "
                f"read as references to Article §{lbl(cur, new_uid)}.")
            handled.add(src); handled.add(new_uid)
        else:
            srcs = ", ".join(f"§{lbl(prev, s)}" for s in mo.sources)
            entries.append(f"- **{srcs} merged into §{lbl(cur, new_uid)}.**"); handled.add(new_uid)
    # C11 — supersession: a new "governing" provision L INSERTed while the earlier E is REPEALED.
    governing = [o for o in in_reissue if o.op == INSERT and _role(corpus, o.uid) == "governing"]
    for go in governing:
        # find the earlier provision on the same topic that was repealed at this version (by bare phrase)
        import re as _re
        bare = _re.sub(r"\s*\([^)]*\)\s*$", "", corpus.uid_topic.get(go.uid) or "").strip()
        earlier = next((u for u in repealed_uids
                        if _re.sub(r"\s*\([^)]*\)\s*$", "", corpus.uid_topic.get(u) or "").strip() == bare
                        and _role(corpus, u) == "earlier"), None)
        if earlier is not None:
            entries.append(
                f"- **Article §{lbl(prev, earlier)} is superseded by Article §{lbl(cur, go.uid)}.** The "
                f"governing provision now reads: \"{cur.render(go.uid)}\" Article §{lbl(prev, earlier)} "
                f"ceases to have effect.")
            handled.add(go.uid); handled.add(earlier)
    # any remaining reissue-chapter ops not folded into a statement above (e.g. the dropped/new provisions,
    # or a bare REPEAL with no paired re-enactment) — emit a plain repeal/insert line so the file is complete.
    for o in in_reissue:
        tgt = o.uid or (o.result.get("uid") if o.op == MERGE else None)
        if tgt in handled:
            continue
        if o.op == REPEAL:
            entries.append(f"- **Article §{lbl(prev, o.uid)} is repealed and removed** in this edition.")
        elif o.op == INSERT and v > 0:
            entries.append(f"- **Article §{lbl(cur, o.uid)} is added (new) by this edition.** "
                           f"Text: \"{cur.render(o.uid)}\"")
        elif o.op == REPLACE_TEXT:
            entries.append(f"- **§{lbl(cur, o.uid)} amended.** Previous text: \"{prev.render(o.uid)}\" "
                           f"New text: \"{cur.render(o.uid)}\"")

    # ── all other (main-loop) ops: existing changelog phrasing ──
    for o in other:
        if o.op == REPLACE_TEXT:
            entries.append(f"- **§{lbl(cur, o.uid)} amended.** Previous text: \"{prev.render(o.uid)}\" "
                           f"New text: \"{cur.render(o.uid)}\"")
        elif o.op == INSERT and v > 0:
            entries.append(f"- **§{lbl(cur, o.uid)} added (new).** Text: \"{cur.render(o.uid)}\"")
        elif o.op == REPEAL:
            entries.append(f"- **§{lbl(prev, o.uid)} repealed** and removed.")
        elif o.op == RENUMBER:
            entries.append(f"- **§{lbl(prev, o.uid)} renumbered to §{lbl(cur, o.uid)}** (text unchanged).")
        elif o.op == SPLIT:
            kids = ", ".join(f"§{c['label']}" for c in o.into)
            entries.append(f"- **§{lbl(prev, o.uid)} split into {kids}.**")
        elif o.op == MERGE:
            srcs = ", ".join(f"§{lbl(prev, s)}" for s in o.sources)
            entries.append(f"- **{srcs} merged into §{lbl(cur, o.result['uid'])}.**")
    body = "\n".join(entries) if entries else "- (No substantive amendments in this version.)"
    return f"# {name} — Amendment №{v} (changes effective in Version {v})\n\n{body}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--out", default="games_bench/data/corpus_files")
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    out = REPO / args.out
    n_snap = n_amend = 0
    for game in corpus.games:
        name = gname(corpus, game)
        gdir = out / game; gdir.mkdir(parents=True, exist_ok=True)
        for v in range(corpus.max_v + 1):
            (gdir / f"v{v}.md").write_text(render_snapshot(corpus, game, v, name)); n_snap += 1
            if v == 0:
                (gdir / "base.md").write_text(render_snapshot(corpus, game, 0, name))
            else:
                (gdir / f"amendments_v{v}.md").write_text(render_amendments(corpus, game, v, name)); n_amend += 1
    print(f"materialized {n_snap} per-version snapshot files + {n_amend} amendment documents "
          f"across {len(corpus.games)} games → {out}/")
    # show one example tree
    eg = corpus.games[0]
    import os
    print(f"\nexample layout for '{eg}':")
    for f in sorted(os.listdir(out / eg)):
        print(f"   {eg}/{f}")


if __name__ == "__main__":
    raise SystemExit(main())
