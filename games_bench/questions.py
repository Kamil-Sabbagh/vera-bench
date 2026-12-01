#!/usr/bin/env python3
"""Games versioned benchmark — QUESTION generation (Phase 4).

Gold is computed from the corpus (core.Corpus), never by an LLM. Each item carries the
deterministic gold answer AND the gold retrieval unit(s) (uid,version), difficulty tags, and
an anchor flag (implicit=content-targeted [PRIMARY] vs explicit=§-numbered). Anchor-implicit
descriptors are uniqueness-checked: the content phrase must resolve to exactly one live node.
"""
from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from games_bench.core import load_corpus

REPO = Path(__file__).resolve().parent.parent


def proper_name(corpus, game):
    for o in corpus.log:
        if o.game == game and o.op == "INSERT" and o.kind == "chapter":
            m = re.search(r" in ([^.]+)\.", o.tmpl)
            if m: return m.group(1)
    return game.split("_")[0].capitalize()


def topic_phrase(topic):
    return topic  # topics are already natural phrases ("the standard penalty", "capture conditions")


def bare_phrase(topic):
    """Strip a trailing internal role suffix '(… )' from a topic so the DISPLAYED query exposes only the
    bare content phrase (e.g. 'the muster summons (chain source)' -> 'the muster summons').

    R7 (query hygiene): the DISPLAYED query must never carry an internal role/structure tag such as
    '(citing source)', '(chain source)', '(sibling)', '(target)', '(new)', '(part A)'. Those tags are
    bookkeeping for the generator, not content a user would ever type, so leaking them gives the router a
    free signal. Every content-anchored query is now built from `bare_phrase(topic)` and — crucially —
    is only EMITTED when the bare phrase UNIQUELY pins the gold node among the live nodes at that version
    (see `unique_display_uid`). If stripping the tag makes the source ambiguous (e.g. Family-A near-
    duplicate groups where 'the relay protocol (citing source)' / '(target)' / '(sibling)' all bare to
    'the relay protocol'), the question is SKIPPED rather than emitted under-determined. A whole-corpus
    assertion at the end of generation rejects any displayed query still containing a role suffix."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", topic or "").strip()


# Role/structure suffixes that are INTERNAL generator bookkeeping and must NEVER appear in a displayed
# query. The final assertion in gen_questions() scans every emitted query against this pattern.
_ROLE_SUFFIX_RE = re.compile(
    r"\((?:citing source|chain source|chain middle|chain target|target|sibling(?: reuser)?|new|part [AB]"
    r"|re-enacted|carried|reissued|earlier|governing|dropped at reissue|reissue-new)\)")


def gen_questions(corpus, seed=7):
    rng = random.Random(seed)
    items = []
    qid = [0]
    def add(**kw):
        qid[0] += 1; items.append({"qid": f"q{qid[0]:04d}", **kw})

    for game in corpus.games:
        gname = proper_name(corpus, game)
        max_v = corpus.max_v
        # nodes of this game and the versions each is live
        game_uids = [u for u in corpus.uid_game if corpus.uid_game[u] == game]
        live_by_v = {v: corpus.live_at(v, game) for v in range(max_v + 1)}

        def unique_topic_uid(topic, v):
            """anchor-implicit uniqueness: exactly one live node in (game,v) with this FULL topic."""
            cands = [u for u in live_by_v[v] if corpus.uid_topic.get(u) == topic and corpus.uid_topic.get(u)]
            return cands[0] if len(cands) == 1 else None

        def unique_display_uid(topic, v):
            """R7 anchor-implicit uniqueness on the DISPLAYED (bare) phrase: exactly one live node in
            (game,v) whose bare phrase == bare_phrase(topic). Returns that uid or None. This is the
            uniqueness a fair retriever actually faces, since the query only ever shows the bare phrase.
            When the bare phrase collides (Family-A near-duplicate role groups), this returns None and the
            question is skipped — we never emit a query the role tag was secretly disambiguating."""
            want = bare_phrase(topic)
            cands = [u for u in live_by_v[v]
                     if corpus.uid_topic.get(u) and bare_phrase(corpus.uid_topic[u]) == want]
            return cands[0] if len(cands) == 1 else None

        # ---- 1) POINT-IN-TIME (retrieval; anchor-implicit PRIMARY + anchor-explicit) ----
        article_uids = [u for u in game_uids if any(o.op == "INSERT" and o.uid == u and o.kind == "article"
                                                    for o in corpus.log) or corpus.lineage.get(u, {}).get("op") in ("SPLIT", "MERGE")]
        pit_pool = []
        for u in article_uids:
            for v in range(max_v + 1):
                if u in live_by_v[v] and corpus.uid_topic.get(u):
                    pit_pool.append((u, v))
        rng.shuffle(pit_pool)
        n_impl = n_expl = 0
        for (u, v) in pit_pool:
            topic = corpus.uid_topic[u]
            snap = corpus.at(v)
            if n_impl < 6 and unique_display_uid(topic, v) == u:  # implicit (content; R7: bare-unique)
                add(game=game, gtype="point_in_time", anchor="implicit", version=v,
                    query=f"In {gname}, what is the rule on {bare_phrase(topic)}, as of version {v}?",
                    gold_answer=snap.render(u), gold_uids=[u], gold_units=[[u, v]],
                    difficulty={"version_distance": max_v - v})
                n_impl += 1
            elif n_expl < 4:  # explicit (§-label)
                add(game=game, gtype="point_in_time", anchor="explicit", version=v,
                    query=f"In {gname}, what does §{snap.nodes[u]['label']} say at version {v}?",
                    gold_answer=snap.render(u), gold_uids=[u], gold_units=[[u, v]],
                    difficulty={"version_distance": max_v - v})
                n_expl += 1

        # ---- 2) CROSS-REFERENCE-TEMPORAL (retrieval of the referenced rule; novel) ----
        # follow_identity sources only (penalty-style citations whose printed label tracks the target).
        xref_srcs = sorted({o.from_uid for o in corpus.log
                            if o.op == "ADD_XREF" and o.game == game and o.mode != "frozen_label"})
        cnt = 0
        for frm in xref_srcs:
            for v in rng.sample(range(max_v + 1), min(2, max_v + 1)):
                res = corpus.xref_resolve(frm, v)
                src_topic = corpus.uid_topic.get(frm, "a rule")
                # R7: only emit when the BARE phrase uniquely pins the source S among live nodes @v
                # (so the displayed query — which shows only the bare phrase — is not ambiguous).
                if (res["target_uid"] and frm in live_by_v[v] and cnt < 6
                        and unique_display_uid(src_topic, v) == frm):
                    add(game=game, gtype="cross_ref_temporal", anchor="implicit", version=v, subtype="penalty",
                        query=f"In {gname}, the rule on {bare_phrase(src_topic)} references another rule. "
                              f"What does that referenced rule state, as of version {v}?",
                        gold_answer=res["target_text"], gold_uids=[res["target_uid"]],
                        gold_units=[[res["target_uid"], v]],
                        gold_flows_in=res["flows_in"],
                        difficulty={"version_distance": max_v - v, "xref_hops": 1})
                    cnt += 1

        # ---- 2b) LINEAGE-AWARE CROSS-REFERENCE (Family A — frozen_label + renumber + label reuse) ----
        # The citing source S prints a FROZEN §-label. At versions AFTER the renumber+reuse the printed
        # label maps (by the per-version label index) to a DIFFERENT live provision than the true
        # by-identity target — a query-time §-label lookup is then a 'false friend'. Implicit anchor:
        # S is named only by its content topic; the question never leaks T's uid, T's current label, or
        # the frozen label. Gold follows the edge BY IDENTITY (xref_resolve).
        #
        # ADVERSARIAL-SAMPLING FIX (reviewer attack #4): we no longer ask ONLY at the latest post-renumber
        # version (where the query-time baseline is guaranteed to fail). We sample the asked version
        # UNIFORMLY across the citation's whole LIVE interval (every v where S is live and the edge
        # resolves). gold stays = identity target @v. Each item is tagged `frozen_stale` (True iff the
        # printed frozen label resolves by the per-version label index to a DIFFERENT live node than the
        # by-identity target at that v) so the eval can report the query-time baseline's pre- vs
        # post-renumber accuracy honestly. With uniform sampling the FAIR query-time regex baseline is
        # CORRECT pre-renumber and only fails post-renumber (false friend), instead of being 0 by selection.
        #
        # Restrict to Family A's OWN frozen sources (topic '… (citing source)'). Family B's middle
        # provisions Y also carry a frozen_label edge (Y→Z) but are tagged '… (chain middle)'; excluding
        # them keeps Family A single-hop and prevents the multi-hop chain from leaking into this block.
        froz_srcs = sorted({o.from_uid for o in corpus.log
                            if o.op == "ADD_XREF" and o.game == game and o.mode == "frozen_label"
                            and (corpus.uid_topic.get(o.from_uid) or "").endswith("(citing source)")})
        for frm in froz_srcs:
            src_topic = corpus.uid_topic.get(frm, "a rule")
            # whole LIVE interval: every v where S is live AND the by-identity edge resolves AND the
            # implicit content anchor uniquely pins S. (No stale-only filter → uniform over the interval.)
            live_vs = []
            for v in range(max_v + 1):
                if frm not in live_by_v[v]:
                    continue
                res = corpus.xref_resolve(frm, v)
                tgt = res["target_uid"]
                if not tgt:
                    continue
                if unique_display_uid(src_topic, v) != frm:
                    # R7: require the DISPLAYED (bare) phrase to uniquely pin S among live nodes @v.
                    # Family A's whole construction is a near-duplicate role group — 'the relay protocol
                    # (citing source)' / '(target)' / '(sibling)' all bare to 'the relay protocol' and are
                    # co-live — so the bare phrase is NEVER unique here and EVERY Family-A lineage item is
                    # skipped. This is the honest consequence of removing the role-tag leak: the source was
                    # only identifiable BY the leaked tag. (Family A's graph contrast was already retracted
                    # as a TIE vs FAIR-ingest, so dropping it does not touch the surviving
                    # version-awareness claim; we report it truthfully rather than emit ambiguous queries.)
                    continue
                # does the printed frozen label resolve (by the per-version label index) to a DIFFERENT
                # live node than the identity target? -> the query-time §-label lookup is a false friend @v
                snap = corpus.at(v)
                m = re.search(r"§([0-9]+(?:\.[0-9]+)*)", snap.render(frm))
                printed = m.group(1) if m else None
                lab2uid = {n["label"]: u for u, n in snap.nodes.items() if n["game"] == game}
                by_label = lab2uid.get(printed)
                frozen_stale = (by_label is not None and by_label != tgt)
                live_vs.append((v, res, frozen_stale))
            # emit one question at EVERY live version (uniform coverage of the interval; both pre- and
            # post-renumber versions are represented, not just the maximally-drifted one).
            for v, res, frozen_stale in live_vs:
                add(game=game, gtype="cross_ref_temporal", anchor="implicit", version=v, subtype="lineage",
                    frozen_stale=frozen_stale,
                    query=f"In {gname}, as of version {v}, what does the rule cross-referenced from the rule "
                          f"on {bare_phrase(src_topic)} say?",
                    gold_answer=res["target_text"], gold_uids=[res["target_uid"]],
                    gold_units=[[res["target_uid"], v]],
                    gold_flows_in=res["flows_in"],
                    difficulty={"version_distance": max_v - v, "xref_hops": 1, "lineage": True})

        # ---- 2b') MULTI-HOP CROSS-REFERENCE (Family B — chain S → Y → Z resolved as-of v) ----
        # S cites Y (follow_identity, hop 1 honest); Y cites Z via a FROZEN label whose old value is
        # later RENUMBERED away from Z and REUSED by a sibling W. At versions AFTER the renumber+reuse,
        # an iterated text-follow re-parses Y's printed (frozen) §-label for the 2nd hop and lands on W
        # (WRONG); the by-identity chain S→Y→Z (gold) lands on Z. The query exposes ONLY S's content
        # topic — never Y's/Z's uid or label, and never the frozen label. Gold traverses the gold edges
        # by IDENTITY (S→Y→Z) at v; gold_uids[0]=Z so freeze.recompute_gold renders Z@v unchanged.
        chain_srcs = [u for u in game_uids
                      if (corpus.uid_topic.get(u) or "").endswith("(chain source)")]
        for s_uid in chain_srcs:
            src_topic = corpus.uid_topic.get(s_uid, "a rule")
            # ADVERSARIAL-SAMPLING FIX (reviewer attack #4): sample the asked version UNIFORMLY across the
            # chain's whole LIVE interval (every v where S is live AND the full identity chain S→Y→Z
            # resolves AND the S anchor is unique), not only the latest post-renumber version. gold stays
            # = identity Z @v. Tag `frozen_stale` (True iff the 2nd-hop printed frozen label resolves by the
            # per-version label index to a DIFFERENT live node than the by-identity Z at v) so the eval can
            # report the iterated-text-follow baseline pre- vs post-renumber.
            live_vs = []
            for v in range(max_v + 1):
                if s_uid not in live_by_v[v]:
                    continue
                snap = corpus.at(v)
                edge_s = snap.xrefs.get(s_uid)
                y_uid = edge_s["to_uid"] if edge_s else None
                if not y_uid or y_uid not in snap.nodes:
                    continue
                edge_y = snap.xrefs.get(y_uid)
                z_uid = edge_y["to_uid"] if edge_y else None
                if not z_uid or z_uid not in snap.nodes:
                    continue
                if unique_display_uid(src_topic, v) != s_uid:
                    continue   # R7: bare phrase must uniquely pin S @v (chain sources have distinct bare
                               # phrases — 'the convoy dispatch' etc — so Family B survives; skip otherwise)
                # what an iterated text-follow would resolve the 2nd hop to (Y's printed §label @v):
                rendered_y = snap.render(y_uid)
                m = re.search(r"§([0-9]+(?:\.[0-9]+)*)", rendered_y)
                printed = m.group(1) if m else None
                lab2uid = {n["label"]: u for u, n in snap.nodes.items() if n["game"] == game}
                by_label = lab2uid.get(printed)
                frozen_stale = (by_label is not None and by_label != z_uid)
                live_vs.append((v, z_uid, frozen_stale))
            # emit one question at EVERY live version (uniform coverage; pre- and post-renumber both present)
            for v, z_uid, frozen_stale in live_vs:
                snap = corpus.at(v)
                add(game=game, gtype="cross_ref_temporal", anchor="implicit", version=v, subtype="multihop",
                    frozen_stale=frozen_stale,
                    query=f"In {gname}, as of version {v}, what does the rule referenced by the rule "
                          f"cross-referenced from the rule on {bare_phrase(src_topic)} say?",
                    gold_answer=snap.render(z_uid), gold_uids=[z_uid],
                    gold_units=[[z_uid, v]],
                    gold_flows_in=[],
                    difficulty={"version_distance": max_v - v, "xref_hops": 2, "multihop": True})

        # ---- 2c) HIERARCHY-DEPENDENT RETRIEVAL (Family C — near-duplicate cross-chapter siblings) ----
        # Family C plants pairs of NEAR-DUPLICATE articles that share the SAME topic phrase but live
        # under DIFFERENT chapters/sections. The query names the SECTION + topic phrase; the topic alone
        # is AMBIGUOUS (matches both near-duplicates) — only the chapter context disambiguates. Gold is
        # the article under the NAMED chapter (pure function of the log: parent chapter's section). The
        # query NEVER leaks the gold uid or its §-label (only the section name + the bare topic phrase).
        #
        # We reconstruct parent-chapter membership + section names FROM THE INGESTED LOG (INSERT
        # records + the "Chapter N: <Section> in <Game>." heading), identical to what an ingester sees.
        parent_of_uid = {o.uid: o.parent for o in corpus.log
                         if o.op == "INSERT" and o.game == game and o.kind == "article"}
        chapter_section = {}   # chapter_uid -> section display string (parsed from the ingested heading)
        for o in corpus.log:
            if o.op == "INSERT" and o.game == game and o.kind == "chapter":
                mm = re.search(r"Chapter\s+\d+:\s+(.+?)\s+in\s+[^.]+\.", o.tmpl)
                chapter_section[o.uid] = mm.group(1) if mm else (o.topic or o.uid)
        # group near-duplicates by their BARE topic phrase (strip the unique '[<section>]' tag)
        bare_re = re.compile(r"^(.*?)\s*\[(.+)\]\s*$")
        phrase_groups = {}     # bare_phrase -> list of (uid, section_tag)
        for u in game_uids:
            t = corpus.uid_topic.get(u) or ""
            mg = bare_re.match(t)
            if not mg:
                continue
            phrase, sec_tag = mg.group(1).strip(), mg.group(2).strip()
            phrase_groups.setdefault(phrase, []).append((u, sec_tag))
        for phrase, members in phrase_groups.items():
            # a genuine cross-chapter near-duplicate set: the SAME phrase under >=2 distinct chapters
            if len({parent_of_uid.get(u) for (u, _s) in members}) < 2:
                continue
            for (u, sec_tag) in members:
                ch_uid = parent_of_uid.get(u)
                section = chapter_section.get(ch_uid, sec_tag)
                # ask at every version the sibling is live; require the gold to be UNIQUELY determined by
                # the (section NAME, phrase) pair the query actually exposes: exactly one live article whose
                # parent-chapter SECTION NAME == this section AND whose bare topic phrase == this phrase.
                # (Checking by section NAME — not just chapter uid — keeps the question valid even if two
                # chapters ever shared a display name; the query never sees a uid/label.)
                for v in range(max_v + 1):
                    if u not in live_by_v[v]:
                        continue
                    under_named = [
                        uu for (uu, _st) in members
                        if uu in live_by_v[v] and chapter_section.get(parent_of_uid.get(uu)) == section]
                    if len(under_named) != 1 or under_named[0] != u:
                        continue   # gold not uniquely determined by the named section → skip (no leak/ambiguity)
                    snap = corpus.at(v)
                    add(game=game, gtype="point_in_time", anchor="implicit", version=v, subtype="hierarchy",
                        query=f"In the {section} chapter of {gname}, as of version {v}, "
                              f"what is the rule on {bare_phrase(phrase)}?",
                        gold_answer=snap.render(u), gold_uids=[u], gold_units=[[u, v]],
                        difficulty={"version_distance": max_v - v, "hierarchy": True})
                    break   # one question per sibling (at its earliest live version) keeps the set balanced

        # ---- 2d) C3 — CROSS-REF THROUGH REPEAL→RE-ENACTMENT (reissue family) ----
        # A source S cross-references a target T (mode=follow_identity). At vR, T is REPEALED and
        # re-enacted as T' (new uid) via MERGE([T], result=T'); the S→T edge is AMENDed to S→T'. The
        # question anchors S by content only (never leaks T/T' uid, T/T' label, or the §-label). Gold
        # follows the edge BY IDENTITY (xref_resolve) → T @v for v<=vR, T' @v for v>vR (the live lineage
        # successor). gtype="cross_ref_temporal" so freeze.recompute_gold renders gold_uids[0] @v unchanged.
        # We restrict to C3's OWN sources via the '(citing source)' tag whose bare anchor is UNIQUE (Family
        # A's frozen sources bare-collide and are skipped above; C3's source subject — e.g. 'the quarantine
        # notice' — differs from the target subject 'the quarantine order', so it stays uniquely pinnable).
        c3_srcs = sorted({o.from_uid for o in corpus.log
                          if o.op == "ADD_XREF" and o.game == game and o.mode != "frozen_label"
                          and (corpus.uid_topic.get(o.from_uid) or "").endswith("(citing source)")})
        for frm in c3_srcs:
            src_topic = corpus.uid_topic.get(frm, "a rule")
            for v in range(max_v + 1):
                if frm not in live_by_v[v]:
                    continue
                res = corpus.xref_resolve(frm, v)
                tgt = res["target_uid"]
                if not tgt:
                    continue
                if unique_display_uid(src_topic, v) != frm:
                    continue   # R7: bare phrase must uniquely pin S among live nodes @v
                # `reenacted` flag: did the target's identity change vs v0 (i.e. is this a post-re-enact
                # version, where the answer is the lineage SUCCESSOR T')? Pure log signal for honest split.
                tgt0 = corpus.xref_resolve(frm, 0)["target_uid"]
                add(game=game, gtype="cross_ref_temporal", anchor="implicit", version=v, subtype="c3_xref",
                    reenacted=(tgt != tgt0),
                    query=f"In {gname}, as of version {v}, what does the rule cross-referenced from the rule "
                          f"on {bare_phrase(src_topic)} say?",
                    gold_answer=res["target_text"], gold_uids=[tgt], gold_units=[[tgt, v]],
                    gold_flows_in=res["flows_in"],
                    difficulty={"version_distance": max_v - v, "xref_hops": 1, "reissue": "c3"})

        # ---- 2e) C9 — REISSUE BOUNDARY (provision carried across a complete reissue under a new number) ----
        # A provision P is carried across a complete reissue at vRE under a NEW heavy-renumbered label, as
        # successor P2 (MERGE([P], result=P2); the boundary also DROPs a provision and ADDs a new one). The
        # question anchors the provision by CONTENT (its stable subject) — NEVER by number — and asks for it
        # as of a post-reissue version. Gold = the live node with that bare subject @v: P for v<vRE, P2 for
        # v>=vRE (the reissued lineage successor). gtype="point_in_time" so freeze renders gold_uids[0] @v.
        # We detect C9 provisions via the '(carried)'/'(reissued)' role tags planted in the 500-chapter.
        c9_phrases = set()
        for u in game_uids:
            t = corpus.uid_topic.get(u) or ""
            if t.endswith("(carried)") or t.endswith("(reissued)"):
                c9_phrases.add(bare_phrase(t))
        for phrase in sorted(c9_phrases):
            for v in range(max_v + 1):
                # the single live node with this bare subject @v (P pre-reissue, P2 post-reissue)
                cands = [u for u in live_by_v[v]
                         if corpus.uid_topic.get(u) and bare_phrase(corpus.uid_topic[u]) == phrase]
                if len(cands) != 1:
                    continue
                u = cands[0]
                snap = corpus.at(v)
                # reissued flag: is this node the lineage SUCCESSOR (minted by MERGE), i.e. a post-reissue
                # version? Pure log signal so the eval can split pre/post-reissue accuracy honestly.
                reissued = corpus.lineage.get(u, {}).get("op") == "MERGE"
                add(game=game, gtype="point_in_time", anchor="implicit", version=v, subtype="c9_reissue",
                    reissued=reissued,
                    query=f"In {gname}, as of version {v}, what is the rule on {bare_phrase(phrase)}?",
                    gold_answer=snap.render(u), gold_uids=[u], gold_units=[[u, v]],
                    difficulty={"version_distance": max_v - v, "reissue": "c9"})

        # ---- 2f) C11 — SUPERSESSION / CONFLICT (which rule governs a topic as of v) ----
        # Two provisions on the SAME topic: an earlier E and a later L. At vS, L is INSERTed and E is
        # REPEALED (superseded). The question asks which rule GOVERNS the topic as of v. Gold = the in-force
        # node @v: E for v<vS, L for v>=vS. The two never co-exist, so the bare topic phrase uniquely pins
        # the in-force one at every version. The query never leaks a uid/label. gtype="point_in_time".
        c11_phrases = set()
        for u in game_uids:
            t = corpus.uid_topic.get(u) or ""
            if t.endswith("(earlier)") or t.endswith("(governing)"):
                c11_phrases.add(bare_phrase(t))
        for phrase in sorted(c11_phrases):
            for v in range(max_v + 1):
                cands = [u for u in live_by_v[v]
                         if corpus.uid_topic.get(u) and bare_phrase(corpus.uid_topic[u]) == phrase]
                if len(cands) != 1:
                    continue
                u = cands[0]
                snap = corpus.at(v)
                # superseded flag: is the in-force node the later (governing) provision? Pure log signal.
                superseded = (corpus.uid_topic.get(u) or "").endswith("(governing)")
                add(game=game, gtype="point_in_time", anchor="implicit", version=v, subtype="c11_conflict",
                    superseded=superseded,
                    query=f"In {gname}, as of version {v}, what does the governing rule on "
                          f"{bare_phrase(phrase)} say?",
                    gold_answer=snap.render(u), gold_uids=[u], gold_units=[[u, v]],
                    difficulty={"version_distance": max_v - v, "reissue": "c11"})

        # ---- 3) FIRST-APPEARANCE (structured; nodes minted after v0) ----
        # R7: the question is version-agnostic, so the DISPLAYED bare phrase must uniquely identify the
        # asked node across the WHOLE game lifetime (no co-existing near-duplicate sharing the bare phrase),
        # else "in which version did the rule on X first appear" is under-determined. Build a bare-phrase →
        # {uids} map over all game nodes and only ask about phrases that map to exactly one uid.
        bare_to_uids = {}
        for uu in game_uids:
            tt = corpus.uid_topic.get(uu)
            if tt:
                bare_to_uids.setdefault(bare_phrase(tt), set()).add(uu)
        late = [u for u in game_uids
                if corpus.node_first_appearance(u) > 0
                and len(bare_to_uids.get(bare_phrase(corpus.uid_topic.get(u) or ""), ())) == 1]
        for u in rng.sample(late, min(5, len(late))):
            fa = corpus.node_first_appearance(u)
            topic = corpus.uid_topic.get(u) or "a rule"
            add(game=game, gtype="first_appearance", anchor="implicit", version=None,
                query=f"In {gname}, in which version did the rule on {bare_phrase(topic)} first appear?",
                gold_answer=str(fa), gold_version=fa, gold_uids=[u], gold_units=[[u, fa]],
                difficulty={"lineage": corpus.lineage.get(u, {}).get("op", "INSERT")})

        # ---- 4) CHANGE-EXPLICIT (what changed at version V) ----
        # R7: the displayed bare phrase must uniquely pin the changed rule among nodes live at v (and v-1,
        # since the diff spans both), else "what changed about the rule on X at version v" is ambiguous.
        ce = 0
        for v in range(1, max_v + 1):
            for ch in corpus.changes_at(v):
                if ch.get("op") == "REPLACE_TEXT" and corpus.uid_game.get(ch["uid"]) == game and ce < 6:
                    topic = corpus.uid_topic.get(ch["uid"]) or "a rule"
                    if unique_display_uid(topic, v) != ch["uid"] or unique_display_uid(topic, v - 1) != ch["uid"]:
                        continue   # bare phrase not unique at v (or v-1) → skip (no ambiguity/role-tag leak)
                    add(game=game, gtype="change_explicit", anchor="implicit", version=v,
                        query=f"In {gname}, what changed about the rule on {bare_phrase(topic)} at version {v}?",
                        gold_answer={"before": ch["before"], "after": ch["after"]},
                        gold_uids=[ch["uid"]], gold_units=[[ch["uid"], v], [ch["uid"], v - 1]],
                        difficulty={"version_distance": max_v - v})
                    ce += 1

        # ---- 5) CHANGE-IMPLICIT / version-diff (set of changed rules between A and B) ----
        for _ in range(4):
            a = rng.randint(0, max_v - 1); b = rng.randint(a + 1, max_v)
            changed = sorted(u for u in corpus.changed_uids_between(a, b) if corpus.uid_game.get(u) == game)
            if changed:
                add(game=game, gtype="change_implicit", anchor="na", version=b,
                    query=f"In {gname}, which rules changed between version {a} and version {b}?",
                    gold_answer=changed, gold_uids=changed,
                    gold_units=[[u, b] for u in changed if u in live_by_v[b]],
                    difficulty={"version_span": b - a, "n_changed": len(changed)})

        # ---- 6) VERSION-INDEX / listing (structured) ----
        add(game=game, gtype="version_index", anchor="na", version=None,
            query=f"How many versions of {gname} exist, and what are they?",
            gold_answer=corpus.versions_of(game), gold_uids=[], gold_units=[],
            difficulty={})

    # ---- R7 GENERATOR ASSERTION (query hygiene) ----
    # No DISPLAYED query may contain an internal role/structure suffix such as '(citing source)',
    # '(chain source)', '(sibling)', '(target)', '(new)', '(part A)'. These tags are generator
    # bookkeeping; leaking them would hand the router a free, non-content signal. Fail generation loudly
    # rather than silently ship a leaking benchmark.
    leaking = [(it["qid"], it["query"]) for it in items if _ROLE_SUFFIX_RE.search(it["query"])]
    assert not leaking, (
        f"R7 query-hygiene assertion FAILED: {len(leaking)} displayed queries still carry an internal "
        f"role suffix, e.g. {leaking[:3]}")

    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--out", default="games_bench/data/questions.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    items = gen_questions(corpus, args.seed)
    from collections import Counter
    by_type = Counter(i["gtype"] for i in items)
    by_anchor = Counter(i["anchor"] for i in items)
    print(f"generated {len(items)} questions")
    print("  by type:", dict(by_type))
    print("  by anchor:", dict(by_anchor))
    outp = REPO / args.out; outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(items, indent=0))
    print(f"wrote {outp}")


if __name__ == "__main__":
    raise SystemExit(main())
