#!/usr/bin/env python3
"""Games versioned benchmark — GENERATOR (Phase 0-2).

Code owns structure/versions/amendments; prose is produced by a pluggable writer (default:
procedural, deterministic, zero-cost & distinctive per node so retrieval is meaningful; LLM
writer is a documented one-flag upgrade). Emits an append-only amendment LOG consumed by core.Corpus.

Determinism: a fixed seed makes the whole corpus reproducible with the procedural writer.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
from games_bench.core import (Op, Corpus, INSERT, REPLACE_TEXT, REPEAL, RENUMBER, SPLIT, MERGE, ADD_XREF, AMEND_XREF)

REPO = Path(__file__).resolve().parent.parent

# ── invented-vocabulary pools (make each game/node lexically distinctive) ──────
GAME_ROOTS = ["Vorthan", "Kessuk", "Mirelda", "Quorrid", "Tavlin", "Brannoch", "Sel276", "Ostregal",
              "Pyrent", "Hcommel", "Drevask", "Yллн", "Cantor", "Welkin", "Zephyrine", "Marl"]
PIECE = ["glider", "sentinel", "warden", "courier", "vane", "spar", "thrall", "beacon", "drake", "lattice"]
ZONE = ["the verge", "the cradle", "the spillway", "the redoubt", "the marches", "the antechamber",
        "the reliquary", "the causeway", "the lode", "the threshold"]
RESOURCE = ["mana-shards", "tide-tokens", "ember-marks", "writ-points", "gleam", "ballast", "favor", "echoes"]
ACTION = ["captures", "anchors", "channels", "displaces", "binds", "kindles", "wards", "relays", "siphons"]

# rule topics → (section title, [article sub-rule keys]); each becomes distinctive prose
TOPICS = [
    ("Setup", ["board layout", "starting pieces", "initial resources"]),
    ("Turn Order", ["sequence of play", "passing", "simultaneous actions"]),
    ("Movement", ["legal moves", "blocked paths", "long moves"]),
    ("Capture", ["capture conditions", "chain captures", "immunity"]),
    ("Scoring", ["points per objective", "bonus scoring", "score caps"]),
    ("Penalties", ["standard penalty", "repeat offences", "warnings"]),
    ("Timing", ["turn clock", "overtime", "delays"]),
    ("Resources", ["earning resources", "spending resources", "resource limits"]),
    ("Equipment", ["the board", "the pieces", "the markers"]),
    ("Substitution", ["substitution windows", "substitution limits"]),
    ("Victory", ["win condition", "sudden death"]),
    ("Tie-Break", ["primary tie-break", "secondary tie-break"]),
    ("Conduct", ["fair play", "appeals"]),
    ("Special Actions", ["the rally action", "the gambit action"]),
]


class ProseWriter:
    """Deterministic, distinctive prose per (game, topic, sub-rule). Returns text possibly with a
    single {{XREF}} slot (the edge supplies the target). Numeric params are tracked so amendments
    can tweak them, giving controlled near-duplicate versions."""
    def __init__(self, rng): self.rng = rng

    def vocab(self, game_terms):
        return game_terms

    def base_text(self, gt, section, subrule, n, with_xref=False):
        piece, zone, res, act = gt["piece"], gt["zone"], gt["res"], gt["act"]
        XR = "{{XREF}}"   # the edge-rendered slot (kept out of f-string brace-doubling)
        xr = f" This is assessed together with the rule in {XR}." if with_xref else ""
        tmpl = {
            "board layout": f"The board for {gt['name']} comprises {n} ranks centred on {zone}.",
            "starting pieces": f"Each side begins with {n} {piece}s positioned along {zone}.",
            "initial resources": f"Each side starts the match holding {n} {res}.",
            "sequence of play": f"On a turn a side performs up to {n} actions, then play passes.",
            "passing": f"A side may pass; after {n} consecutive passes the round ends.",
            "simultaneous actions": f"Where two {piece}s {act} the same square, the side with more {res} resolves first.",
            "legal moves": f"A {piece} may move up to {n} squares toward {zone}.",
            "blocked paths": f"A {piece} may not pass through a square occupied by {n} or more pieces.",
            "long moves": f"Once per turn a {piece} may make a long move of {n} squares.",
            "capture conditions": f"A {piece} {act} an opposing piece when it ends adjacent on {n} sides.",
            "chain captures": f"After a capture a {piece} may {act} again, up to {n} times in a chain.",
            "immunity": f"A {piece} on {zone} is immune to capture for {n} turns.",
            "points per objective": f"A side scores {n} points for each objective it {act} on {zone}.{xr}",
            "bonus scoring": f"Holding {zone} at round end grants a bonus of {n} points.",
            "score caps": f"No side may score more than {n} points in a single round.",
            "standard penalty": f"A foul deducts {n} points from the offending side.",
            "repeat offences": f"A {n}th foul in a match results in removal of a {piece}.",
            "warnings": f"An official issues a warning before deducting points, for the first {n} fouls.",
            "turn clock": f"Each side has {n} seconds per turn under tournament timing.",
            "overtime": f"If scores are level, {n} minutes of overtime are played.",
            "delays": f"A delay beyond {n} seconds incurs the penalty in {XR}." if with_xref else f"A delay beyond {n} seconds is penalised.",
            "earning resources": f"A side earns {n} {res} each time it holds {zone}.",
            "spending resources": f"Activating a {piece} costs {n} {res}.",
            "resource limits": f"A side may hold at most {n} {res} at once.",
            "the board": f"The official board measures {n} units to a side.",
            "the pieces": f"A set contains {n} {piece}s per side.",
            "the markers": f"Score is tracked with {n} markers placed beside {zone}.",
            "substitution windows": f"Substitutions are permitted in {n} windows per match.",
            "substitution limits": f"A side may make at most {n} substitutions per match.",
            "win condition": f"A side wins on reaching {n} points or controlling {zone}.",
            "sudden death": f"In sudden death the first side to {act} {n} objectives wins.",
            "primary tie-break": f"Ties are broken by the side holding {zone} for more turns.",
            "secondary tie-break": f"If still level, the side with more {res} remaining wins.",
            "fair play": f"Deliberate stalling for more than {n} turns is a breach of conduct.",
            "appeals": f"A side may appeal a decision within {n} minutes of the call.",
            "the rally action": f"The rally action lets a {piece} {act} {n} squares at once, subject to {XR}." if with_xref else f"The rally action lets a {piece} {act} {n} squares at once.",
            "the gambit action": f"A gambit sacrifices {n} {res} to {act} an extra piece this turn.",
        }.get(subrule, f"Rule on {subrule}: parameter {n}.")
        return tmpl


def make_game_terms(rng):
    return dict(name=rng.choice(GAME_ROOTS), piece=rng.choice(PIECE), zone=rng.choice(ZONE),
                res=rng.choice(RESOURCE), act=rng.choice(ACTION))


def gen_game(game_id, n_versions, rng):
    """Generate the full op-log for one game across n_versions."""
    writer = ProseWriter(rng)
    gt = make_game_terms(rng); game = f"{gt['name'].lower()}_{game_id}"
    log: list[Op] = []
    uid_ctr = [0]
    def nuid():
        uid_ctr[0] += 1; return f"{game}-u{uid_ctr[0]:03d}"

    # ── Phase 0+1: v0 skeleton + prose ──
    # always include "Penalties" (xref target) and "Scoring" (xref source) so cross-refs resolve
    must = [t for t in TOPICS if t[0] in ("Penalties", "Scoring")]
    rest = [t for t in TOPICS if t[0] not in ("Penalties", "Scoring")]
    rng.shuffle(rest)
    topics = must + rest[:rng.randint(8, 11)]
    rng.shuffle(topics)
    nodes = []  # (uid, section_title, subrule, kind, label)
    xref_plan = []  # (from_uid, to_uid)
    scoring_uid = penalty_uid = None
    for ci, (section, subrules) in enumerate(topics, start=1):
        ch_uid = nuid()
        log.append(Op(0, INSERT, game, uid=ch_uid, parent=None, kind="chapter", label=str(ci),
                      tmpl=f"Chapter {ci}: {section} in {gt['name']}.", topic=section.lower()))
        for ai, sub in enumerate(subrules, start=1):
            a_uid = nuid(); label = f"{ci}.{ai}"
            need_xref = sub in ("points per objective", "delays", "the rally action")
            tmpl = writer.base_text(gt, section, sub, rng.randint(2, 9), with_xref=need_xref)
            log.append(Op(0, INSERT, game, uid=a_uid, parent=ch_uid, kind="article", label=label, tmpl=tmpl, topic=sub))
            nodes.append((a_uid, section, sub, "article", label))
            if sub == "points per objective": scoring_uid = a_uid
            if sub == "standard penalty": penalty_uid = a_uid
            if need_xref: xref_plan.append(a_uid)
    # plant cross-references: each xref-source -> the penalty article (a real semantic dependency)
    xref_targets = set()
    if penalty_uid:
        for frm in xref_plan:
            log.append(Op(0, ADD_XREF, game, from_uid=frm, to_uid=penalty_uid, incorporates=True))
        xref_targets.add(penalty_uid)   # a referenced rule is never removed/split while referenced (keeps xrefs live)

    # ── Phase 2: evolve v1..vN via sampled amendment ops ──
    alive = [n for n in nodes]  # (uid, section, sub, kind, label)
    cur_text = {o.uid: o.tmpl for o in log if o.op == INSERT and o.kind == "article"}
    cur_label = {o.uid: o.label for o in log if o.op == INSERT and o.kind == "article"}
    used_labels = set(cur_label.values())
    for v in range(1, n_versions):
        major = (v % 3 == 0)  # every 3rd version is a "complete update"
        n_ops = rng.randint(5, 9) if major else rng.randint(2, 4)
        targets = rng.sample(alive, min(n_ops, len(alive)))
        for (uid, section, sub, kind, label) in targets:
            roll = rng.random()
            if uid in xref_targets:                              # protect referenced rules → REPLACE_TEXT only
                roll = 0.99
            if major and roll < 0.15 and len(alive) > 8:        # REPEAL
                log.append(Op(v, REPEAL, game, uid=uid)); alive = [a for a in alive if a[0] != uid]
                used_labels.discard(cur_label.get(uid))
            elif major and roll < 0.30:                          # RENUMBER (label change, same uid)
                ci = label.split(".")[0]; new = f"{ci}.{rng.randint(20,49)}"
                if new not in used_labels:
                    log.append(Op(v, RENUMBER, game, uid=uid, label=new)); used_labels.add(new); cur_label[uid] = new
            elif major and roll < 0.42:                          # SPLIT into two articles (lineage)
                c1, c2 = nuid(), nuid(); ci = label.split(".")[0]
                l1, l2 = label, f"{ci}.{rng.randint(50,79)}"
                t1 = writer.base_text(make_game_terms(rng), section, sub, rng.randint(2,9))
                t2 = writer.base_text(make_game_terms(rng), section, sub, rng.randint(2,9))
                log.append(Op(v, SPLIT, game, uid=uid,
                              into=[{"uid":c1,"label":l1,"tmpl":t1,"topic":sub+" (part A)"},
                                    {"uid":c2,"label":l2,"tmpl":t2,"topic":sub+" (part B)"}]))
                alive = [a for a in alive if a[0] != uid] + [(c1,section,sub+" (part A)","article",l1),(c2,section,sub+" (part B)","article",l2)]
                used_labels.add(l2); cur_text[c1]=t1; cur_text[c2]=t2; cur_label[c1]=l1; cur_label[c2]=l2
            else:                                                # REPLACE_TEXT (tweak a parameter → near-duplicate)
                new_t = writer.base_text(make_game_terms(rng) if rng.random()<0.2 else
                                         {"name":section,"piece":"piece","zone":"the field","res":"points","act":"plays"},
                                         section, sub, rng.randint(2, 12),
                                         with_xref=("{{XREF}}" in cur_text.get(uid,"")))
                if new_t != cur_text.get(uid):
                    log.append(Op(v, REPLACE_TEXT, game, uid=uid, tmpl=new_t)); cur_text[uid] = new_t
        # occasional INSERT of a brand-new article in a major version (tests first-appearance)
        if major:
            any_ch = rng.choice([o.uid for o in log if o.op == INSERT and o.kind == "chapter"])
            a_uid = nuid(); ci = next(o.label for o in log if o.op==INSERT and o.uid==any_ch)
            nl = f"{ci}.{rng.randint(80,99)}"
            t = writer.base_text(make_game_terms(rng), "Special Actions", "the gambit action", rng.randint(2,9))
            log.append(Op(v, INSERT, game, uid=a_uid, parent=any_ch, kind="article", label=nl, tmpl=t, topic="the gambit action (new)"))
            alive.append((a_uid,"Special Actions","the gambit action (new)","article",nl)); used_labels.add(nl); cur_text[a_uid]=t; cur_label[a_uid]=nl

    # ── Family A: lineage-aware FROZEN-LABEL cross-references (the decisive mechanism) ──
    # Plant self-contained (S → T) frozen_label citations in a DEDICATED chapter whose label
    # prefix the main loop never produces, so I4 (labels unique per live node per version) holds
    # by construction. After a major version, T is RENUMBERED and T's freed OLD label is REUSED by
    # a sibling W. The §-label printed in S's text is then a *false friend*: a query-time §-label
    # lookup at that version lands on W (WRONG), while the by-identity edge resolves to T (RIGHT).
    plant_lineage_xrefs(game, gt, writer, log, nuid, n_versions, rng)

    # ── Family C: hierarchy-dependent retrieval (near-duplicate cross-chapter siblings) ──
    # Plant NEAR-DUPLICATE provisions in TWO DEDICATED chapters with DISTINCT section names but
    # the SAME sub-rule wording (same topic phrase, differing only in an incidental param). The
    # topic alone is AMBIGUOUS (matches both near-duplicates under flat dense retrieval); only the
    # CHAPTER/SECTION context disambiguates which provision is meant. Dedicated label prefix 300/301
    # (the main loop and Family A's 200/201 never produce it) keeps invariant I4 safe by construction.
    plant_hierarchy_dupes(game, gt, log, nuid, n_versions, rng)

    # ── Family B: MULTI-HOP temporal cross-reference (chain S → Y → Z resolved as-of v) ──
    # Plant a 2-hop chain in a DEDICATED chapter (label prefix 400/401 — never produced by the main
    # loop, Family A's 200/201, or Family C's 300-303 → invariant I4 safe by construction). The FIRST
    # hop S→Y is follow_identity (its printed label tracks Y); the SECOND hop Y→Z is a frozen_label
    # citation. After a major version RENUMBERs Z and REUSES Z's old label on a sibling W, an iterated
    # text-follow re-parses Y's printed (frozen) §label for the 2nd hop and lands on W (WRONG), while the
    # method's stored identity edges S→Y→Z (learned at ingest when each label was current) traverse to Z.
    plant_multihop_xrefs(game, gt, writer, log, nuid, n_versions, rng)

    # ── REISSUE families (C3 / C9 / C11): a complete-reissue boundary + repeal/re-enact + supersession ──
    # All three are modeled with EXISTING ops (no new core op): a REISSUE at version vRE is a BATCH of ops
    # that (i) close prior provisions and (ii) mint a consolidated set with lineage to predecessors —
    # MERGE([old],result={new uid,label,...}) records old→new IDENTITY continuity for a carried-over
    # provision; INSERT mints genuinely new provisions; REPEAL drops superseded ones. Heavy renumbering
    # across the boundary is the point. A DEDICATED label prefix 500-509 (never produced by the main loop,
    # Family A 200/201, Family C 300-303, or Family B 400/401) keeps invariant I4 (labels unique per live
    # node per version) safe by construction. The realistic amendment-file STATEMENTS that record these
    # changes ("Article <old> is repealed and re-enacted as Article <new>", "This edition supersedes the
    # prior edition; Article <old> becomes Article <new>", "Article <x> is superseded by Article <y>") are
    # written by materialize.py from these very ops, so the FAIR tier-2 baseline can parse them at ingest.
    plant_reissue_categories(game, gt, writer, log, nuid, n_versions, rng)
    return game, log


# distinctive lineage topics (kept off TOPICS so the implicit content anchor is unique per game)
LINEAGE_SUBJECTS = [
    ("the relay protocol", "Each relay must be logged on the {res} ledger before the next turn{xr}."),
    ("the beacon handover", "A beacon handover transfers control of {zone} to the receiving side{xr}."),
    ("the courier embargo", "During an embargo a {piece} may not cross {zone}{xr}."),
    ("the warden audit", "A warden audit re-counts every {res} held on {zone}{xr}."),
]


def plant_lineage_xrefs(game, gt, writer, log, nuid, n_versions, rng):
    """Append 1-2 frozen_label cross-references per game with RENUMBER + label-reuse.

    For each case we create three dedicated articles in their own chapter:
      T  — the true cross-reference TARGET (label L0 at v0).
      W  — an unrelated sibling that later REUSES T's freed label.
      S  — the citing SOURCE; its text carries a {{XREF}} slot citing T via mode=frozen_label
           with frozen_label=L0 (the *fixed* string printed forever in S's prose).
    At a major version vR: RENUMBER(T -> L_new) frees L0, then RENUMBER(W -> L0) reuses it.
    Question versions are chosen AFTER vR so the frozen label is stale (points at W by label_idx).
    """
    # major versions available for the renumber+reuse event (need at least one v >= 1 with v%3==0)
    majors = [v for v in range(1, n_versions) if v % 3 == 0]
    if not majors:
        return
    n_cases = 2 if n_versions >= 6 else 1
    # dedicate fresh chapter label prefixes the main loop can never emit
    base_ci = 200
    for k in range(n_cases):
        subject, body_tmpl = LINEAGE_SUBJECTS[(rng.randrange(len(LINEAGE_SUBJECTS)) + k) % len(LINEAGE_SUBJECTS)]
        lc = base_ci + k                       # dedicated chapter index for this case
        vR = majors[min(k, len(majors) - 1)]   # renumber+reuse happens here

        ch_uid = nuid()
        log.append(Op(0, INSERT, game, uid=ch_uid, parent=None, kind="chapter", label=str(lc),
                      tmpl=f"Chapter {lc}: Cross-reference provisions in {gt['name']}.",
                      topic="cross-reference provisions"))

        L0   = f"{lc}.1"     # T's ORIGINAL label (this is the FROZEN string baked into S's text)
        Lw0  = f"{lc}.2"     # W's original label
        Ls   = f"{lc}.3"     # S's label (citing source; never reused/renumbered)
        Lnew = f"{lc}.7"     # T's NEW label after renumber (fresh, unused)

        t_uid, w_uid, s_uid = nuid(), nuid(), nuid()
        # T — the true target (a distinctive, content-anchored provision)
        t_text = body_tmpl.format(res=gt["res"], zone=gt["zone"], piece=gt["piece"], xr="")
        log.append(Op(0, INSERT, game, uid=t_uid, parent=ch_uid, kind="article", label=L0,
                      tmpl=t_text, topic=f"{subject} (target)"))
        # W — the unrelated sibling that will later REUSE T's freed label
        w_text = (f"A {gt['piece']} stationed on {gt['zone']} forfeits {rng.randint(2,6)} "
                  f"{gt['res']} when this provision is invoked.")
        log.append(Op(0, INSERT, game, uid=w_uid, parent=ch_uid, kind="article", label=Lw0,
                      tmpl=w_text, topic=f"{subject} (sibling)"))
        # S — the citing source; {{XREF}} edge renders the FROZEN label string
        s_text = (f"When applying the procedure for {subject}, consult the rule in {{{{XREF}}}} "
                  f"before resolving the action.")
        log.append(Op(0, INSERT, game, uid=s_uid, parent=ch_uid, kind="article", label=Ls,
                      tmpl=s_text, topic=f"{subject} (citing source)"))
        # frozen_label citation: S cites T, printing T's v0 label (L0) verbatim, forever.
        log.append(Op(0, ADD_XREF, game, from_uid=s_uid, to_uid=t_uid,
                      mode="frozen_label", frozen_label=L0, incorporates=False))

        # vR: T moves to a fresh label, freeing L0; then W reuses L0 (label reuse). Order matters:
        # T must vacate L0 BEFORE W claims it (both at vR; at() applies ops in log order). I4 holds.
        log.append(Op(vR, RENUMBER, game, uid=t_uid, label=Lnew))
        log.append(Op(vR, RENUMBER, game, uid=w_uid, label=L0))


# ── Family B: multi-hop chain subjects (kept off TOPICS so each S anchor is unique per game) ──
# Each tuple = (S subject phrase, Y subject phrase, Z subject phrase). The S phrase is the implicit
# content anchor the question exposes; Y and Z are NEVER named in the query (the chain must be
# traversed via edges, not parsed from the query). All three are distinctive vs TOPICS/Family A/C.
MULTIHOP_SUBJECTS = [
    ("the convoy dispatch", "the convoy escort", "the convoy tariff"),
    ("the signal relay order", "the signal handshake", "the signal blackout"),
    ("the vault requisition", "the vault inventory", "the vault levy"),
    ("the muster summons", "the muster roster", "the muster forfeit"),
]


def plant_multihop_xrefs(game, gt, writer, log, nuid, n_versions, rng):
    """Append a 2-hop cross-reference chain S → Y → Z per game (Family B, multi-hop temporal).

    For each case we create FOUR dedicated articles in their own chapter:
      S  — the citing SOURCE (the implicit content anchor the question describes).
      Y  — the MIDDLE provision: S cites Y (follow_identity), and Y itself cites Z.
      Z  — the chain's TRUE final TARGET (the rule the question's answer must render).
      W  — an unrelated sibling that later REUSES Z's freed label (the false friend).

    Edges:
      * S → Y : mode=follow_identity  → S's printed §-label TRACKS Y's current label (hop 1 is honest;
                an iterated text-follow resolves hop 1 correctly).
      * Y → Z : mode=frozen_label, frozen_label=Z's v0 label → Y prints Z's ORIGINAL §-label verbatim
                forever (a fixed string in Y's prose; does NOT track Z's renumber).

    At a major version vR: RENUMBER(Z -> Lz_new) frees Z's old label Lz0, then RENUMBER(W -> Lz0) reuses
    it (label reuse). Order matters — Z must vacate Lz0 BEFORE W claims it (both at vR; at() applies ops
    in log order) so invariant I4 (labels injective per live node per version) holds by construction.

    At a version v >= vR:
      * OURS (graph): identity edges S->Y (label current at v0) and Y->Z (Z's old label current at v0)
        were learned at INGEST; following them twice lands on Z@v (RIGHT).
      * FAIR (iterated text-follow): hop 1 parses S's body §-label -> Y (current label -> RIGHT), then
        hop 2 parses Y's body §-label = Lz0 -> resolves via the CURRENT-version label index -> W (WRONG).
    """
    majors = [v for v in range(1, n_versions) if v % 3 == 0]
    if not majors:
        return
    n_cases = 2 if n_versions >= 6 else 1
    base_ci = 400                              # dedicated prefix; main loop + Family A (200/201) + C (300-303) never emit it
    # pick a distinct subject tuple per case so the two chain sources never share a (bare) content phrase
    # within a game — keeps each S anchor uniquely resolvable (uniqueness check below passes).
    subj_base = rng.randrange(len(MULTIHOP_SUBJECTS))
    for k in range(n_cases):
        s_subj, y_subj, z_subj = MULTIHOP_SUBJECTS[(subj_base + k) % len(MULTIHOP_SUBJECTS)]
        lc = base_ci + k                       # dedicated chapter index for this case
        vR = majors[min(k, len(majors) - 1)]   # renumber+reuse of the 2nd-hop target happens here

        ch_uid = nuid()
        log.append(Op(0, INSERT, game, uid=ch_uid, parent=None, kind="chapter", label=str(lc),
                      tmpl=f"Chapter {lc}: Multi-hop reference provisions in {gt['name']}.",
                      topic="multi-hop reference provisions"))

        Lz0   = f"{lc}.1"     # Z's ORIGINAL label (the FROZEN string baked into Y's text; later reused by W)
        Ly    = f"{lc}.2"     # Y's label (follow_identity target of S; never renumbered → hop 1 stays honest)
        Ls    = f"{lc}.3"     # S's label (citing source; never reused/renumbered)
        Lw0   = f"{lc}.4"     # W's original label
        Lznew = f"{lc}.8"     # Z's NEW label after renumber (fresh, unused)

        z_uid, y_uid, s_uid, w_uid = nuid(), nuid(), nuid(), nuid()
        # Z — the chain's true final target (distinctive, content-anchored; NEVER named in the query)
        z_text = (f"The procedure for {z_subj} sets the levy at {rng.randint(2,8)} "
                  f"{gt['res']} payable on {gt['zone']}.")
        log.append(Op(0, INSERT, game, uid=z_uid, parent=ch_uid, kind="article", label=Lz0,
                      tmpl=z_text, topic=f"{z_subj} (chain target)"))
        # Y — the middle provision; its {{XREF}} edge prints Z's FROZEN v0 label (Lz0) verbatim, forever
        y_text = (f"Under {y_subj}, the responsible {gt['piece']} applies the rule in {{{{XREF}}}} "
                  f"before the action is recorded.")
        log.append(Op(0, INSERT, game, uid=y_uid, parent=ch_uid, kind="article", label=Ly,
                      tmpl=y_text, topic=f"{y_subj} (chain middle)"))
        # S — the citing source (the implicit content anchor); its {{XREF}} edge tracks Y's CURRENT label
        s_text = (f"When carrying out {s_subj}, first consult the rule in {{{{XREF}}}} "
                  f"and follow the reference it provides.")
        log.append(Op(0, INSERT, game, uid=s_uid, parent=ch_uid, kind="article", label=Ls,
                      tmpl=s_text, topic=f"{s_subj} (chain source)"))
        # W — the unrelated sibling that will later REUSE Z's freed label (the 2nd-hop false friend)
        w_text = (f"A {gt['piece']} on {gt['zone']} surrenders {rng.randint(2,6)} "
                  f"{gt['res']} whenever this separate provision is triggered.")
        log.append(Op(0, INSERT, game, uid=w_uid, parent=ch_uid, kind="article", label=Lw0,
                      tmpl=w_text, topic=f"{z_subj} (sibling reuser)"))

        # hop 1: S -> Y, follow_identity (S's printed label tracks Y's current label; honest hop)
        log.append(Op(0, ADD_XREF, game, from_uid=s_uid, to_uid=y_uid,
                      mode="follow_identity", incorporates=False))
        # hop 2: Y -> Z, frozen_label (Y prints Z's v0 label Lz0 verbatim, forever)
        log.append(Op(0, ADD_XREF, game, from_uid=y_uid, to_uid=z_uid,
                      mode="frozen_label", frozen_label=Lz0, incorporates=False))

        # vR: Z moves to a fresh label (frees Lz0); then W reuses Lz0 (label reuse). Order: Z vacates
        # BEFORE W claims it (both at vR; at() applies ops in log order). I4 holds at every version.
        log.append(Op(vR, RENUMBER, game, uid=z_uid, label=Lznew))
        log.append(Op(vR, RENUMBER, game, uid=w_uid, label=Lz0))


# ── Family C: near-duplicate cross-chapter provisions ─────────────────────────
# Each tuple = (shared topic phrase, (section_A, section_B), body template). The SAME body template
# is used for BOTH siblings (identical wording bar one incidental integer param), so flat dense
# retrieval cannot tell them apart; only the parent chapter/section disambiguates. The two section
# names are DISTINCT real-sounding chapter titles that do NOT collide with TOPICS section names, so
# the chapter heading is the only signal that separates the pair.
HIERARCHY_SUBJECTS = [
    ("the carry-over limit", ("Scoring Annex", "Resource Annex"),
     "No more than {n} units may be carried over under this provision."),
    ("the forfeiture clause", ("Conduct Annex", "Penalty Annex"),
     "A side forfeits {n} standings on a breach handled by this clause."),
    ("the holding cap", ("Reserve Annex", "Stockpile Annex"),
     "A side may keep at most {n} held items pending resolution under this rule."),
    ("the cooldown window", ("Timing Annex", "Substitution Annex"),
     "After triggering, a cooldown of {n} turns applies before the next use."),
]


def plant_hierarchy_dupes(game, gt, log, nuid, n_versions, rng):
    """Append near-duplicate cross-chapter sibling pairs (Family C, hierarchy-dependent retrieval).

    For each case we create TWO dedicated chapters with DISTINCT section names (A, B) and place ONE
    article in each that share the SAME sub-rule wording (a single incidental integer differs). Both
    articles carry the SAME human-readable topic phrase, so a query naming only the phrase is
    AMBIGUOUS (it matches both near-duplicates). The query additionally names ONE chapter/section; the
    gold is the article under THAT chapter (a pure function of the log: the article whose parent
    chapter's section == the named one). Internal topic tags are made unique per sibling
    ('<phrase> [<section>]') so the question generator can pin each one, while the query text uses the
    bare phrase. The pair is kept ALIVE across all versions; a REPLACE_TEXT in a later version tweaks
    one sibling's param but they STAY near-duplicates (same template) so flat dense still confuses them.
    """
    n_cases = 2 if n_versions >= 6 else 1
    base_ci = 300                                  # dedicated prefix the main loop / Family A never emit
    majors = [v for v in range(1, n_versions) if v % 3 == 0]
    # pick DISTINCT subjects per game so every case uses unique section names AND a unique topic phrase
    # within the game — the chapter heading is then a genuine disambiguator (no two chapters share a name).
    subj_base = rng.randrange(len(HIERARCHY_SUBJECTS))
    for k in range(n_cases):
        phrase, (sec_a, sec_b), body_tmpl = HIERARCHY_SUBJECTS[(subj_base + k) % len(HIERARCHY_SUBJECTS)]
        ci_a, ci_b = base_ci + 2 * k, base_ci + 2 * k + 1   # two distinct chapter prefixes per case

        ch_a, ch_b = nuid(), nuid()
        # Chapter headings carry the section name in the SAME "<...> in <Game>." form build_units/proper_name
        # already parse; this is the ONLY ingested signal that disambiguates the two near-duplicate articles.
        log.append(Op(0, INSERT, game, uid=ch_a, parent=None, kind="chapter", label=str(ci_a),
                      tmpl=f"Chapter {ci_a}: {sec_a} in {gt['name']}.", topic=sec_a.lower()))
        log.append(Op(0, INSERT, game, uid=ch_b, parent=None, kind="chapter", label=str(ci_b),
                      tmpl=f"Chapter {ci_b}: {sec_b} in {gt['name']}.", topic=sec_b.lower()))

        n_a = rng.randint(2, 9)
        n_b = rng.randint(2, 9)
        a_uid, b_uid = nuid(), nuid()
        la, lb = f"{ci_a}.1", f"{ci_b}.1"
        # Identical wording bar the incidental integer → near-duplicate; same shared phrase => ambiguous topic.
        log.append(Op(0, INSERT, game, uid=a_uid, parent=ch_a, kind="article", label=la,
                      tmpl=body_tmpl.format(n=n_a), topic=f"{phrase} [{sec_a}]"))
        log.append(Op(0, INSERT, game, uid=b_uid, parent=ch_b, kind="article", label=lb,
                      tmpl=body_tmpl.format(n=n_b), topic=f"{phrase} [{sec_b}]"))

        # Keep them alive across versions; tweak ONE sibling's param in a major version (still near-dup:
        # SAME template, different integer). This exercises point-in-time render while staying confusable.
        if majors:
            vR = majors[min(k, len(majors) - 1)]
            tweak_uid = a_uid if k % 2 == 0 else b_uid
            new_n = rng.randint(2, 9)
            log.append(Op(vR, REPLACE_TEXT, game, uid=tweak_uid, tmpl=body_tmpl.format(n=new_n)))


# ── REISSUE families subjects (kept off TOPICS / other families so each anchor is unique per game) ──
# C3 — repeal→re-enact: (subject of the re-enacted target T/T', subject of the citing source S).
#   The source S cross-references the target by content; the target is REPEALED at vR and re-enacted
#   as T' (new uid) with new wording but the SAME human-readable subject (so the content anchor of S
#   is stable while T's identity changes). Gold = the live lineage successor T' @v for v > vR.
C3_SUBJECTS = [
    ("the salvage protocol", "the salvage dispatch"),
    ("the quarantine order", "the quarantine notice"),
    ("the escort mandate", "the escort request"),
    ("the toll schedule", "the toll declaration"),
]
# C9 — reissue boundary: subjects for provisions CARRIED OVER across a complete reissue under a NEW
#   number (renumbered heavily). Each is named only by content; gold = the reissued provision @v.
C9_SUBJECTS = [
    "the boundary survey", "the harvest accord", "the ward rotation", "the census levy",
    "the passage rite", "the tribute count",
]
# C11 — supersession/conflict: (topic, earlier-provision wording, later-provision wording). Two
#   provisions on the SAME topic; a later amendment SUPERSEDES the earlier (earlier is REPEALED). Gold
#   = the in-force (later) provision @v after supersession; the earlier one @v before.
C11_SUBJECTS = [
    ("the overtime rule", "Overtime lasts {n} minutes under the earlier provision.",
     "Overtime lasts {n} minutes under the governing provision."),
    ("the stacking limit", "At most {n} markers may be stacked under the earlier provision.",
     "At most {n} markers may be stacked under the governing provision."),
    ("the appeal window", "An appeal is allowed within {n} minutes under the earlier provision.",
     "An appeal is allowed within {n} minutes under the governing provision."),
    ("the bonus cap", "A bonus is capped at {n} points under the earlier provision.",
     "A bonus is capped at {n} points under the governing provision."),
]


def plant_reissue_categories(game, gt, writer, log, nuid, n_versions, rng):
    """Plant the three HARD reissue-related categories (C3 / C9 / C11) in ONE dedicated chapter per game.

    The chapter uses label prefix 500 (never emitted by the main loop or Families A/B/C → I4 safe). All
    changes are recorded with EXISTING ops so freeze/replay/gold are unchanged:

      C3 (cross-ref through repeal→re-enact):
        T  — the cross-reference TARGET (label 500.1 at v0), carrying a distinctive subject.
        S  — a citing SOURCE; mode=follow_identity edge S→T (its printed §-label tracks T's CURRENT
             label). At vR, T is REPEALED and a NEW provision T' (new uid) is INSERTed with the SAME
             subject + new wording; a recorded MERGE([T], result=T') captures old→new identity continuity
             (lineage), and the S→T edge is AMENDed to S→T' (the citation now resolves to the successor).
             For v > vR gold = T' @v (the live lineage successor); for v <= vR gold = T @v.

      C9 (reissue boundary, heavy renumber):
        P  — a provision CARRIED OVER across a complete reissue at vRE. Before vRE it lives at a low
             number (e.g. 500.3); the reissue MERGE([P], result={P2, NEW heavy-renumbered label 500.40})
             closes P and mints P2 with lineage P→P2 (and the reissue also REPEALs a dropped provision D
             and INSERTs a brand-new provision N — so the boundary renumbers, drops and adds, like a real
             consolidated edition). The question asks for P's content by SUBJECT as of a post-reissue
             version; gold = P2 @v (the reissued provision, lineage successor of P).

      C11 (supersession/conflict):
        E  — the EARLIER provision on a topic (label 500.6). At vS a LATER provision L (label 500.7) on
             the SAME topic is INSERTed and E is REPEALED (superseded). A recorded MERGE is NOT used here
             (supersession is a replacement, not an identity carry-over) — instead the amendment file says
             "Article <E> is superseded by Article <L>". The question asks which rule governs the topic as
             of v; gold = E @v for v < vS, L @v for v >= vS (the in-force provision).
    """
    majors = [v for v in range(1, n_versions) if v % 3 == 0]
    if not majors:
        return
    lc = 500                                  # dedicated chapter prefix (I4-safe by construction)
    ch_uid = nuid()
    log.append(Op(0, INSERT, game, uid=ch_uid, parent=None, kind="chapter", label=str(lc),
                  tmpl=f"Chapter {lc}: Reissue and supersession provisions in {gt['name']}.",
                  topic="reissue and supersession provisions"))

    # pick distinct subjects per game so the content anchors are unique within the game
    c3_subj, c3_src_subj = C3_SUBJECTS[rng.randrange(len(C3_SUBJECTS))]
    c9_subj = C9_SUBJECTS[rng.randrange(len(C9_SUBJECTS))]
    c11_topic, c11_early_tmpl, c11_late_tmpl = C11_SUBJECTS[rng.randrange(len(C11_SUBJECTS))]

    # ── C3: cross-ref through repeal→re-enactment ──
    vR = majors[0]                            # repeal+re-enact happens at the first major version
    Lt, Ls, Lt2 = f"{lc}.1", f"{lc}.2", f"{lc}.20"   # T's, S's, and T''s (re-enacted) labels
    t_uid, s_uid, t2_uid = nuid(), nuid(), nuid()
    t_text = (f"The procedure for {c3_subj} requires a {gt['piece']} to log the action on {gt['zone']} "
              f"within {rng.randint(2,6)} turns.")
    log.append(Op(0, INSERT, game, uid=t_uid, parent=ch_uid, kind="article", label=Lt,
                  tmpl=t_text, topic=f"{c3_subj} (target)"))
    s_text = (f"When invoking {c3_src_subj}, first consult the rule in {{{{XREF}}}} "
              f"and apply it before proceeding.")
    log.append(Op(0, INSERT, game, uid=s_uid, parent=ch_uid, kind="article", label=Ls,
                  tmpl=s_text, topic=f"{c3_src_subj} (citing source)"))
    # S → T, follow_identity (printed label tracks T's CURRENT label; so pre-repeal a text-follow is honest)
    log.append(Op(0, ADD_XREF, game, from_uid=s_uid, to_uid=t_uid,
                  mode="follow_identity", incorporates=False))
    # vR: re-enact T as T' via a single MERGE([T], result=T') — this CLOSES T's interval, MINTS T' (new
    # uid, new wording, SAME subject) and RECORDS lineage T→T' in one op (replay's at() renders T' fully
    # from result; _build_registries mints T' with parents=[T]). We deliberately do NOT also emit a
    # separate INSERT for T' (that would mint T' twice → a duplicate interval). The S→T edge is then
    # AMENDed to S→T' so the citation follows the re-enactment, exactly as real law does.
    t2_text = (f"The procedure for {c3_subj}, as re-enacted, requires a {gt['piece']} to log the action "
               f"on {gt['zone']} within {rng.randint(7,12)} turns.")
    log.append(Op(vR, MERGE, game, sources=[t_uid],
                  result={"uid": t2_uid, "label": Lt2, "tmpl": t2_text, "topic": f"{c3_subj} (re-enacted)"}))
    # the citation now resolves to the live successor T' (real law: the cross-ref follows the re-enactment)
    log.append(Op(vR, AMEND_XREF, game, from_uid=s_uid, to_uid=t2_uid,
                  mode="follow_identity", incorporates=False))

    # ── C9: complete-reissue boundary (heavy renumber + drop + add) ──
    vRE = majors[min(1, len(majors) - 1)]     # reissue boundary (a later major version if available)
    Lp, Ld, Lp2, Ln = f"{lc}.3", f"{lc}.4", f"{lc}.40", f"{lc}.41"
    p_uid, d_uid, p2_uid, n_uid = nuid(), nuid(), nuid(), nuid()
    p_text = (f"Under {c9_subj}, each side records {rng.randint(2,7)} {gt['res']} held on {gt['zone']} "
              f"at the close of the round.")
    log.append(Op(0, INSERT, game, uid=p_uid, parent=ch_uid, kind="article", label=Lp,
                  tmpl=p_text, topic=f"{c9_subj} (carried)"))
    # D — a provision the reissue DROPS (repealed at the boundary; realistic consolidation). It carries a
    # DISTINCT subject ('the legacy clause') — NOT c9_subj — so its bare phrase never collides with the
    # carried provision P (which would make P's content anchor ambiguous and skip every C9 question).
    d_text = (f"Under the legacy clause, a {gt['piece']} on {gt['zone']} may bank {rng.randint(2,6)} "
              f"{gt['res']} before the reissue.")
    log.append(Op(0, INSERT, game, uid=d_uid, parent=ch_uid, kind="article", label=Ld,
                  tmpl=d_text, topic="the legacy clause (dropped at reissue)"))
    # the complete reissue at vRE: carry P over under a NEW heavy-renumbered label (MERGE→P2, lineage P→P2),
    # DROP D (REPEAL), and ADD a genuinely new provision N (INSERT). This is the consolidated edition.
    p2_text = (f"Under {c9_subj}, as consolidated in the reissued edition, each side records "
               f"{rng.randint(2,7)} {gt['res']} held on {gt['zone']} at the close of the round.")
    log.append(Op(vRE, REPEAL, game, uid=d_uid))
    log.append(Op(vRE, MERGE, game, sources=[p_uid],
                  result={"uid": p2_uid, "label": Lp2, "tmpl": p2_text, "topic": f"{c9_subj} (reissued)"}))
    # N — a genuinely new provision introduced by the reissue. DISTINCT subject ('the consolidation clause')
    # so it never collides with the carried provision P2's bare phrase post-reissue.
    n_text = (f"Under the consolidation clause, the reissued edition has a {gt['piece']} forfeit "
              f"{rng.randint(2,6)} {gt['res']} for a late record.")
    log.append(Op(vRE, INSERT, game, uid=n_uid, parent=ch_uid, kind="article", label=Ln,
                  tmpl=n_text, topic="the consolidation clause (reissue-new)"))

    # ── C11: supersession/conflict ──
    vS = majors[min(1, len(majors) - 1)]      # supersession version
    Le, Ll = f"{lc}.6", f"{lc}.7"
    e_uid, l_uid = nuid(), nuid()
    e_text = c11_early_tmpl.format(n=rng.randint(2, 9)) + f" This concerns {c11_topic} in {gt['name']}."
    log.append(Op(0, INSERT, game, uid=e_uid, parent=ch_uid, kind="article", label=Le,
                  tmpl=e_text, topic=f"{c11_topic} (earlier)"))
    # vS: the LATER provision L on the same topic is INSERTed; the earlier E is REPEALED (superseded).
    l_text = c11_late_tmpl.format(n=rng.randint(2, 9)) + f" This concerns {c11_topic} in {gt['name']}."
    log.append(Op(vS, INSERT, game, uid=l_uid, parent=ch_uid, kind="article", label=Ll,
                  tmpl=l_text, topic=f"{c11_topic} (governing)"))
    log.append(Op(vS, REPEAL, game, uid=e_uid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--versions", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260605)
    ap.add_argument("--out", default="games_bench/data/corpus.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    all_ops = []
    for gi in range(args.games):
        game, log = gen_game(gi, args.versions, rng)
        all_ops += log
    corpus = Corpus(all_ops)
    errs = corpus.check_invariants()
    n_nodes = sum(1 for o in all_ops if o.op == INSERT)
    print(f"generated {args.games} games × {args.versions} versions: {len(all_ops)} ops, {n_nodes} INSERTs, "
          f"hash={corpus.content_hash()}")
    print(f"invariants: {'OK' if not errs else errs[:5]}")
    if errs:
        raise SystemExit("INVARIANT VIOLATION — aborting (gold would be corrupt)")
    outp = REPO / args.out; outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps([o.as_dict() | {"op": o.op, "v": o.v, "game": o.game} for o in all_ops]))
    print(f"wrote {outp}")


if __name__ == "__main__":
    raise SystemExit(main())
