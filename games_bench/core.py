#!/usr/bin/env python3
"""Games versioned benchmark — CORE (event-sourced, no LLM).

The ONE canonical state is an append-only typed amendment LOG over UID-identified rule
nodes. `replay(log, v)` deterministically reconstructs the corpus at any version, and all
ground truth is computed from the log — never authored by an LLM. Identity is an immutable
`uid`; the displayed §-label is a version-scoped attribute (so RENUMBER/SPLIT/MERGE can't
corrupt gold). See docs/GAMES_BENCHMARK_DESIGN.md.

This module: data model (Op), replay(), invariants, and gold computation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
import hashlib, json

# ── amendment-op grammar ──────────────────────────────────────────────────────
# Each op is a typed event in the log. `v` = the version at which it takes effect.
INSERT, REPLACE_TEXT, REPEAL, RENUMBER, SPLIT, MERGE, ADD_XREF, AMEND_XREF = (
    "INSERT", "REPLACE_TEXT", "REPEAL", "RENUMBER", "SPLIT", "MERGE", "ADD_XREF", "AMEND_XREF")


@dataclass
class Op:
    v: int
    op: str
    game: str = ""
    uid: str = ""                       # primary target (INSERT/REPLACE/REPEAL/RENUMBER/SPLIT-source)
    parent: Optional[str] = None        # INSERT: parent uid (None=root)
    kind: str = ""                      # chapter|section|article|paragraph
    label: str = ""                     # display label (INSERT/RENUMBER)
    tmpl: str = ""                      # rule prose (may contain {{XREF:<uid>}} placeholders)
    topic: str = ""                     # short content tag (for question descriptors; not shown to retriever)
    into: list = field(default_factory=list)     # SPLIT: [{uid,label,tmpl,topic}, ...]
    sources: list = field(default_factory=list)  # MERGE: [uid, ...]
    result: dict = field(default_factory=dict)   # MERGE: {uid,label,tmpl,topic}
    from_uid: str = ""                  # (A)DD/AMEND_XREF
    to_uid: str = ""
    mode: str = "follow_identity"       # follow_identity | frozen_label
    frozen_label: str = ""              # frozen_label mode: the target's label AS OF the citing version
                                        #   (a FIXED string printed in the source text; does NOT track renumbers)
    incorporates: bool = False          # does the citing node inherit the target's amendment effects?

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v not in ("", None, [], {}, False)}


# ── replay: log -> corpus@v (the single source of truth) ──────────────────────
class Snapshot:
    """The corpus state AT a specific version: live nodes with rendered text + labels."""
    def __init__(self, v):
        self.v = v
        self.nodes: dict[str, dict] = {}    # uid -> {kind,parent,tmpl,label,topic,game}
        self.xrefs: dict[str, dict] = {}    # from_uid -> {to_uid,mode,incorporates}

    def live(self):
        return set(self.nodes)

    def render(self, uid):
        """Rendered text of a node at this version. The `{{XREF}}` slot is resolved via the
        node's cross-reference EDGE (not a hard-coded uid), so AMEND_XREF auto-updates the
        rendered label — prose can never desync from the edge.

        Two edge modes (faithful to real law):
          * follow_identity  → render the target's CURRENT §-label (tracks renumbers; default).
          * frozen_label     → render the FROZEN §-label captured when the citation was made
                               (a fixed string in the source text). After the target is
                               RENUMBERED and its old label REUSED by another live provision,
                               this printed label is a 'false friend': a query-time §-label
                               lookup lands on the REUSER, not the true (by-identity) target."""
        import re
        n = self.nodes.get(uid)
        if not n:
            return None
        edge = self.xrefs.get(uid)
        if edge and edge.get("mode") == "frozen_label" and edge.get("frozen_label"):
            # frozen string printed verbatim; survives even if the by-identity target moves/repeals
            label = "§" + edge["frozen_label"]
        elif edge and edge["to_uid"] in self.nodes:
            label = "§" + self.nodes[edge["to_uid"]]["label"]
        else:
            label = "[repealed reference]"
        return re.sub(r"\{\{XREF\}\}", label, n["tmpl"])


class Corpus:
    """Replays a log and answers all gold queries. The log is the only canonical state."""

    def __init__(self, log: list[Op]):
        self.log = sorted(log, key=lambda o: o.v)
        self.games = sorted({o.game for o in self.log if o.game})
        self.max_v = max((o.v for o in self.log), default=0)
        # derived registries (computed by a full replay)
        self.first_seen: dict[str, int] = {}        # uid -> mint version (node first-appearance)
        self.lineage: dict[str, dict] = {}          # uid -> {"parents":[...], "op":...}
        self.intervals: dict[str, list] = {}        # uid -> [[from,to], ...]  (to=None open)
        self.uid_game: dict[str, str] = {}
        self.uid_topic: dict[str, str] = {}
        self.amend_index: dict[int, list[Op]] = {}  # version -> ops applied at that version (post v0)
        self._build_registries()

    # -- registries (one pass over the log) --
    def _build_registries(self):
        cur_alive = set()
        for o in self.log:
            self.amend_index.setdefault(o.v, []).append(o)
            if o.op == INSERT:
                self._mint(o.uid, o.v, o.game, o.topic, parents=[], op=INSERT); cur_alive.add(o.uid)
            elif o.op == SPLIT:
                self._close(o.uid, o.v); cur_alive.discard(o.uid)
                for c in o.into:
                    self._mint(c["uid"], o.v, o.game, c.get("topic", ""), parents=[o.uid], op=SPLIT); cur_alive.add(c["uid"])
            elif o.op == MERGE:
                for s in o.sources:
                    self._close(s, o.v); cur_alive.discard(s)
                r = o.result
                self._mint(r["uid"], o.v, o.game, r.get("topic", ""), parents=list(o.sources), op=MERGE); cur_alive.add(r["uid"])
            elif o.op == REPEAL:
                self._close(o.uid, o.v); cur_alive.discard(o.uid)
            # REPLACE_TEXT / RENUMBER / xref ops don't change identity or intervals
        # close nothing else (open intervals stay open through max_v)

    def _mint(self, uid, v, game, topic, parents, op):
        if uid not in self.first_seen:
            self.first_seen[uid] = v
        self.lineage[uid] = {"parents": parents, "op": op}
        self.intervals.setdefault(uid, []).append([v, None])
        self.uid_game[uid] = game
        self.uid_topic[uid] = topic

    def _close(self, uid, v):
        ivs = self.intervals.get(uid)
        if ivs and ivs[-1][1] is None:
            ivs[-1][1] = v - 1

    # -- replay to a snapshot at version v --
    def at(self, v: int) -> Snapshot:
        snap = Snapshot(v)
        for o in self.log:
            if o.v > v:
                break
            if o.op == INSERT:
                snap.nodes[o.uid] = dict(kind=o.kind, parent=o.parent, tmpl=o.tmpl, label=o.label,
                                         topic=o.topic, game=o.game)
            elif o.op == REPLACE_TEXT:
                if o.uid in snap.nodes: snap.nodes[o.uid]["tmpl"] = o.tmpl
            elif o.op == RENUMBER:
                if o.uid in snap.nodes: snap.nodes[o.uid]["label"] = o.label
            elif o.op == REPEAL:
                snap.nodes.pop(o.uid, None); snap.xrefs.pop(o.uid, None)
            elif o.op == SPLIT:
                snap.nodes.pop(o.uid, None); snap.xrefs.pop(o.uid, None)
                for c in o.into:
                    snap.nodes[c["uid"]] = dict(kind=snap_kind(o), parent=parent_of(self, o.uid),
                                                tmpl=c["tmpl"], label=c["label"], topic=c.get("topic", ""), game=o.game)
            elif o.op == MERGE:
                for s in o.sources:
                    snap.nodes.pop(s, None); snap.xrefs.pop(s, None)
                r = o.result
                snap.nodes[r["uid"]] = dict(kind="article", parent=parent_of(self, o.sources[0]),
                                            tmpl=r["tmpl"], label=r["label"], topic=r.get("topic", ""), game=o.game)
            elif o.op == ADD_XREF:
                snap.xrefs[o.from_uid] = dict(to_uid=o.to_uid, mode=o.mode,
                                              frozen_label=o.frozen_label, incorporates=o.incorporates)
            elif o.op == AMEND_XREF:
                if o.from_uid in snap.xrefs:
                    snap.xrefs[o.from_uid].update(to_uid=o.to_uid, mode=o.mode,
                                                  frozen_label=o.frozen_label, incorporates=o.incorporates)
        return snap

    # ── GOLD computations (deterministic; never an LLM) ───────────────────────
    def versions_of(self, game) -> list[int]:
        return list(range(0, self.max_v + 1))   # every game spans all versions in this design

    def live_at(self, v, game=None) -> set:
        s = self.at(v)
        return {u for u in s.nodes if (game is None or s.nodes[u]["game"] == game)}

    def node_first_appearance(self, uid) -> int:
        return self.first_seen[uid]

    def lineage_root_first_appearance(self, uid) -> int:
        seen, stack, best = set(), [uid], self.first_seen[uid]
        while stack:
            u = stack.pop()
            if u in seen: continue
            seen.add(u)
            best = min(best, self.first_seen.get(u, best))
            stack += self.lineage.get(u, {}).get("parents", [])
        return best

    def changes_at(self, v) -> list[dict]:
        """Explicit changes introduced at version v: {uid, op, before, after}."""
        out = []
        prev = self.at(v - 1) if v > 0 else None
        for o in self.amend_index.get(v, []):
            if o.op == REPLACE_TEXT:
                before = prev.nodes[o.uid]["tmpl"] if prev and o.uid in prev.nodes else ""
                out.append(dict(uid=o.uid, op=o.op, before=before, after=o.tmpl))
            elif o.op in (INSERT, REPEAL, RENUMBER):
                out.append(dict(uid=o.uid, op=o.op))
            elif o.op == SPLIT:
                out.append(dict(uid=o.uid, op=o.op, into=[c["uid"] for c in o.into]))
            elif o.op == MERGE:
                out.append(dict(uid=o.result["uid"], op=o.op, sources=list(o.sources)))
        return out

    def changed_uids_between(self, v0, v1) -> set:
        """All uids touched by any op in (v0, v1]."""
        out = set()
        for v in range(v0 + 1, v1 + 1):
            for c in self.changes_at(v):
                out.add(c["uid"])
                out.update(c.get("into", [])); out.update(c.get("sources", []))
        return out

    def xref_resolve(self, from_uid, v) -> dict:
        """Cross-reference-temporal gold: follow the edge at version v, resolve the target,
        and (if incorporates) collect the amendment versions of the target up to v that flow in.
        Returns {target_uid, target_text, flows_in:[versions]}."""
        snap = self.at(v)
        edge = snap.xrefs.get(from_uid)
        if not edge or edge["to_uid"] not in snap.nodes:
            return {"target_uid": None, "target_text": None, "flows_in": []}
        tgt = edge["to_uid"]
        flows = []
        if edge["incorporates"]:
            for vv in range(0, v + 1):
                for c in self.changes_at(vv):
                    if c["uid"] == tgt and c["op"] in (REPLACE_TEXT, INSERT, SPLIT, MERGE):
                        flows.append(vv)
        return {"target_uid": tgt, "target_text": snap.render(tgt), "flows_in": sorted(set(flows))}

    # ── invariants (build-time gate) ──────────────────────────────────────────
    def check_invariants(self) -> list[str]:
        errs = []
        # I5 temporal sanity: intervals well-formed, non-overlapping per uid
        for uid, ivs in self.intervals.items():
            for a, b in ivs:
                if b is not None and b < a:
                    errs.append(f"interval inverted {uid}:{a}>{b}")
        # I2 lineage acyclic (DAG)
        for uid in self.lineage:
            seen, stack = set(), [uid]
            while stack:
                u = stack.pop()
                for p in self.lineage.get(u, {}).get("parents", []):
                    if p == uid:
                        errs.append(f"lineage cycle at {uid}"); break
                    if p not in seen:
                        seen.add(p); stack.append(p)
        # I4 label injective per version (no two live nodes share a §-label within a game)
        for v in range(0, self.max_v + 1):
            s = self.at(v)
            seen = {}
            for u, n in s.nodes.items():
                key = (n["game"], n["label"])
                if key in seen:
                    errs.append(f"dup label v{v} {key}: {u} & {seen[key]}")
                seen[key] = u
        # I6 no dangling xref (target live where edge live)
        for v in range(0, self.max_v + 1):
            s = self.at(v)
            for frm, e in s.xrefs.items():
                if frm in s.nodes and e["to_uid"] not in s.nodes:
                    errs.append(f"dangling xref v{v} {frm}->{e['to_uid']}")
        return errs

    def content_hash(self) -> str:
        h = hashlib.sha1()
        for o in self.log:
            h.update(json.dumps(o.as_dict(), sort_keys=True).encode())
        return h.hexdigest()[:16]


def load_log(path) -> list[Op]:
    """Load a serialized op list (list of dicts) into Op objects (missing fields -> defaults)."""
    import json as _json
    raw = _json.loads(Path(path).read_text()) if not isinstance(path, list) else path
    return [Op(**d) for d in raw]


def load_corpus(path) -> "Corpus":
    return Corpus(load_log(path))


def parent_of(corpus: "Corpus", uid):
    for o in corpus.log:
        if o.op == INSERT and o.uid == uid:
            return o.parent
    return None


def snap_kind(split_op):
    return "article"   # split children are articles by convention
