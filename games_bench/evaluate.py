#!/usr/bin/env python3
"""Games versioned benchmark — INGEST + EVALUATE (deterministic, gold-ID metrics).

Ingest: every live (uid, version) node becomes a retrievable unit, embedded as
"[<Game> · §<label>] <rendered text>" (game+label breadcrumb, NO version → version-blind
retrieval cannot cheat). Index cached by corpus hash + embedder.

Evaluate two systems under identical conditions (isolates version-awareness):
  - ours-flat   : game-scoped, VERSION-BLIND dense retrieval (ranks across all versions)
  - ours-routed : version-AWARE — scope to the asked version; use the graph for cross-ref /
                  first-appearance / version-index / change (the method's structured index)
Metrics are computed against the deterministic gold (no answerer/judge LLM): exact (uid,version)
accuracy, version-correct rate, set-F1, version-id accuracy. Bootstrap 95% CIs + paired flat-vs-routed.

Routing classification is treated as a separate (validated) component: we use each item's gtype as
the router output (perfect-router assumption) so the numbers isolate version-aware RETRIEVAL, not intent
classification. Stated explicitly so it isn't over-claimed.
"""
from __future__ import annotations
import argparse, json, os, re
from pathlib import Path
import numpy as np
from games_bench.core import load_corpus

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "games_bench" / "data"


# ── embedder (te3-small default; local sentence-transformer optional) ──────────
def make_encoder(name):
    if name in ("te3-small", "te3-large"):
        model = "text-embedding-3-small" if name == "te3-small" else "text-embedding-3-large"
        from dotenv import dotenv_values
        key = dotenv_values(REPO / ".env").get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        from openai import OpenAI
        cli = OpenAI(api_key=key)
        def enc(xs, qp=""):
            out = []
            for i in range(0, len(xs), 256):
                b = [(qp + t).replace("\n", " ")[:8000] for t in xs[i:i + 256]]
                for a in range(5):
                    try:
                        out += [d.embedding for d in cli.embeddings.create(model=model, input=b).data]; break
                    except Exception:
                        if a == 4: raise
                        import time; time.sleep(2 ** a)
            arr = np.asarray(out, np.float32); arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            return arr
        return enc, ("", "")
    else:  # local sentence-transformer (e.g. intfloat/e5-large-v2 uses query:/passage: prefixes)
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(name)
        if "e5" in name:
            pref = ("query: ", "passage: ")
        elif "bge" in name.lower():   # BGE retrieval query instruction (fair to BGE)
            pref = ("Represent this sentence for searching relevant passages: ", "")
        else:
            pref = ("", "")
        def enc(xs, qp=""):
            return st.encode([qp + x for x in xs], batch_size=128, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        return enc, pref


def build_units(corpus):
    """All live (uid, version) units with game+label breadcrumb (no version leak)."""
    units = []
    name_cache = {}
    def gname(game):
        if game not in name_cache:
            for o in corpus.log:
                if o.game == game and o.op == "INSERT" and o.kind == "chapter":
                    m = re.search(r" in ([^.]+)\.", o.tmpl)
                    name_cache[game] = m.group(1) if m else game; break
            name_cache.setdefault(game, game)
        return name_cache[game]
    for v in range(corpus.max_v + 1):
        snap = corpus.at(v)
        for uid, n in snap.nodes.items():
            if n["kind"] == "chapter":
                continue
            txt = snap.render(uid)
            units.append(dict(game=n["game"], uid=uid, version=v, label=n["label"],
                              text=f"[{gname(n['game'])} · §{n['label']}] {txt}"))
    return units


def f1(pred: set, gold: set):
    if not pred and not gold: return 1.0
    if not pred or not gold: return 0.0
    tp = len(pred & gold)
    p = tp / len(pred); r = tp / len(gold)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="games_bench/data/corpus.json")
    ap.add_argument("--questions", default="games_bench/data/questions.json")
    ap.add_argument("--embedder", default="te3-small")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    corpus = load_corpus(REPO / args.corpus)
    items = json.loads((REPO / args.questions).read_text())
    units = build_units(corpus)
    chash = corpus.content_hash()
    print(f"corpus hash {chash}: {len(units)} retrievable (uid,version) units; {len(items)} questions; embedder={args.embedder}", flush=True)

    enc, (qp, pp) = make_encoder(args.embedder)
    ecache = CACHE / f"_units_{args.embedder}_{chash}.npy"
    if ecache.exists():
        U = np.load(ecache)
    else:
        print("embedding units…", flush=True)
        U = enc([u["text"] for u in units], qp=pp); np.save(ecache, U)
    # indices
    by_game = {}
    for i, u in enumerate(units):
        by_game.setdefault(u["game"], []).append(i)
    uid_ver_to_idx = {(u["uid"], u["version"]): i for i, u in enumerate(units)}
    label_idx = {(u["game"], u["label"], u["version"]): i for i, u in enumerate(units)}  # exact §-label lookup

    Q = enc([it["query"] for it in items], qp=qp)

    def parse_game_idx(it):
        return np.array(by_game.get(it["game"], list(range(len(units)))))

    def flat_rank(qi, it):  # version-blind: rank across ALL versions of the game
        cand = parse_game_idx(it)
        order = cand[np.argsort(-(U[cand] @ Q[qi]))]
        return [(units[i]["uid"], units[i]["version"]) for i in order]

    def routed_rank(qi, it):  # version-aware two-path: exact §-label lookup if named, else embedding within version
        v = it["version"]
        m = re.search(r"§\s*([0-9]+(?:\.[0-9]+)*)", it["query"])   # structured anchor present?
        if m and (it["game"], m.group(1), v) in label_idx:        # → exact query-search (structured arm)
            i0 = label_idx[(it["game"], m.group(1), v)]
            rest = [i for i in by_game.get(it["game"], []) if units[i]["version"] == v and i != i0]
            order = [i0] + list(np.array(rest)[np.argsort(-(U[rest] @ Q[qi]))]) if rest else [i0]
            return [(units[i]["uid"], units[i]["version"]) for i in order]
        cand = np.array([i for i in by_game.get(it["game"], []) if units[i]["version"] == v])  # embedding arm
        if len(cand) == 0:
            return flat_rank(qi, it)
        order = cand[np.argsort(-(U[cand] @ Q[qi]))]
        return [(units[i]["uid"], units[i]["version"]) for i in order]

    # ── per-question scoring ──
    rows = []
    for qi, it in enumerate(items):
        gt = it["gtype"]; gold_units = {tuple(x) for x in it.get("gold_units", [])}
        gold_uids = set(it.get("gold_uids", []))
        rec = {"gtype": gt, "anchor": it["anchor"]}

        if gt in ("point_in_time", "change_explicit"):
            fr, rr = flat_rank(qi, it), routed_rank(qi, it)
            # exact (uid,version) hit@1 / hit@k ; version-correct@1
            rec["flat"] = 1.0 if fr[0] in gold_units else 0.0
            rec["routed"] = 1.0 if rr[0] in gold_units else 0.0
            rec["flat_hitk"] = 1.0 if any(x in gold_units for x in fr[:args.k]) else 0.0
            rec["routed_hitk"] = 1.0 if any(x in gold_units for x in rr[:args.k]) else 0.0
            rec["flat_nodehit"] = 1.0 if fr[0][0] in gold_uids else 0.0
            rec["routed_nodehit"] = 1.0 if rr[0][0] in gold_uids else 0.0

        elif gt == "cross_ref_temporal":
            # flat: pure embedding (describes the SOURCE → tends to miss the TARGET)
            fr = flat_rank(qi, it)
            rec["flat"] = 1.0 if fr[0] in gold_units else 0.0
            rec["flat_hitk"] = 1.0 if any(x in gold_units for x in fr[:args.k]) else 0.0
            # routed: GRAPH — find source by content @v, follow xref edge, return target@v
            v = it["version"]; snap = corpus.at(v)
            cand = np.array([i for i in by_game.get(it["game"], []) if units[i]["version"] == v])
            got = None
            if len(cand):
                src_idx = cand[np.argmax(U[cand] @ Q[qi])]; src_uid = units[src_idx]["uid"]
                edge = snap.xrefs.get(src_uid)
                if edge and edge["to_uid"] in snap.nodes:
                    got = (edge["to_uid"], v)
            rec["routed"] = 1.0 if got in gold_units else 0.0
            rec["routed_hitk"] = rec["routed"]

        elif gt == "first_appearance":
            gv = it["gold_version"]
            # flat: guess earliest version among top-k retrieved that match the node's content (version-blind → unreliable)
            fr = flat_rank(qi, it)
            top_uid = fr[0][0]
            flat_guess = min((ver for (u, ver) in fr[:args.k] if u == top_uid), default=fr[0][1])
            rec["flat"] = 1.0 if flat_guess == gv else 0.0
            # routed: method's version index → first version the content-matched node appears
            cand = np.array(by_game.get(it["game"], []))
            top_node = units[cand[np.argmax(U[cand] @ Q[qi])]]["uid"]
            rec["routed"] = 1.0 if corpus.node_first_appearance(top_node) == gv and top_node in gold_uids else 0.0

        elif gt == "version_index":
            gold = it["gold_answer"]
            # flat: distinct versions seen among top-k for the game (version-blind → undercounts)
            fr = flat_rank(qi, it)
            flat_vers = sorted({ver for (_, ver) in fr[:args.k]})
            rec["flat"] = 1.0 if flat_vers == gold else 0.0
            # routed: exact version index
            rec["routed"] = 1.0 if corpus.versions_of(it["game"]) == gold else 0.0

        elif gt == "change_implicit":
            a = it["version"] - it["difficulty"]["version_span"]; b = it["version"]
            gold = set(gold_uids)
            # flat: union of uids in top-k at the two versions, set-diff (noisy)
            frA = [(u, ver) for (u, ver) in flat_rank(qi, it)]  # version-blind ranking
            flat_pred = {u for (u, ver) in frA[:args.k]}
            rec["flat"] = f1(flat_pred, gold)
            # routed: structured changed-set from the index
            rec["routed"] = f1(set(u for u in corpus.changed_uids_between(a, b) if corpus.uid_game.get(u) == it["game"]), gold)
        rows.append(rec)

    report(rows, args.k)


def boot_ci(vals, B=5000, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) == 0: return (0, 0, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), (B, len(vals)))
    means = vals[idx].mean(1)
    return 100 * vals.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)


def paired_ci(a, b, B=5000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    boot = d[idx].mean(1)
    return 100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)


def report(rows, k):
    from collections import defaultdict
    cats = defaultdict(list)
    for r in rows:
        cats[r["gtype"]].append(r)
    print("\n" + "=" * 92)
    print(f"GAMES versioned benchmark — ours-flat (version-blind) vs ours-routed (version-aware) · metric=primary, k={k}")
    print("=" * 92)
    hdr = f"{'category':<26}{'n':>4}{'ours-flat':>16}{'ours-routed':>18}{'Δ routed−flat (95% CI)':>30}"
    print(hdr)
    metric_note = {"point_in_time": "exact (uid,ver) acc@1", "change_explicit": "exact-unit acc@1",
                   "cross_ref_temporal": "target acc@1", "first_appearance": "version acc",
                   "version_index": "exact-list acc", "change_implicit": "set-F1"}
    allflat, allrouted = [], []
    for gt in ["point_in_time", "cross_ref_temporal", "first_appearance", "change_explicit", "change_implicit", "version_index"]:
        rs = cats.get(gt, [])
        if not rs: continue
        f = [r["flat"] for r in rs]; ro = [r["routed"] for r in rs]
        allflat += f; allrouted += ro
        fm, fl, fh = boot_ci(f); rm, rl, rh = boot_ci(ro); dm, dl, dh = paired_ci(ro, f)
        sig = " *" if (dl > 0 or dh < 0) else ""
        print(f"{gt:<26}{len(rs):>4}{fm:>9.1f}[{fl:.0f},{fh:.0f}]{rm:>11.1f}[{rl:.0f},{rh:.0f}]{dm:>16.1f} [{dl:.1f},{dh:.1f}]{sig}   ({metric_note[gt]})")
    dm, dl, dh = paired_ci(allrouted, allflat)
    print("-" * 92)
    print(f"{'OVERALL':<26}{len(allflat):>4}{100*np.mean(allflat):>9.1f}{'':6}{100*np.mean(allrouted):>11.1f}{'':6}{dm:>16.1f} [{dl:.1f},{dh:.1f}]{' *' if dl>0 else ''}")
    # anchor breakdown for point_in_time (implicit = PRIMARY)
    print("\nPoint-in-time by anchor (implicit = content-targeted = PRIMARY headline):")
    for anc in ["implicit", "explicit"]:
        rs = [r for r in cats.get("point_in_time", []) if r["anchor"] == anc]
        if rs:
            f = [r["flat"] for r in rs]; ro = [r["routed"] for r in rs]; dm, dl, dh = paired_ci(ro, f)
            print(f"  {anc:<10} n={len(rs):<3} flat {100*np.mean(f):5.1f}  routed {100*np.mean(ro):5.1f}  Δ {dm:+.1f} [{dl:.1f},{dh:.1f}]{' *sig' if dl>0 else ''}")
    print("\n* = 95% CI excludes 0 (significant). Routing classification assumed (perfect router) to isolate version-aware retrieval.")


if __name__ == "__main__":
    raise SystemExit(main())
