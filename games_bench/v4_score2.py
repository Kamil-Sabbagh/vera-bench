#!/usr/bin/env python3
"""Scorer v2 — deterministic KEY-FACT CONTAINMENT with PER-ITEM accept-variants.

Fixes both reviewers' F3 (high): the v1 scorer (v4_det_score.det_ok) was a GLOBAL
heuristic — number-words only (a model answering '3 points' was scored wrong), a
hard-coded 'two highest' phrase that only worked because every game cloned the same
penalty clause, and silent skipping of the reenact category.

v2 derives the acceptance test FROM EACH ITEM'S OWN GOLD at build time:

  * value items   : the gold's number in BOTH word and digit form ('six' and '6'),
                    anchored to its noun where possible to avoid stray-digit matches.
  * clause items  : a DISCRIMINATIVE SPAN — the shortest word n-gram (3..8) of the
                    gold clause that appears in NO OTHER clause of the same game at
                    any version. Reproducing the right clause ⇒ contains it; any
                    sibling clause ⇒ does not. Computed per item, no global phrases.
  * repeal items  : repeal/removed keywords (as before, but explicit per item).

The metric is honestly named CONTAINMENT (not 'exact match'): an answer scores 1 iff
it contains an accept-variant after normalisation (lowercase, punctuation-stripped,
digits normalised; answers longer than MAX_ANSWER_TOKENS=300 normalised tokens score False);
the audit module (v4_score2 --audit) measures FP/FN on constructed cases.

Run audit: python -m games_bench.v4_score2 --audit
"""
from __future__ import annotations
import re, sys, json, collections
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "games_bench" / "data"

NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
             "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "twenty": 20}
WORD_OF = {v: k for k, v in NUM_WORDS.items()}
REPEAL_MARKS = ("repeal", "removed", "no such", "no longer", "ceased", "revoked", "deleted")


def normalize(s: str) -> str:
    """lowercase; number-words -> digits; strip punctuation; collapse whitespace."""
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    toks = [str(NUM_WORDS.get(t, t)) for t in s.split()]
    return " ".join(toks)


# ── accept-variant derivation (build time; deterministic from gold) ──────────
_VALUE_PATS = [
    (r"scores?\s+(\w+)\s+points?", "point"),
    (r"exactly\s+(\w+)\s+actions?", "action"),
    (r"takes?\s+exactly\s+(\w+)\s+(\w+)", None),     # noun = 2nd group
    (r"worth\s+(\w+)\s+points?", "point"),
    (r"of\s+(\w+)\s+points?", "point"),
    (r"(\w+)\s+points?\b", "point"),
]


def _value_variants(gold: str):
    """Number variants ANCHORED to their noun ('6 point' / 'six point') — bare numbers
    are deliberately excluded (they false-positive on sibling clauses that mention the
    same digit). The normalised substring '6 point' also matches '6 points'."""
    g = (gold or "").lower()
    for pat, noun in _VALUE_PATS:
        m = re.search(pat, g)
        if m and m.group(1) in NUM_WORDS:
            n = NUM_WORDS[m.group(1)]
            w = m.group(1)
            stem = noun or re.sub(r"s$", "", m.group(2)) if (noun or m.lastindex >= 2) else "point"
            return [f"{n} {stem}", f"{w} {stem}"], f"{w}/{n}"
    return None, None


def _ngrams(words, n):
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def discriminative_span(gold: str, other_texts: list[str], lo: int = 3, hi: int = 8):
    """Shortest word n-gram of gold (normalised) present in NO other clause text of
    the game. Deterministic: first qualifying n-gram at the smallest n."""
    gw = normalize(gold).split()
    others = [normalize(t) for t in other_texts if t]
    for n in range(lo, hi + 1):
        for ng in _ngrams(gw, n):
            pat = f" {ng} "
            if not any(pat in f" {o} " for o in others):
                return ng
    return None


def discriminative_spans(gold: str, other_texts: list[str], lo: int = 3, hi: int = 8, k: int = 3):
    """Up to k non-overlapping discriminative spans (v3: multiple spans so a partial
    quotation can still match)."""
    gw = normalize(gold).split()
    others = [normalize(t) for t in other_texts if t]
    found, used = [], set()
    for n in range(lo, hi + 1):
        for i, ng in enumerate(_ngrams(gw, n)):
            if any(j in used for j in range(i, i + n)):
                continue
            if not any(f" {ng} " in f" {o} " for o in others):
                found.append(ng)
                used.update(range(i, i + n))
                if len(found) >= k:
                    return found
    return found


def keyterm_bag(gold: str, other_texts: list[str], min_len: int = 4):
    """v3 paraphrase tolerance for SPAN items: the gold's distinctive content words —
    words (len>=min_len) present in gold but in NO other clause text (siblings AND
    other versions). A faithful PARAPHRASE keeps most of them; a sibling clause or a
    wrong-version answer lacks them by construction. Returns (terms, k_min) or
    (None, 0) when fewer than 3 distinctive words exist."""
    gw = set(normalize(gold).split())
    ow = set()
    for t in other_texts:
        ow |= set(normalize(t).split())
    terms = sorted(w for w in (gw - ow) if len(w) >= min_len and not w.isdigit())
    if len(terms) < 3:
        return None, 0
    k_min = max(2, (len(terms) * 3 + 4) // 5)        # ceil(60%)
    return terms, k_min


def derive_accept(gold: str, cat: str, other_texts: list[str]) -> dict:
    """Per-item acceptance spec (v3): {kind, variants, keyterms, k_min}.
    other_texts = every OTHER clause's text in the same game (all versions, including
    other versions of the target — spans/keyterms are version-discriminative).
    SPAN items additionally accept a faithful PARAPHRASE via the key-term-bag
    criterion (reviewer fix: span-only containment scored paraphrasing models 0)."""
    g = (gold or "").lower()
    if any(k in g for k in ("removed", "repealed", "no such rule")):
        return {"kind": "repeal", "variants": [normalize(k) for k in REPEAL_MARKS],
                "keyterms": None, "k_min": 0}
    vv, tag = _value_variants(gold)
    if vv:
        # VALUE items: the asked fact is the number — keyterm-bag does NOT apply,
        # and NO generic text span is accepted (supervisor review MW2, 2026-08-12:
        # a span that omits the number let wrong-value answers pass). The ONLY
        # accepted variants are number+noun forms; a wrong number must fail.
        variants = [normalize(v).strip() for v in vv]
        return {"kind": "value", "tag": tag,
                "variants": sorted({v for v in variants if v}),
                "keyterms": None, "k_min": 0}
    spans = discriminative_spans(gold, other_texts)
    terms, k_min = keyterm_bag(gold, other_texts)
    # SENTENCE-LEVEL acceptance (v3.1): the gold clause often contains both an
    # offence-definition and the operative sanction; an answer to "what is the
    # penalty?" need only convey the operative sentence. Each long-enough sentence
    # gets its own spans/keyterms; matching ANY sentence's criteria passes.
    sentences = []
    for sent in re.split(r"(?<=[.;])\s+", gold or ""):
        if len(sent.split()) < 6:
            continue
        s_spans = discriminative_spans(sent, other_texts, k=10)  # cover the WHOLE sentence
        # in non-overlapping spans, so the operative tail (often the asked fact) is
        # always represented, not just the sentence head
        s_terms, s_kmin = keyterm_bag(sent, other_texts)
        if s_spans or s_terms:
            sentences.append({"spans": s_spans, "keyterms": s_terms, "k_min": s_kmin})
    if spans or terms or sentences:
        return {"kind": "span", "variants": spans, "keyterms": terms, "k_min": k_min,
                "sentences": sentences}
    return {"kind": "unscorable", "variants": [], "keyterms": None, "k_min": 0}


MAX_ANSWER_TOKENS = 300        # anti-gaming cap, ENFORCED here (not just in our runner):
                               # a degenerate submission that dumps the whole corpus to
                               # guarantee containment is scored INCORRECT.


def ok2(ans: str, accept: dict):
    """True/False containment verdict; None if the item carries no accept criteria.
    Answers longer than MAX_ANSWER_TOKENS normalised tokens score False (the
    documented containment-gaming defense lives in the released scorer).
    v3: SPAN items pass via ANY discriminative span OR the key-term-bag criterion
    (>= k_min of the gold's distinctive content words) — paraphrase-tolerant while
    sibling/wrong-version answers still fail."""
    if not accept or not (accept.get("variants") or accept.get("keyterms")):
        return None
    norm = normalize(ans)
    toks = norm.split()
    if len(toks) > MAX_ANSWER_TOKENS:
        return False
    a = f" {norm} "
    if accept["kind"] == "value":
        # 'N noun' with a word boundary after the (optionally plural) noun, so
        # '6 point'/'6 points' match but '6 pointless' does not
        return any(re.search(rf"\b{re.escape(v)}(?:s|es)?\b", norm)
                   for v in accept["variants"])
    if any(f" {v} " in a for v in accept.get("variants", [])):
        return True
    tset = set(toks)
    terms = accept.get("keyterms")
    if terms and sum(1 for w in terms if w in tset) >= accept.get("k_min", 10**9):
        return True
    for s in accept.get("sentences", []):
        if any(f" {v} " in a for v in s.get("spans", [])):
            return True
        st = s.get("keyterms")
        if st and sum(1 for w in st if w in tset) >= s.get("k_min", 10**9):
            return True
    return False


# ── helpers to build per-item accepts for the 32-game corpus ─────────────────
def game_clause_texts(game, corpus):
    """{label: set of texts across all versions} for every article in the game."""
    out = collections.defaultdict(set)
    g = game["id"]
    labels = {lbl for (lbl, k, *_r) in game["tree"] if k == "article"}
    for am in game["amendments"]:
        for ch in am["changes"]:
            if ch[0] == "INSERT":
                labels.add(ch[1][0])
    for v in range(corpus.max_v + 1):
        s = corpus.at(v)
        for lbl in labels:
            uid = f"{g}-{lbl}"
            if uid in s.nodes:
                out[lbl].add(s.render(uid))
    return out


def accept_for(game, corpus, q, gold):
    """Per-item accept spec. CRITICAL: `others` includes OTHER VERSIONS of the target
    clause itself (everything except the exact gold text), so a discriminative span is
    VERSION-discriminative — an answer carrying the wrong version's text must fail.
    (Without this, a date-blind system passes point-in-time questions via wording the
    versions share — caught in review of the first v2 run.)"""
    texts = game_clause_texts(game, corpus)
    others = [t for _lbl, ts in texts.items() for t in ts if t != gold]
    return derive_accept(gold, q["category"], others)


# ── independent paraphrase rewriter (round-5 fix: the earlier audit paraphrase was
# built FROM the accept spec's keyterms — circular). This rewriter reads ONLY the
# gold text and applies fixed transformation rules authored without consulting any
# accept spec: clause reordering, connective swaps, frame substitution. It does NOT
# use accept variants/keyterms. FN on these is an honest (still synthetic) estimate.
_REWRITE_SWAPS = [
    ("at the close of the contest", "when the contest ends"),
    ("at the close of the competition", "when the competition ends"),
    ("when the tally is taken at the close", "in the final tally"),
    ("is penalised by", "is punished with"),
    ("penalised by", "punished with"),
    ("is a breach", "counts as a breach"),
    ("shall be", "is"),
    ("may not", "cannot"),
]


def independent_rewrite(gold: str) -> str:
    t = gold or ""
    for a, b in _REWRITE_SWAPS:
        t = t.replace(a, b)
    # clause reorder: move the first comma-clause to the end
    parts = t.split(", ", 1)
    if len(parts) == 2:
        t = parts[1].rstrip(".") + " — " + parts[0] + "."
    return "Under the rules as they stand: " + t


# ── audit: constructed-case FP/FN (no human labels needed) ───────────────────
def audit():
    from games_bench.v4_games import GAMES, _corpus, derive_gold
    n_items = tp = fn = 0
    fp_pairs = sib_total = 0
    digit_pass = digit_total = 0
    para_pass = para_total = 0
    ind_pass = ind_total = 0
    nm_fp = nm_total = 0
    unscorable = []
    by_cat = collections.defaultdict(lambda: [0, 0, 0, 0])  # items, fn, sib, fp
    for game in GAMES:
        corpus = _corpus(game)
        texts = game_clause_texts(game, corpus)
        for q in game["questions"]:
            try:
                _v, gold = derive_gold(game, corpus, q)
            except Exception:
                continue
            acc = accept_for(game, corpus, q, gold)
            cat = q["category"]
            if not (acc["variants"] or acc.get("keyterms")):
                unscorable.append((game["id"], cat))
                continue
            n_items += 1
            c = by_cat[cat]; c[0] += 1
            # 1) the gold text itself must PASS (false-negative check)
            if ok2(gold, acc):
                tp += 1
            else:
                fn += 1; c[1] += 1
            # 2) every sibling clause text must FAIL (false-positive check)
            for lbl, ts in texts.items():
                if lbl == q.get("target"):
                    continue
                for t in ts:
                    sib_total += 1; c[2] += 1
                    if ok2(t, acc):
                        fp_pairs += 1; c[3] += 1
            # 3) digit form of a value answer must PASS (use the item's own noun)
            if acc["kind"] == "value":
                digit_total += 1
                v0 = acc["variants"][0]                    # e.g. '6 point' / '3 action'
                if ok2(f"The rule is {v0}s per item.", acc):
                    digit_pass += 1
            # 4) v3: a PARAPHRASE of a span item (its distinctive content words in a
            # fresh sentence frame, original spans broken) must PASS via keyterm-bag
            if acc["kind"] == "span" and acc.get("keyterms"):
                para_total += 1
                pseudo = "the rule provides that " + " and ".join(acc["keyterms"])
                if ok2(pseudo, acc):
                    para_pass += 1
            # 5) INDEPENDENT paraphrase (rewriter that never reads the accept spec)
            if acc["kind"] == "span":
                ind_total += 1
                if ok2(independent_rewrite(gold), acc):
                    ind_pass += 1
            # 6) ADVERSARIAL NEAR-MISS: fluent frame around WRONG content must FAIL
            #    (a) sibling clause content in a fluent frame
            sib = next((t for lbl, ts in texts.items() if lbl != q.get("target")
                        for t in ts if t), None)
            if sib:
                nm_total += 1
                if ok2("The rule clearly provides that " + sib[:400], acc):
                    nm_fp += 1
            #    (b) value items: same sentence with a DIFFERENT number must FAIL
            if acc["kind"] == "value":
                import re as _re2
                m = _re2.search(r"\b(" + "|".join(NUM_WORDS) + r")\b", gold.lower())
                if m:
                    w0 = m.group(1)
                    sub = "twenty" if w0 != "twenty" else "nine"
                    # replace EVERY occurrence (word and digit form) so the wrong
                    # answer genuinely lacks the right value
                    wrong = _re2.sub(rf"\b{w0}\b", sub, gold.lower())
                    wrong = _re2.sub(rf"\b{NUM_WORDS[w0]}\b", str(NUM_WORDS[sub]), wrong)
                    nm_total += 1
                    if ok2(wrong, acc):
                        nm_fp += 1
    print("=" * 78)
    print("SCORER v2 AUDIT — constructed-case FP/FN (deterministic, no human labels)")
    print("=" * 78)
    print(f"items with accept criteria: {n_items}  (unscorable: {len(unscorable)})")
    print(f"FN  — gold text fails its own accept:        {fn}/{n_items}")
    print(f"FP  — a sibling clause passes the accept:    {fp_pairs}/{sib_total} sibling texts")
    print(f"digit-form value answers accepted:           {digit_pass}/{digit_total}")
    print(f"PARAPHRASE of span items accepted (v3):      {para_pass}/{para_total}")
    print(f"INDEPENDENT-rewriter paraphrase accepted:    {ind_pass}/{ind_total}  (rewriter never reads accept specs)")
    print(f"ADVERSARIAL near-miss wrongly accepted (FP): {nm_fp}/{nm_total}  (fluent frame + wrong content / wrong number)")
    print(f"\n{'category':<20}{'items':>7}{'FN':>5}{'sibFP':>7}{'sibN':>8}")
    for cat, (n, f, s, p) in sorted(by_cat.items()):
        print(f"{cat:<20}{n:>7}{f:>5}{p:>7}{s:>8}")
    if unscorable:
        cnt = collections.Counter(c for _g, c in unscorable)
        print(f"\nunscorable by category: {dict(cnt)}")
    out = {"items": n_items, "fn": fn, "sibling_fp": fp_pairs, "sibling_total": sib_total,
           "digit_pass": digit_pass, "digit_total": digit_total,
           "unscorable": len(unscorable)}
    (DATA / "v4_scorer_audit.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {DATA / 'v4_scorer_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(audit() if "--audit" in sys.argv else 0)
