#!/usr/bin/env python3
"""SHARED RAG upgrade components for Games v3 (additive, used by BOTH OURS and
the fair baseline so the structural comparison stays honest).

This module provides the four pieces the v1.5 pipeline was missing:

  1. Te3LargeUnitIndex — a te3-large (text-embedding-3-large) DENSE index over
     the FULL CTV text history (every (clause, version) text) of every game,
     pulled from Neo4j. The strongest encoder in evaluate.make_encoder. Cached
     to data/graphs/games_v3_te3large_units.npy keyed by a stable component-order
     hash (rebuilt only if the corpus changes). User approved the full re-embed.

  2. hybrid_locate — for one query over one game's clause history: fuse the
     te3-large dense RANK and a BM25 RANK (rank_bm25, query CONTENT keywords)
     with Reciprocal Rank Fusion (RRF, k=60). Returns the top-K DISTINCT
     components (one entry per component, best-ranked text). This is the locate
     step that BOTH OURS (with the structural graph step layered on) and the FAIR
     baseline use. Only the structural step differs between the two systems.

  3. qwen_reader — final pass. Build a prompt with the top-K date-resolved clause
     excerpts (each labelled §label + as-of year), include any repeal fact, call
     Qwen (qwen_8b, thinking disabled) to GENERATE the free-text answer.

  4. judge_answer — LLM judge (DeepSeek deepseek-chat, GPT-4o-mini fallback):
     given (question, gold, candidate) → strict YES/NO whether the candidate is
     CORRECT. Replaces text-match for generated answers. Non-deterministic; run
     once and report.

It reads ONLY ingested CTV/text/interval data from the graph; no gold leak.
ADDITIVE: does not touch core.py / freeze.py / src/*.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRAPHS = REPO / "data" / "graphs"
TE3_CACHE = GRAPHS / "games_v3_te3large_units.npy"
TE3_META = GRAPHS / "games_v3_te3large_units.meta.json"


# ── content-keyword extraction for BM25 (strip stopwords + boilerplate) ──────

# Common English stopwords + the query boilerplate the v3 questions share
# ("In <Game>, as of YEAR, what is the rule on …"). Stripping these leaves the
# CONTENT keywords ("advantage craft following directly behind").
_STOP = set("""
a an and are as at be been being by did do does for from had has have how if in
into is it its may must no not of on or over per same than that the their then
there these this to under unused was were what when where which while who whom
why will with would you your each its single rule what is the on does do edition
amendment year current
""".split())

_QUERY_BOILERPLATE = re.compile(
    r"\b(as of|under the|in which|first introduced|what is the rule on|"
    r"what did|how did|which amendment|which numbered amendment|in what year|"
    r"edition|amendment no\.?|of \d{4}|\b20\d{2}\b)\b",
    re.IGNORECASE,
)

# Game names / aliases to strip (they scope the candidate set already; they add
# no discriminative signal WITHIN a game's clause history).
_GAME_TOKENS = {
    "tessellan", "halcyon", "drift", "rootbound", "cinderwell",
}

_TOKEN_RE = re.compile(r"[a-z][a-z\-']+")


def content_keywords(query: str) -> list[str]:
    """Lowercase the query, strip the boilerplate phrasing + the game name +
    'as of YEAR'/'edition'/'amendment' tokens + stopwords, returning the content
    keyword list used to build the BM25 query (e.g. for the slipstream question:
    ['advantage', 'craft', 'following', 'directly', 'behind'])."""
    q = query.lower()
    q = _QUERY_BOILERPLATE.sub(" ", q)
    toks = _TOKEN_RE.findall(q)
    out = []
    for t in toks:
        if t in _STOP or t in _GAME_TOKENS:
            continue
        if len(t) <= 2:
            continue
        out.append(t)
    return out


def _bm25_tokenize(text: str) -> list[str]:
    """Tokenizer for BM25 over clause texts (lowercase, drop stopwords so the
    document model matches the keyword query model)."""
    toks = _TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in _STOP and len(t) > 2]


# ── te3-large dense index over the FULL CTV text history ─────────────────────

def _fetch_full_history(drv) -> list[dict]:
    """Pull every (component, CTV) text for every non-izm game, ordered stably by
    (norm, component_id, version_number). This is the FULL CTV text history both
    systems' full-history indexes see (repealed clauses' historical text included)."""
    with drv.session() as s:
        rows = list(s.run(
            """
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
                  -[:HAS_VERSION]->(v:CTV)
                  -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            WHERE NOT coalesce(n.is_izm, false)
            RETURN n.norm_id AS norm, c.component_id AS cid, c.local_id AS lid,
                   t.full_text AS text, v.version_number AS vnum
            ORDER BY n.norm_id, c.component_id, v.version_number
            """))
    return [{"norm": r["norm"], "cid": r["cid"], "lid": r["lid"],
             "text": r["text"], "vnum": r["vnum"]} for r in rows]


def _order_hash(meta: list[dict]) -> str:
    """Stable hash of the (cid, vnum, text) order so the cache invalidates iff the
    corpus text/order changes."""
    h = hashlib.sha256()
    for m in meta:
        h.update(f"{m['cid']}|{m['vnum']}|{m['text']}".encode("utf-8"))
    return h.hexdigest()[:16]


class Te3LargeUnitIndex:
    """te3-large dense index over the FULL CTV text history (the strongest
    encoder). Built once from Neo4j, cached to disk keyed by a stable order hash.

    Exposes:
      * meta           : list of {norm, cid, lid, text, vnum} in stable order
      * emb            : (N, 3072) L2-normalised float32 matrix aligned to meta
      * embed_query(q) : (3072,) L2-normalised query vector (cached per query)
      * dense_scores(q, game) : (idxs, scores) cosine over one game's rows
    """

    def __init__(self, drv):
        self.drv = drv
        self._built = False
        self._qcache: dict[str, np.ndarray] = {}

    def _client(self):
        from dotenv import dotenv_values
        key = (dotenv_values(REPO / ".env").get("OPENAI_API_KEY")
               or os.environ.get("OPENAI_API_KEY"))
        from openai import OpenAI
        return OpenAI(api_key=key)

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        cli = self._client()
        out = []
        for i in range(0, len(texts), 256):
            batch = [t.replace("\n", " ")[:8000] for t in texts[i:i + 256]]
            for attempt in range(5):
                try:
                    resp = cli.embeddings.create(
                        model="text-embedding-3-large", input=batch)
                    out.extend([d.embedding for d in resp.data])
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    import time
                    time.sleep(2 ** attempt)
        arr = np.asarray(out, dtype=np.float32)
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        return arr

    def _build(self):
        self.meta = _fetch_full_history(self.drv)
        ohash = _order_hash(self.meta)
        # Reuse cache iff the order hash matches.
        cached = None
        if TE3_CACHE.exists() and TE3_META.exists():
            try:
                m = json.loads(TE3_META.read_text())
                if m.get("order_hash") == ohash and m.get("n") == len(self.meta):
                    cached = np.load(TE3_CACHE)
                    if cached.shape[0] != len(self.meta):
                        cached = None
            except Exception:
                cached = None
        if cached is not None:
            self.emb = cached.astype(np.float32)
            self._cache_hit = True
        else:
            print(f"[te3-large] embedding {len(self.meta)} CTV units "
                  f"(full re-embed)…", flush=True)
            self.emb = self._embed_texts([m["text"] for m in self.meta])
            GRAPHS.mkdir(parents=True, exist_ok=True)
            np.save(TE3_CACHE, self.emb)
            TE3_META.write_text(json.dumps(
                {"order_hash": ohash, "n": len(self.meta),
                 "encoder": "text-embedding-3-large", "dim": int(self.emb.shape[1])},
                indent=2))
            self._cache_hit = False
        # game → row indices (stable order)
        self.by_game: dict[str, list[int]] = {}
        for i, m in enumerate(self.meta):
            self.by_game.setdefault(m["norm"], []).append(i)
        self._built = True

    def ensure(self):
        if not self._built:
            self._build()

    def embed_query(self, query: str) -> np.ndarray:
        self.ensure()
        if query not in self._qcache:
            self._qcache[query] = self._embed_texts([query])[0]
        return self._qcache[query]

    def dense_scores(self, query: str, game: Optional[str]):
        """Return (idxs, scores) over the rows of `game` (or all), cosine to the
        te3-large query vector. idxs index into self.meta."""
        self.ensure()
        q = self.embed_query(query)
        idxs = (self.by_game.get(game, list(range(len(self.meta))))
                if game else list(range(len(self.meta))))
        idxs = np.asarray(idxs)
        scores = self.emb[idxs] @ q
        return idxs, scores


# ── HYBRID locate: te3-large dense ⊕ BM25, fused by RRF, top-K DISTINCT comps ─

def hybrid_locate(index: Te3LargeUnitIndex, query: str, game: Optional[str],
                  k: int = 5, rrf_k: int = 60) -> list[dict]:
    """Locate the topic's clause(s) over one game's FULL clause history by fusing
    a te3-large DENSE rank and a BM25 keyword rank with Reciprocal Rank Fusion.

    RRF score(component) = Σ_rankings 1/(rrf_k + rank), where each ranking is over
    the per-ROW candidates; we then collapse to DISTINCT COMPONENTS keeping each
    component's best (lowest) fused rank, and return the top-K components.

    Returns a list (best-first) of:
      {cid, lid, vnum, dense_rank, bm25_rank, rrf_score, text}
    one entry per distinct component (the highest-RRF row of that component).
    """
    from rank_bm25 import BM25Okapi

    index.ensure()
    idxs, dscores = index.dense_scores(query, game)
    if len(idxs) == 0:
        return []
    meta = index.meta

    # Dense ranking over the candidate rows (best=rank 0).
    dense_order = list(np.argsort(-dscores))  # positions into idxs
    dense_rank_of_pos = {pos: r for r, pos in enumerate(dense_order)}

    # BM25 ranking over the SAME candidate rows using the query's content keywords.
    docs = [_bm25_tokenize(meta[int(idxs[p])]["text"]) for p in range(len(idxs))]
    kw = content_keywords(query)
    if not kw:
        kw = _bm25_tokenize(query)
    bm = BM25Okapi(docs)
    bscores = bm.get_scores(kw)
    bm25_order = list(np.argsort(-bscores))
    bm25_rank_of_pos = {pos: r for r, pos in enumerate(bm25_order)}

    # RRF fuse per row, then collapse to DISTINCT components keeping best row.
    best_by_comp: dict[str, dict] = {}
    for pos in range(len(idxs)):
        row = meta[int(idxs[pos])]
        rrf = (1.0 / (rrf_k + dense_rank_of_pos[pos]) +
               1.0 / (rrf_k + bm25_rank_of_pos[pos]))
        cur = best_by_comp.get(row["cid"])
        if cur is None or rrf > cur["rrf_score"]:
            best_by_comp[row["cid"]] = {
                "cid": row["cid"], "lid": row["lid"], "vnum": row["vnum"],
                "dense_rank": dense_rank_of_pos[pos],
                "bm25_rank": bm25_rank_of_pos[pos],
                "rrf_score": rrf, "text": row["text"],
            }
    ranked = sorted(best_by_comp.values(), key=lambda d: -d["rrf_score"])
    return ranked[:k]


def dense_only_topk(index: Te3LargeUnitIndex, query: str, game: Optional[str],
                    k: int = 5) -> list[dict]:
    """te3-large DENSE-ONLY top-K distinct components (no BM25/RRF) — the dense
    leg in isolation, for the recall ablation table."""
    index.ensure()
    idxs, dscores = index.dense_scores(query, game)
    order = np.argsort(-dscores)
    seen, out = set(), []
    for pos in order:
        row = index.meta[int(idxs[int(pos)])]
        if row["cid"] in seen:
            continue
        seen.add(row["cid"])
        out.append({"cid": row["cid"], "lid": row["lid"], "vnum": row["vnum"],
                    "score": float(dscores[int(pos)]), "text": row["text"]})
        if len(out) >= k:
            break
    return out


# ── OLD MiniLM-dense-only locate (the v1.5 LOCATE) for the recall comparison ──

class MiniLMDenseLocate:
    """The OLD locate step: paraphrase-multilingual-MiniLM-L12-v2 dense over the
    full CTV history (active + repealed). This is exactly what OURS's
    HistoricalTopicIndex / the fair baseline used in v1.5. Kept here ONLY to
    measure RETRIEVAL-RECALL@K of the OLD locate vs the NEW te3-large+hybrid."""

    def __init__(self, drv):
        self.drv = drv
        self._built = False

    def _build(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.meta = _fetch_full_history(self.drv)
        self.emb = self.model.encode(
            [m["text"] for m in self.meta], batch_size=64,
            convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False).astype(np.float32)
        self.by_game = {}
        for i, m in enumerate(self.meta):
            self.by_game.setdefault(m["norm"], []).append(i)
        self._built = True

    def topk(self, query: str, game: Optional[str], k: int = 5) -> list[dict]:
        if not self._built:
            self._build()
        q = self.model.encode([query], convert_to_numpy=True,
                              normalize_embeddings=True).astype(np.float32)[0]
        idxs = np.asarray(self.by_game.get(game, list(range(len(self.meta)))))
        scores = self.emb[idxs] @ q
        order = np.argsort(-scores)
        seen, out = set(), []
        for pos in order:
            row = self.meta[int(idxs[int(pos)])]
            if row["cid"] in seen:
                continue
            seen.add(row["cid"])
            out.append({"cid": row["cid"], "lid": row["lid"],
                        "score": float(scores[int(pos)])})
            if len(out) >= k:
                break
        return out


# ── QWEN READER (final answer generation) ────────────────────────────────────

_READER_SYS = (
    "You answer questions about a board game's rules at a specific point in time. "
    "You are given the QUESTION and a short list of CANDIDATE clause excerpts, "
    "each already resolved to the version in force at the relevant date and "
    "labelled with its section number and as-of year. Some candidates may be "
    "irrelevant — pick the ONE candidate that actually answers the question. "
    "The candidates are ordered by relevance: Candidate 1 is the system's "
    "best match for the question's topic, so PREFER Candidate 1 unless it is "
    "clearly about a different topic than the question asks. "
    "Rules:\n"
    "- Answer ONLY from the candidates. Do not invent rules.\n"
    "- A candidate that says the rule has been REMOVED / repealed is a VALID "
    "answer, not an empty one: if Candidate 1 (the best topic match) says the "
    "rule is removed/repealed, answer that the rule no longer exists — do NOT "
    "fall back to a different, still-active rule from a lower candidate just "
    "because it has text.\n"
    "- Once you pick the relevant candidate, reproduce its rule COMPLETELY and "
    "FAITHFULLY — include EVERY condition, number, exception, and qualifying "
    "sentence in that candidate's text. Do NOT summarise, shorten, or drop any "
    "part of the rule (e.g. keep secondary clauses like 'and the immediate "
    "removal of …', 'may be raised by five …', 'is not a foul'). It is better to "
    "quote the candidate's full text verbatim than to leave anything out.\n"
    "- If a candidate states the rule has been REMOVED / repealed (no such rule "
    "in force), and that is what the question asks for, say clearly that the rule "
    "no longer exists / was repealed (give the repeal year if shown).\n"
    "- For 'which amendment changed X' questions, name the amendment exactly as "
    "shown in the candidates (e.g. 'Amendment No. 2 of 2010').\n"
    "- If the question asks WHAT or HOW an amendment changed a rule, answer with "
    "the chosen candidate's RESULTING rule text, reproduced faithfully and in "
    "full. Do NOT phrase it as a before-and-after delta, and NEVER invent a "
    "previous value or a new value that is not present in the candidate text.\n"
    "- A candidate clause may REFER you to another section for the actual rule or "
    "value (e.g. 'valued as defined in section 3.1.1', 'sanctioned as for a "
    "renege under section 3.2.1'). When a candidate's resolved referenced text is "
    "provided (shown as 'Referenced §X: …'), base your answer on that REFERENCED "
    "text — that is where the actual rule/value lives — not on the referring "
    "sentence alone.\n"
    "- For 'in which edition was X first introduced' questions, give the edition "
    "year shown.\n"
    "- Do NOT append section numbers, 'as of YEAR', or version tags to your "
    "answer — the as-of-year metadata is only there to help you pick the right "
    "candidate; the answer itself must be just the rule/fact, with no year tag "
    "(unless the question explicitly asks for a year, e.g. an edition or "
    "amendment year).\n"
    "- Do not output your reasoning; output only the answer."
)


def qwen_reader(query: str, candidates: list[dict],
                model_key: str = "qwen_8b") -> str:
    """Generate the final answer from the top-K date-resolved candidates.

    candidates: list of {label, year, text, kind?} where `text` is the clause
    text in force (or a repeal fact). Returns the generated free-text answer.
    Falls back to the top candidate's text on any Qwen error (so the pipeline
    never crashes on a transient LLM failure)."""
    from src.llm_client import call_llm

    lines = []
    for i, c in enumerate(candidates, 1):
        tag = f"§{c.get('label', '?')}"
        if c.get("year"):
            tag += f", as of {c['year']}"
        lines.append(f"[Candidate {i}] ({tag}) {c.get('text', '')}")
    prompt = (f"QUESTION: {query}\n\nCANDIDATES:\n" + "\n".join(lines)
              + "\n\nANSWER:")
    try:
        out = call_llm(prompt, system_prompt=_READER_SYS, max_tokens=300,
                       temperature=0.0, enable_thinking=False,
                       model_key=model_key)
        out = (out or "").strip()
        if out:
            return out
    except Exception:
        pass
    # fallback: top candidate text verbatim.
    return candidates[0]["text"] if candidates else ""


# ── LLM JUDGE (DeepSeek deepseek-chat; GPT-4o-mini fallback) ─────────────────

_JUDGE_SYS = (
    "You are a strict grader for a temporal rules-retrieval benchmark. You are "
    "given a QUESTION, the GOLD answer (the ground truth), and a CANDIDATE answer "
    "produced by a system. Decide whether the CANDIDATE is CORRECT.\n"
    "CANDIDATE is CORRECT iff it conveys the SAME substantive rule / fact as the "
    "GOLD:\n"
    "- For a point-in-time rule: the candidate states the same rule with the same "
    "key numbers (e.g. same points/seconds/cells/limits) as the gold. Minor "
    "paraphrase is fine; wrong or missing numbers is INCORRECT.\n"
    "- If the GOLD says the rule was REMOVED / repealed ('no such rule in force'), "
    "the candidate is CORRECT iff it clearly says the rule no longer exists / was "
    "repealed. Stating a stale active rule as if current is INCORRECT.\n"
    "- For 'which amendment': the candidate must name the same amendment number "
    "and year as the gold.\n"
    "- For 'which edition first introduced': the candidate must give the same "
    "edition year as the gold.\n"
    "Output STRICTLY one word: YES if correct, NO if incorrect. No other text."
)


def _judge_client():
    """Return (client, model, name). Prefer DeepSeek; the caller falls back to
    GPT-4o-mini on a per-call error."""
    from dotenv import dotenv_values
    env = dotenv_values(REPO / ".env")
    dk = env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    from openai import OpenAI
    if dk:
        return OpenAI(api_key=dk, base_url="https://api.deepseek.com"), "deepseek-chat", "deepseek"
    key = env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return OpenAI(api_key=key), "gpt-4o-mini", "gpt-4o-mini"


# Lazily-initialised judge clients (reused across calls).
_JUDGE_PRIMARY = None
_JUDGE_FALLBACK = None


def judge_answer(question: str, gold: str, candidate: str) -> dict:
    """LLM judge → {verdict: bool, raw: str, model: str}. DeepSeek primary,
    GPT-4o-mini fallback on error. Non-deterministic by nature (LLM)."""
    global _JUDGE_PRIMARY, _JUDGE_FALLBACK
    if not (candidate or "").strip():
        return {"verdict": False, "raw": "(empty candidate)", "model": "none"}
    prompt = (f"QUESTION: {question}\n\nGOLD ANSWER: {gold}\n\n"
              f"CANDIDATE ANSWER: {candidate}\n\nIs the CANDIDATE correct? "
              f"Answer YES or NO.")
    if _JUDGE_PRIMARY is None:
        _JUDGE_PRIMARY = _judge_client()
    cli, model, name = _JUDGE_PRIMARY
    for client, mdl, nm in ((cli, model, name),):
        try:
            r = client.chat.completions.create(
                model=mdl,
                messages=[{"role": "system", "content": _JUDGE_SYS},
                          {"role": "user", "content": prompt}],
                max_tokens=8, temperature=0.0, timeout=90)
            raw = (r.choices[0].message.content or "").strip()
            return {"verdict": raw.upper().startswith("YES"),
                    "raw": raw, "model": nm}
        except Exception as e:
            primary_err = e
    # fallback to GPT-4o-mini
    try:
        if _JUDGE_FALLBACK is None:
            from dotenv import dotenv_values
            key = (dotenv_values(REPO / ".env").get("OPENAI_API_KEY")
                   or os.environ.get("OPENAI_API_KEY"))
            from openai import OpenAI
            _JUDGE_FALLBACK = (OpenAI(api_key=key), "gpt-4o-mini", "gpt-4o-mini")
        cli2, mdl2, nm2 = _JUDGE_FALLBACK
        r = cli2.chat.completions.create(
            model=mdl2,
            messages=[{"role": "system", "content": _JUDGE_SYS},
                      {"role": "user", "content": prompt}],
            max_tokens=8, temperature=0.0, timeout=90)
        raw = (r.choices[0].message.content or "").strip()
        return {"verdict": raw.upper().startswith("YES"),
                "raw": raw, "model": nm2}
    except Exception as e:
        return {"verdict": False, "raw": f"(judge error: {e})", "model": "error"}


# ── scaffolding stripper ─────────────────────────────────────────────────────
# The reader sometimes ECHOES its candidate scaffolding ("[Candidate 1] (§3.2.1,
# as of 2018) ...") verbatim into the answer. That is a presentation leak (a
# reviewer flagged it: a judge that passes a scaffolding-echoed answer is being
# lenient, and the echo unfairly flatters whichever system was handed the gold
# text first). We strip it from BOTH systems' answers identically before judging.
_SCAFFOLD_RE = re.compile(r"^\s*\[Candidate\s+\d+\]\s*\([^)]*\)\s*")


def strip_scaffold(text: str) -> str:
    """Remove a leading '[Candidate N] (§…, as of YYYY) ' scaffold the reader may
    have echoed. Applied to OURS and FAIR identically (fair comparison)."""
    if not text:
        return text
    prev = None
    out = text
    while out != prev:                      # strip repeated/nested scaffolds
        prev = out
        out = _SCAFFOLD_RE.sub("", out).strip()
    return out


# ── MULTI-RUN, MULTI-MODEL VOTED JUDGE ───────────────────────────────────────
# A single non-deterministic judge run is not A*-sound (a reviewer flagged it).
# We judge each answer with a SCHEDULE of judge calls spanning TWO model families
# (DeepSeek + GPT-4o-mini) and take the MAJORITY verdict, recording every vote so
# the flip rate (judge disagreement) is reported honestly.
_JUDGE_CLIENTS = None


def _make_clients() -> dict:
    """name -> (client, model_id) for every judge backend whose key is present."""
    from dotenv import dotenv_values
    env = dotenv_values(REPO / ".env")
    from openai import OpenAI
    clients = {}
    dk = env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if dk:
        clients["deepseek-chat"] = (
            OpenAI(api_key=dk, base_url="https://api.deepseek.com"), "deepseek-chat")
    ok = env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if ok:
        clients["gpt-4o-mini"] = (OpenAI(api_key=ok), "gpt-4o-mini")
    return clients


def _judge_one(model_name: str, question: str, gold: str, candidate: str) -> dict:
    global _JUDGE_CLIENTS
    if _JUDGE_CLIENTS is None:
        _JUDGE_CLIENTS = _make_clients()
    if model_name not in _JUDGE_CLIENTS:
        if not _JUDGE_CLIENTS:
            return {"verdict": False, "raw": "(no judge backend)", "model": "none"}
        model_name = next(iter(_JUDGE_CLIENTS))
    cli, mdl = _JUDGE_CLIENTS[model_name]
    prompt = (f"QUESTION: {question}\n\nGOLD ANSWER: {gold}\n\n"
              f"CANDIDATE ANSWER: {candidate}\n\nIs the CANDIDATE correct? "
              f"Answer YES or NO.")
    try:
        r = cli.chat.completions.create(
            model=mdl, messages=[{"role": "system", "content": _JUDGE_SYS},
                                 {"role": "user", "content": prompt}],
            max_tokens=8, temperature=0.0, timeout=90)
        raw = (r.choices[0].message.content or "").strip()
        return {"verdict": raw.upper().startswith("YES"), "raw": raw, "model": model_name}
    except Exception as e:
        return {"verdict": False, "raw": f"(err: {e})", "model": model_name, "error": True}


def judge_schedule(runs: int = 3) -> list:
    """The fixed judge schedule: DeepSeek + GPT-4o-mini interleaved to `runs`
    calls (so a 2nd model always participates when available)."""
    avail = list((_JUDGE_CLIENTS if _JUDGE_CLIENTS is not None else _make_clients()).keys())
    globals()["_JUDGE_CLIENTS"] = _JUDGE_CLIENTS or _make_clients()
    if not avail:
        return []
    if len(avail) >= 2:
        cyc = ["deepseek-chat", "gpt-4o-mini"] if set(["deepseek-chat", "gpt-4o-mini"]) <= set(avail) else avail
    else:
        cyc = avail
    return [cyc[i % len(cyc)] for i in range(runs)]


def judge_voted(question: str, gold: str, candidate: str, runs: int = 3) -> dict:
    """Judge an answer `runs` times across 2 model families; majority verdict.
    Returns {verdict, n_yes, n, flipped, votes:[{model,verdict,raw}]}."""
    if not (candidate or "").strip():
        return {"verdict": False, "n_yes": 0, "n": 0, "flipped": False, "votes": []}
    sched = judge_schedule(runs)
    votes = [_judge_one(m, question, gold, candidate) for m in sched]
    n = len(votes)
    yes = sum(1 for v in votes if v["verdict"])
    return {"verdict": (yes * 2 > n) if n else False, "n_yes": yes, "n": n,
            "flipped": 0 < yes < n,
            "votes": [{"model": v["model"], "verdict": v["verdict"], "raw": v["raw"]}
                      for v in votes]}


REMOVED_SENTINEL = "__REMOVED__"


def gold_answer_text(qrec: dict) -> str:
    """A natural-language GOLD answer for the judge (NOT the [§label] text-match
    format). Built from the dataset's gold fields."""
    g = qrec["gtype"]
    if g == "removed":
        ry = qrec.get("repealed_in_year")
        base = "The rule has been REMOVED / repealed; no such rule is in force"
        return base + (f" (repealed in the {ry} edition)." if ry else ".")
    if g == "provenance":
        return f"The rule was first introduced in the {qrec['gold_answer']} edition."
    if g == "amendment_id":
        return qrec["gold_answer"]
    # point_in_time / change → the gold rule text
    return qrec["gold_answer"]
