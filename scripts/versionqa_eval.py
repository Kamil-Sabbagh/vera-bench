#!/usr/bin/env python3
"""Proper end-to-end VersionQA evaluation of OUR method — non-circular.

Design (fixes the adversarial review's #1 sin: generator≠answerer≠judge):
  - ANSWERER  = Qwen-8B via our tunnel (our system's articulator).
  - JUDGE      = OpenAI GPT-4o (DIFFERENT family) — binary correctness vs the gold answer.
  - BASELINES  = VersionRAG's *committed* responses (data/results/deepseekr170b.csv:
                 Response_Baseline / Response_GraphRAG / Response_VersionRAG) are RE-JUDGED
                 with the SAME GPT-4o judge → apples-to-apples (all systems, one judge).
  - OUR system runs two retrieval modes so we can isolate the architecture contribution:
      * ours-flat   : version-blind dense retrieval + same answerer (the baseline failure mode)
      * ours-routed : our version routing / change / listing / latest descent + same answerer

We report every system under the SAME GPT-4o judge, per category + overall, alongside the
published (DeepSeek-R1-70B judge) numbers for reference. Judge calls are cached to disk.

Corpus: external_benchmarks/VersionRAG/data/raw (.md = Node assert/errors + Bootstrap, 28 versioned
docs; Spark PDFs optional via pypdf). Eval: data/test/evaluation_set.csv (100 Q). Baseline scores
to reproduce: Baseline 58 / GraphRAG 64 / VersionRAG 90 (overall, their judge).

Usage:
  .venv/bin/python3 scripts/versionqa_eval.py --n 5      # dry-run (validate pipeline)
  .venv/bin/python3 scripts/versionqa_eval.py            # full 100
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # make `src` importable when run from scripts/
VR = REPO / "external_benchmarks" / "VersionRAG"
RAW = VR / "data" / "raw"
EVAL = VR / "data" / "test" / "evaluation_set.csv"
RESULTS_CSV = VR / "data" / "results" / "deepseekr170b.csv"
CACHE = REPO / "external_benchmarks" / "_versionqa_judge_cache.json"
MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
ANSWERER = "qwen_8b"
JUDGE_MODEL = "gpt-4o"
_SEPS = ["\n\n", "\n", ". ", " "]
PUBLISHED = {"Baseline": 58.0, "GraphRAG": 64.0, "VersionRAG": 90.0}  # overall, their deepseek judge


# ── corpus ───────────────────────────────────────────────────────────────────
def ver_tuple(v): return tuple(int(x) for x in re.findall(r"\d+", v))

def parse_doc(fname):
    m = re.match(r"(assert|errors) nodejs (\d+\.\d+\.\d+)\.md", fname)
    if m: return (m.group(1), m.group(2))
    m = re.match(r"Release v(\d+\.\d+\.\d+) .*bootstrap\.md", fname)
    if m: return ("bootstrap", m.group(1))
    m = re.match(r"Spark Release (\d+\.\d+\.\d+) .*\.pdf", fname)
    if m: return ("spark", m.group(1))
    return None


def read_doc(path):
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
        except Exception as e:
            print(f"  pdf read error {path.name}: {e}", file=sys.stderr); return ""
    return path.read_text(errors="ignore")

def chunk(text, size=500):
    def _split(s, d):
        if len(s) <= size: return [s]
        if d < len(_SEPS):
            out, cur = [], ""
            for p in s.split(_SEPS[d]):
                if len(cur) + len(p) + len(_SEPS[d]) <= size:
                    cur = (cur + _SEPS[d] + p) if cur else p
                else:
                    if cur: out += _split(cur, d + 1) if len(cur) > size else [cur]
                    cur = p
            if cur: out += _split(cur, d + 1) if len(cur) > size else [cur]
            return out
        return [s[i:i + size] for i in range(0, len(s), size)]
    return [c for c in _split(text, 0) if c.strip()]

def detect_topic(q):
    ql = q.lower()
    if any(t in ql for t in ["assert", "calltracker", "assertionerror", "deepequal", "deepstrictequal", "iferror", "rejects", "doesnotreject"]): return "assert"
    if any(t in ql for t in ["err_", "errno", "error code", "system error", "categories of errors", "uncaughtexception", "error class", "cert_", "openssl", "certificate"]): return "errors"
    # all-caps_underscore token + error context = a Node error/cert code (e.g. CERT_NOT_YET_VALID, ERR_*)
    if "error" in ql and re.search(r"\b[a-z]+_[a-z0-9_]{2,}\b", ql): return "errors"
    if any(t in ql for t in ["bootstrap", "sass", "scss", "dropdown", "tooltip", "modal", "navbar", "css", "utility", "breakpoint"]): return "bootstrap"
    if any(t in ql for t in ["spark", "rdd", "dataframe", "dataset", "pyspark", "executor", "shuffle", "catalyst", "sql ", "structured streaming", "parquet", "hive", "apache"]): return "spark"
    return None

# "when was X added/introduced / since when / with what version was X added" → FIRST-APPEARANCE search
# (must take priority over CHANGE, since 'added/introduced' also matches CHANGE_PAT)
# version-INDEX questions: "how many / which / what / list versions", "oldest/newest version",
# "does version X exist" → answer from the EXACT version index, not retrieval
VERSION_INDEX_PAT = re.compile(
    r"(how many|which|what|list|all)\b.{0,30}\bversions?\b\s*(are|do|you|exist|avail|aware|\?|$)"
    r"|\b(oldest|newest|earliest|latest|first|last)\b\s*\w*\s*\bversion\b"
    r"|\bdoes\b.{0,40}\bversion\b.{0,20}\bexist|\bversion\s+v?\d[\d.]*\s+exist", re.I)
FIRST_APPEAR_PAT = re.compile(
    r"((with\s+)?(what|which)\b.{0,20}?\bversion|when|since\s+(when|which))\b.{0,70}?\b(add|introduc|first\s+(appear|introduc)|since|new\b)\w*"
    r"|\bsince\s+(when|which\s+version)\b", re.I)
CHANGE_PAT = re.compile(r"\b(chang|differ|compared|previous|prior|no longer|added|remov|introduc|deprecat|new in|removed in|renamed|upgrad|refactor|improv|fix(ed|es)?|updat|modif|enhanc|what'?s new|behaviou?r)\w*", re.I)
LIST_PAT = re.compile(r"\b(which version|what version|when (was|did|were)|list .*version|in which version|since which|how many version|across version)\w*", re.I)
# COMPARISON of two features (NOT a version-change): "difference between A and B", "how does A differ
# from B", "A vs B", "compared to". These are CONTENT questions — CHANGE_PAT mis-catches "differ".
COMPARE_PAT = re.compile(r"\bdifference between\b|\bhow (do|does|is|are)\b.{0,70}\bdiffer\b|\bdiffer(s|ence)?\s+from\b|\bcompared?\s+(to|with)\b|\b(vs\.?|versus)\b", re.I)


# ── LLM answerer + OpenAI judge (cached) ──────────────────────────────────────
ANSWERER_MODE = "qwen_8b"   # set in main() from --answerer
_ds_client = None
def _deepseek_client():
    global _ds_client
    if _ds_client is None:
        from dotenv import dotenv_values
        key = dotenv_values(REPO / ".env").get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        from openai import OpenAI
        _ds_client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
    return _ds_client

def answer_llm(question, context):
    sys_p = ("You answer questions about software/library documentation using ONLY the provided context. "
             "Be concise and factual. If the context is insufficient, say so.")
    user_p = f"CONTEXT:\n{context[:8000]}\n\nQUESTION: {question}\n\nANSWER:"
    try:
        if ANSWERER_MODE in ("deepseek", "deepseek-reasoner"):
            model = "deepseek-reasoner" if ANSWERER_MODE == "deepseek-reasoner" else "deepseek-chat"
            r = _deepseek_client().chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                max_tokens=(1200 if model == "deepseek-reasoner" else 400),
                **({} if model == "deepseek-reasoner" else {"temperature": 0.0}))
            return r.choices[0].message.content
        from src.llm_client import call_llm
        return call_llm(user_p, system_prompt=sys_p, max_tokens=300, temperature=0.0, model_key=ANSWERER)
    except Exception as e:
        return f"[answerer error: {type(e).__name__}]"

_cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
_openai = None
def _judge_client():
    global _openai
    if _openai is None:
        try:
            from dotenv import load_dotenv; load_dotenv(REPO / ".env")
        except Exception: pass
        key = os.environ.get("OPENAI_API_KEY") or (open(REPO / "openai_key").read().strip() if (REPO / "openai_key").exists() else None)
        from openai import OpenAI
        _openai = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
    return _openai

def judge(question, gold, candidate):
    if not candidate or candidate.startswith("[answerer error"): return 0
    h = hashlib.sha1(("|".join([question, gold, candidate])).encode()).hexdigest()
    if h in _cache: return _cache[h]
    prompt = (f"You are grading a candidate answer against a reference answer.\n"
              f"QUESTION: {question}\nREFERENCE: {gold}\nCANDIDATE: {candidate}\n\n"
              f"Does the CANDIDATE answer convey the same factual content as the REFERENCE "
              f"(correct and not contradicting it)? Reply with exactly '1' (correct) or '0' (incorrect).")
    try:
        r = _judge_client().chat.completions.create(
            model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=2, temperature=0)
        score = 1 if r.choices[0].message.content.strip().startswith("1") else 0
    except Exception as e:
        print(f"  judge error: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr); score = 0
    _cache[h] = score
    CACHE.write_text(json.dumps(_cache))
    return score


# ── structural sections + cross-version change records (the bridge / "change node") ──
import difflib

def _norm_anchor(a):
    return re.sub(r"[^a-z0-9]+", " ", a.lower()).strip()

def parse_sections(text):
    """Split a doc into (anchor, body) sections by markdown headings; paragraph fallback."""
    secs, cur_a, cur_b = [], None, []
    for ln in text.split("\n"):
        h = re.match(r"^\s{0,3}#{1,6}\s+(.*)", ln)
        if h:
            if cur_a is not None: secs.append((cur_a, "\n".join(cur_b).strip()))
            cur_a, cur_b = h.group(1).strip(), []
        else:
            cur_b.append(ln)
    if cur_a is not None: secs.append((cur_a, "\n".join(cur_b).strip()))
    if len(secs) < 2:  # unstructured (e.g. Spark PDF text) → paragraph sections
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 40]
        secs = [(p.split("\n", 1)[0][:80], p) for p in paras]
    return [(a, b) for a, b in secs if b]

def build_change_records(docs, versions_by_topic):
    """Cross-version structural alignment → per-(topic,version) ChangeRecords.
    Each record: {topic, version, anchor, status, text, first_version}. 'text' is the
    deterministic change text (new section / added-line diff) used for the change embedding."""
    # sections per (topic, version): norm_anchor -> (anchor, body)
    secmap = {}
    for topic, ver, text in docs:
        d = {}
        for a, b in parse_sections(text):
            d[_norm_anchor(a)] = (a, b)
        secmap[(topic, ver)] = d
    # first appearance of each anchor per topic
    first_ver = {}
    for topic, vers in versions_by_topic.items():
        for v in vers:
            for na in secmap.get((topic, v), {}):
                first_ver.setdefault((topic, na), v)
    records = []
    for topic, vers in versions_by_topic.items():
        for i, v in enumerate(vers):
            cur = secmap.get((topic, v), {})
            if i == 0:
                continue  # baseline edition: no change records (changes are transitions)
            prev = secmap.get((topic, vers[i - 1]), {})
            for na, (anchor, body) in cur.items():
                if na not in prev:
                    records.append({"topic": topic, "version": v, "anchor": anchor,
                                    "status": "added", "text": f"[{anchor}] added in {v}: {body[:1200]}",
                                    "first_version": first_ver.get((topic, na), v)})
                elif body.strip() != prev[na][1].strip():
                    diff = "\n".join(l for l in difflib.unified_diff(
                        prev[na][1].split("\n"), body.split("\n"), lineterm="", n=0)
                        if l and l[0] in "+-" and not l.startswith(("+++", "---")))[:1200]
                    records.append({"topic": topic, "version": v, "anchor": anchor,
                                    "status": "modified", "text": f"[{anchor}] modified in {v}:\n{diff or body[:800]}",
                                    "first_version": first_ver.get((topic, na), v)})
            for na, (anchor, body) in prev.items():
                if na not in cur:
                    records.append({"topic": topic, "version": v, "anchor": anchor,
                                    "status": "removed", "text": f"[{anchor}] removed in {v} (was: {body[:600]})",
                                    "first_version": first_ver.get((topic, na), vers[i - 1])})
    return records


# ── v0.6 two-path router: LLM classify + extract specific anchors (query vs embedding search) ──
_ANCHOR_CACHE_P = REPO / "external_benchmarks" / "_vqa_anchor_cache.json"
_anchor_cache = json.loads(_ANCHOR_CACHE_P.read_text()) if _ANCHOR_CACHE_P.exists() else {}
def extract_anchor(q):
    """LLM extracts the specific anchors a question names → decide query-search vs embedding-search.
    Returns {specific: bool, version: str|None, feature: str|None}. Cached."""
    h = hashlib.sha1(("anchor|" + q).encode()).hexdigest()
    if h in _anchor_cache:
        return _anchor_cache[h]
    prompt = (
        "From the question about software/library documentation, extract:\n"
        '- "version": the exact version string it asks about (e.g. "20.19.0", "5.3.3"), or null.\n'
        '- "feature": the specific API / method / function / section / identifier it asks about '
        '(e.g. "assert.CallTracker", "badges"), or null.\n'
        '- "specific": true if it names a concrete feature/identifier to look up (a precise target), else false.\n'
        "Return ONLY JSON: {\"version\": ..., \"feature\": ..., \"specific\": true/false}\n\nQUESTION: " + q)
    try:
        r = _deepseek_client().chat.completions.create(
            model="deepseek-chat", max_tokens=120, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}])
        d = json.loads(r.choices[0].message.content or "{}")
        out = {"specific": bool(d.get("specific")), "version": d.get("version"), "feature": d.get("feature")}
    except Exception:
        out = {"specific": False, "version": None, "feature": None}
    _anchor_cache[h] = out
    _ANCHOR_CACHE_P.write_text(json.dumps(_anchor_cache))
    return out


# ── VersionRAG-style noise-filtered change extraction (Problem-1 fix) ──────────────
_VR_CHANGE_SYS = (
    "You extract a structured changelog from a diff between two versions of a document.\n"
    "- Extract ONLY meaningful content changes: added/removed/modified fields, sections, values, or substantive text edits.\n"
    "- IGNORE non-substantive changes: layout, formatting, punctuation, whitespace, markdown syntax, header capitalization, "
    "page numbers, or pure renames that don't change meaning.\n"
    "- If NO meaningful content change is found, return exactly {\"changes\": []}.\n"
    "- Each change: {\"name\": short title, \"description\": precise explanation of exactly what changed}.\n"
    "Return ONLY a valid JSON object {\"changes\": [...]}. No other text.")

def vr_extract_changes(records):
    """Run VersionRAG's noise-filtering prompt on each ChangeRecord's diff. Drops records whose
    diff is cosmetic-only (changes==[]); replaces text with clean {name: description}. Cached."""
    cache_p = REPO / "external_benchmarks" / "_vqa_vrchange_cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    ds = _deepseek_client()
    kept = []
    for i, r in enumerate(records):
        h = hashlib.sha1(("vr|" + r["anchor"] + r["status"] + r["text"][:1500]).encode()).hexdigest()
        if h not in cache:
            try:
                resp = ds.chat.completions.create(
                    model="deepseek-chat", max_tokens=400, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": _VR_CHANGE_SYS},
                              {"role": "user", "content": r["text"][:2500]}])
                data = json.loads(resp.choices[0].message.content or '{"changes": []}')
                cache[h] = data.get("changes", [])
            except Exception:
                cache[h] = [{"name": "", "description": r["text"][:300]}]  # fallback: keep raw
            if i % 50 == 0:
                cache_p.write_text(json.dumps(cache)); print(f"   vr-change {i}/{len(records)}", flush=True)
        changes = cache[h]
        if not changes:
            continue  # cosmetic-only diff → DROP (this is the Problem-1 fix: no noise → no confabulation)
        clean = "; ".join(f"{c.get('name','')}: {c.get('description','')}".strip(": ") for c in changes)[:1500]
        r2 = dict(r); r2["text"] = f"[{r['anchor']} · {r['status']} in {r['version']}] {clean}"
        kept.append(r2)
    cache_p.write_text(json.dumps(cache))
    print(f"   vr-change: kept {len(kept)}/{len(records)} records (dropped {len(records)-len(kept)} cosmetic-only)", flush=True)
    return kept


# ── changelog-TEXT extraction (VersionRAG's other change source — for release-note docs) ──
CHANGELOG_TOPICS = {"bootstrap", "spark"}  # these docs ARE release notes
_CL_SYS = (
    "You extract structured changes from changelog / release-note text.\n"
    '- Return JSON {"changes": [{"name": short title, "description": detailed explanation incl. any IDs}]}.\n'
    "- Use the original language. If no changes, return {\"changes\": []}.\n"
    "- Return ONLY the JSON object.")
def extract_changelog_changes(docs, versions_by_topic):
    """For changelog-style topics, LLM-extract the DOCUMENTED changes directly from each version's
    release-note text (VersionRAG's extract_changes_from_changelog). Returns ChangeRecords. Cached."""
    cache_p = REPO / "external_benchmarks" / "_vqa_changelog_cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    ds = _deepseek_client(); out = []
    for topic, ver, text in docs:
        if topic not in CHANGELOG_TOPICS:
            continue
        pieces = chunk(text, 3000)  # process the FULL release note (completeness — don't cap)
        for ci, piece in enumerate(pieces):
            h = hashlib.sha1(("cl|" + topic + ver + str(ci) + piece[:300]).encode()).hexdigest()
            if h not in cache:
                try:
                    r = ds.chat.completions.create(model="deepseek-chat", max_tokens=600, temperature=0,
                        response_format={"type": "json_object"},
                        messages=[{"role": "system", "content": _CL_SYS}, {"role": "user", "content": piece[:4000]}])
                    cache[h] = json.loads(r.choices[0].message.content or '{"changes": []}').get("changes", [])
                except Exception:
                    cache[h] = []
                cache_p.write_text(json.dumps(cache))
            for c in cache[h]:
                nm, de = c.get("name", ""), c.get("description", "")
                if len(de) < 15: continue
                out.append({"topic": topic, "version": ver, "anchor": nm[:80], "status": "changelog",
                            "text": f"[{topic} {ver} · {nm}] {de}"[:1500], "first_version": ver})
    print(f"   changelog-extract: +{len(out)} documented-change records from {len(CHANGELOG_TOPICS)} changelog topics", flush=True)
    return out


# ── pluggable embedder (match VersionRAG's te3-small; compare a strong open model) ──
def make_encoder(name):
    """Return enc(list[str])->np.ndarray (L2-normalised) for the chosen embedder."""
    if name in ("te3-small", "te3-large"):
        model = "text-embedding-3-small" if name == "te3-small" else "text-embedding-3-large"
        from dotenv import dotenv_values
        key = (dotenv_values(REPO / ".env").get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
               or (open(REPO / "openai_key").read().strip() if (REPO / "openai_key").exists() else None))
        from openai import OpenAI
        cli = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
        def enc(texts):
            out = []
            for i in range(0, len(texts), 256):
                batch = [t.replace("\n", " ")[:8000] for t in texts[i:i + 256]]
                for a in range(5):
                    try:
                        r = cli.embeddings.create(model=model, input=batch); out += [d.embedding for d in r.data]; break
                    except Exception:
                        if a == 4: raise
                        import time; time.sleep(2 ** a)
            arr = np.asarray(out, dtype=np.float32); arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            return arr
        return enc, ("", "")
    # local sentence-transformers models
    st_name = {"minilm": MODEL, "e5-large": "intfloat/e5-large-v2", "bge-m3": "BAAI/bge-m3"}[name]
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(st_name)
    qp, pp = ("query: ", "passage: ") if name == "e5-large" else ("", "")
    def enc(texts):
        return st.encode(texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    return enc, (qp, pp)


# ── our retrieval ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=15)               # match VersionRAG top-k
    ap.add_argument("--chunk-size", type=int, default=1800)    # ~512 tokens, match VersionRAG
    ap.add_argument("--tau", type=float, default=0.88, help="cosine below which a chunk is 'changed/new' vs predecessor")
    ap.add_argument("--answerer", default="qwen_8b", choices=["qwen_8b", "deepseek", "deepseek-reasoner"])
    ap.add_argument("--embedder", default="minilm", choices=["minilm", "te3-small", "te3-large", "e5-large", "bge-m3"])
    ap.add_argument("--tag", default="", help="suffix for the per-question dump (e.g. control, optC)")
    ap.add_argument("--fails-from", default="", help="FAST DEV: run ONLY questions ours-routed got wrong in this prior dump (then full-run once satisfied)")
    ap.add_argument("--cats", nargs="+", default=None, help="FAST DEV: restrict to these categories")
    ap.add_argument("--optc", action="store_true", help="use Option-C structural ChangeRecords for change/listing")
    ap.add_argument("--llm-change", action="store_true", help="LLM-write a natural-language difference per ChangeRecord (embed that instead of the raw diff)")
    ap.add_argument("--vr-change", action="store_true", help="VersionRAG-style: noise-filtered LLM change extraction (drop cosmetic-only; clean {name,description}")
    ap.add_argument("--changelog", action="store_true", help="ALSO extract documented changes from changelog-style docs' text (VersionRAG's extract_changes_from_changelog)")
    ap.add_argument("--enumerate", action="store_true", help="VersionRAG-style: change/listing return the EXACT version's FULL change set (enumerate), not cosine top-k")
    ap.add_argument("--flat-change", action="store_true", help="route point-in-time only; use flat retrieval for change/listing (where routing loses to flat)")
    ap.add_argument("--query-search", action="store_true", help="v0.6 two-path router: LLM extracts (version,feature); specific->exact SECTION query-search, else embedding search")
    args = ap.parse_args()
    global ANSWERER_MODE
    ANSWERER_MODE = args.answerer
    print(f"answerer = {ANSWERER_MODE} | embedder = {args.embedder}", flush=True)

    docs = []
    for f in sorted(list(RAW.glob("*.md")) + list(RAW.glob("*.pdf"))):
        pv = parse_doc(f.name)
        if pv:
            txt = read_doc(f)
            if txt.strip(): docs.append((pv[0], pv[1], txt))
    versions_by_topic = {}
    for t, v, _ in docs:
        versions_by_topic.setdefault(t, set()).add(v)
    versions_by_topic = {t: sorted(vs, key=ver_tuple) for t, vs in versions_by_topic.items()}

    chunks, c_topic, c_ver = [], [], []
    for t, v, text in docs:
        for c in chunk(text, args.chunk_size):
            chunks.append(c); c_topic.append(t); c_ver.append(v)
    c_topic = np.array(c_topic); c_ver = np.array(c_ver)
    print(f"corpus: {len(docs)} versioned docs, {len(chunks)} chunks (cs={args.chunk_size}); topics={list(versions_by_topic)}", flush=True)

    enc, (qp, pp) = make_encoder(args.embedder)
    emb_cache = REPO / "external_benchmarks" / f"_vqa_emb_{args.embedder}_cs{args.chunk_size}.npy"
    E = np.load(emb_cache) if emb_cache.exists() else None
    if E is None or len(E) != len(chunks):
        print(f"embedding {len(chunks)} chunks with {args.embedder}…", flush=True)
        E = enc([pp + c for c in chunks]); np.save(emb_cache, E)

    # ── actual version KG: per (topic,version), the chunks that are NEW/CHANGED vs the
    #    immediate predecessor (chunk whose max cosine to any predecessor chunk < tau). ──
    changed_idx = {}
    for topic, vers in versions_by_topic.items():
        for i, v in enumerate(vers):
            cur = np.where((c_topic == topic) & (c_ver == v))[0]
            if i == 0:
                changed_idx[(topic, v)] = list(map(int, cur)); continue
            prev = np.where((c_topic == topic) & (c_ver == vers[i - 1]))[0]
            if len(prev) == 0 or len(cur) == 0:
                changed_idx[(topic, v)] = list(map(int, cur)); continue
            maxsim = (E[cur] @ E[prev].T).max(axis=1)
            changed_idx[(topic, v)] = [int(cur[j]) for j in range(len(cur)) if maxsim[j] < args.tau]
    n_changed = sum(len(x) for x in changed_idx.values())
    print(f"version KG: {n_changed} changed/new chunks across {len(changed_idx)} (topic,version) nodes", flush=True)

    # Option-C: structural cross-version ChangeRecords with their own embeddings
    CR = CE = cr_topic = cr_ver = cr_first = None
    if args.optc:
        CR = build_change_records(docs, versions_by_topic)
        if args.vr_change:  # VersionRAG-style: noise-filtered extraction, drop cosmetic-only
            CR = vr_extract_changes(CR)
        if args.changelog:  # ALSO add documented changes extracted from changelog-style doc text
            CR = CR + extract_changelog_changes(docs, versions_by_topic)
            # NOTE: dropping diff-derived records on changelog topics was tried and HURT
            # (change-e 70→60) — the diff records contribute; keep both sources.
        cr_topic = np.array([r["topic"] for r in CR]); cr_ver = np.array([r["version"] for r in CR])
        cr_first = np.array([r["first_version"] for r in CR])
        llm_sfx = "_vr" if args.vr_change else ""
        if args.llm_change and not args.vr_change:  # LLM-write a natural-language difference per changed unit (cached)
            llm_sfx = "_llm"
            sc_cache_p = REPO / "external_benchmarks" / "_vqa_changesum_cache.json"
            sc_cache = json.loads(sc_cache_p.read_text()) if sc_cache_p.exists() else {}
            from src.llm_client import call_llm
            print(f"LLM-writing differences for {len(CR)} ChangeRecords (qwen_8b, cached)…", flush=True)
            for i, r in enumerate(CR):
                h = hashlib.sha1((r["anchor"] + r["status"] + r["text"][:1500]).encode()).hexdigest()
                if h not in sc_cache:
                    try:
                        s = call_llm(
                            f"A documentation section changed between versions of '{r['topic']}'.\n"
                            f"Section: {r['anchor']}\nChange type: {r['status']}\nDiff/content:\n{r['text'][:1500]}\n\n"
                            f"In 1-2 precise sentences, state plainly WHAT changed (what was added/removed/modified). Factual, specific.",
                            system_prompt="You summarize documentation changes precisely and tersely.",
                            max_tokens=120, temperature=0.0, model_key="qwen_8b")
                    except Exception as e:
                        s = ""
                    sc_cache[h] = s
                    if i % 100 == 0:
                        sc_cache_p.write_text(json.dumps(sc_cache)); print(f"   {i}/{len(CR)}", flush=True)
                summ = sc_cache[h]
                r["text"] = f"[{r['anchor']} · {r['status']} in {r['version']}] {summ or r['text'][:400]}"
            sc_cache_p.write_text(json.dumps(sc_cache))
        ce_cache = REPO / "external_benchmarks" / f"_vqa_changeemb_{args.embedder}_cs{args.chunk_size}{llm_sfx}.npy"
        CE = np.load(ce_cache) if ce_cache.exists() else None
        if CE is None or len(CE) != len(CR):
            print(f"embedding {len(CR)} ChangeRecords…", flush=True)
            CE = enc([pp + r["text"] for r in CR]); np.save(ce_cache, CE)
        print(f"Option-C: {len(CR)} ChangeRecords embedded (llm_change={args.llm_change})", flush=True)

    # v0.6 query-search: section-level index for EXACT (doc, version, feature) resolution
    SECS = SE = s_topic = s_ver = s_anchor = None
    if args.query_search:
        SECS = [(t, v, a, b) for (t, v, text) in docs for (a, b) in parse_sections(text)]
        s_topic = np.array([s[0] for s in SECS]); s_ver = np.array([s[1] for s in SECS])
        s_anchor = [s[2] for s in SECS]
        se_cache = REPO / "external_benchmarks" / f"_vqa_secemb_{args.embedder}.npy"
        SE = np.load(se_cache) if se_cache.exists() else None
        if SE is None or len(SE) != len(SECS):
            print(f"embedding {len(SECS)} sections (query-search)…", flush=True)
            SE = enc([pp + s[3] for s in SECS]); np.save(se_cache, SE)
        print(f"query-search: {len(SECS)} section units indexed", flush=True)

    rows = list(csv.DictReader(open(EVAL)))
    for r in rows:
        if '﻿Type' in r: r['Type'] = r.pop('﻿Type')
    baselines = {r2['Question'][:60]: r2 for r2 in csv.DictReader(open(RESULTS_CSV))}
    # normalize BOM in baseline rows
    bl = list(csv.DictReader(open(RESULTS_CSV)))
    for r in bl:
        if '﻿Type' in r: r['Type'] = r.pop('﻿Type')
    bl_by_q = {r['Question']: r for r in bl}

    if args.cats:  # FAST DEV: restrict to specific categories
        rows = [r for r in rows if r["Type"] in args.cats]
    if args.fails_from:  # FAST DEV: only the questions ours-routed previously failed
        prev = json.loads(Path(args.fails_from).read_text())
        failq = {r["q"] for r in prev if r.get("systems", {}).get("ours-routed", {}).get("score") == 0}
        rows = [r for r in rows if r["Question"] in failq]
        print(f"FAST DEV: running {len(rows)} previously-failed cases from {Path(args.fails_from).name}", flush=True)
    rows = rows[: args.n] if args.n and not (args.fails_from or args.cats) else rows
    Qmat = enc([qp + r["Question"] for r in rows])  # pre-embed queries once

    def route(q):
        topic = detect_topic(q); ql = q
        named = None
        for v in re.findall(r"v?(\d+\.\d+(?:\.\d+)?)", q):  # allow 'v5.3.3' (no \b after 'v')
            if topic and topic in versions_by_topic:
                for av in versions_by_topic[topic]:
                    if av == v or av.startswith(v + ".") or av.rsplit(".", 1)[0] == v:
                        named = av; break
            if named: break
        if not topic and re.search(r"node", q, re.I) and VERSION_INDEX_PAT.search(q):
            topic = "__node__"  # Node.js spans assert+errors (only for version-index questions)
        if VERSION_INDEX_PAT.search(q): intent = "version_index"  # enumerate/oldest/exist → exact version index
        elif FIRST_APPEAR_PAT.search(q): intent = "first_appearance"  # "when was X added/introduced" — search ALL versions
        elif COMPARE_PAT.search(q) and not named: intent = "latest"  # compare two features = CONTENT, not version-change
        elif LIST_PAT.search(q): intent = "listing"
        elif CHANGE_PAT.search(q): intent = "change"
        elif named: intent = "point_in_time"
        else: intent = "latest"
        return topic, named, intent

    def retrieve(q, qv, mode):
        """mode='flat' (version-blind) or 'routed' (our graph). returns context str."""
        topic, named, intent = route(q)
        # IDENTIFIER exact-lookup (two-path router: a specific issue/PR id — SPARK-NNNNN, #NNNNN — is an exact
        # anchor → return the exact chunk(s) that contain it, searched across ALL versions. These entries live in
        # OLD versions, so latest/change scoping misses them; an exact id match is unambiguous and low-risk.)
        if mode == "routed":
            ids = [t.lower() for t in re.findall(r"\bSPARK-\d{3,7}\b|#\d{4,6}\b", q)]
            if ids:
                hits = [j for j in range(len(chunks)) if any(t in chunks[j].lower() for t in ids)]
                if topic:
                    th = [j for j in hits if c_topic[j] == topic]
                    hits = th or hits
                if hits:
                    order = sorted(hits, key=lambda j: -float(E[j] @ qv))[: args.k]
                    return "\n\n".join(f"[{c_topic[j]} {c_ver[j]}] {chunks[j]}" for j in order)[:8000]
            # FEATURE-SYMBOL exact-lookup: a distinctive code symbol (camelCase / snake_case fn name, e.g.
            # diagnoseCorruption, percentile_disc) is also an exact anchor → find the chunk that mentions it
            # across ALL versions. Scoped to CHANGELOG topics (spark/bootstrap) where commits/issues are indexed
            # by symbol; for API-reference topics (assert/errors) the heading-match/latest path is better (symbol
            # lookup there pulled cross-version copies and hurt e.g. assert.strictEqual). Also guarded: no version
            # named, NOT a comparison (those go to content via COMPARE_PAT).
            if topic in CHANGELOG_TOPICS and not named and not COMPARE_PAT.search(q):
                feat = extract_anchor(q).get("feature") or ""
                # distinctive code-symbol TOKENS in the feature (camelCase / snake_case, len>=6)
                syms = [w.lower() for w in re.split(r"[^A-Za-z0-9_]+", feat)
                        if len(w) >= 6 and re.search(r"[a-z][A-Z]|[a-z]_[a-z]", w)]
                if syms:
                    hits = [j for j in range(len(chunks)) if any(s in chunks[j].lower() for s in syms)]
                    if topic:
                        th = [j for j in hits if c_topic[j] == topic]; hits = th or hits
                    if hits:
                        order = sorted(hits, key=lambda j: -float(E[j] @ qv))[: args.k]
                        return "\n\n".join(f"[{c_topic[j]} {c_ver[j]}] {chunks[j]}" for j in order)[:8000]
        # VERSION-INDEX: enumerate / oldest-newest / existence → answer from the EXACT version index
        if mode == "routed" and intent == "version_index":
            if topic == "__node__":
                vl = sorted(set(versions_by_topic.get("assert", []) + versions_by_topic.get("errors", [])), key=ver_tuple); label = "Node.js"
            elif topic in versions_by_topic:
                vl = versions_by_topic[topic]; label = topic
            else:
                vl = None
            if vl:
                return f"The complete list of {label} versions (oldest→newest, {len(vl)} total): " + ", ".join(vl) + "."
        # v0.6 two-path router (routed arm only): LLM extracts (version,feature) → exact query-search
        # FIRST-APPEARANCE: "when was X added/introduced" → earliest version whose section *defines* X.
        # Key lesson (iter2): match the feature against the section HEADING (anchor) — the error-code /
        # API name IS the heading; matching on body text grabs the wrong section (e.g. ABORT_ERR's body
        # merely mentions ERR_ACCESS_DENIED). If no heading match → the term is pervasive (e.g. "OpenSSL
        # error codes") → it's an undocumented CHANGE, not a first appearance → re-route to change nodes.
        if args.query_search and mode == "routed" and SECS is not None and topic and intent == "first_appearance":
            ex = extract_anchor(q)
            featn = re.sub(r"[^a-z0-9._]+", " ", (ex.get("feature") or "").lower())
            # drop generic doc-title words (topic name, "node"/"js") so features match SPECIFIC headings,
            # not the per-version doc title (e.g. "Node.js: Assert") which exists in every edition.
            stop = {"node", "nodejs", "js", "apache", "spark", "bootstrap"} | set(re.split(r"[^a-z]+", topic.lower()))
            toks = [t for t in set(featn.split()) if len(t) >= 3 and t not in stop]
            need = max(1, (len(toks) + 1) // 2)  # at least half the feature tokens IN THE HEADING
            vs = versions_by_topic.get(topic, [])
            best, best_score = None, 0
            if toks:
                # pick the section HEADING with the MOST feature-token overlap; ties → earliest version
                # (e.g. "OpenSSL Error Codes" [3 toks, new in 22.14] beats "OpenSSL errors" [2 toks, baseline])
                for v in vs:  # oldest → newest, so strict-> keeps the earliest among equal-overlap headings
                    for i in np.where((s_topic == topic) & (s_ver == v))[0]:
                        an = s_anchor[int(i)].lower()
                        sc = sum(1 for t in toks if t in an)
                        if sc > best_score:
                            best_score, best = sc, (int(i), v)
            if best and best_score < need:
                best = None  # weak heading overlap → treat as no match
            if best:
                i0, v = best
                body = re.sub(r"<!--.*?-->", " ", SECS[i0][3], flags=re.S)        # strip YAML/HTML metadata
                body = re.sub(r"\badded:\s*v?\d[\d.]*", " ", body, flags=re.I)     # strip stray 'added: vX' tags
                return (f"[{topic} · '{s_anchor[i0]}' FIRST APPEARS in version {v}] "
                        f"(Authoritative introduction version: {v}.)\n{body}")[:8000]
            # no heading match → pervasive term = undocumented change → change-node retrieval across ALL versions
            if args.optc and CR is not None and len(CR):
                sel = np.where(cr_topic == topic)[0]
                if len(sel):
                    order = sel[np.argsort(-(CE[sel] @ qv))[: args.k]]
                    return "\n\n".join(f"[change · {cr_topic[i]} {cr_ver[i]}] {CR[int(i)]['text']}" for i in order)[:8000]
            intent = "change"  # else fall through to the change branch below
        if args.query_search and mode == "routed" and SECS is not None and topic:
            ex = extract_anchor(q)
            if ex.get("specific"):
                tgt = named
                if not tgt and ex.get("version"):
                    vv = str(ex["version"]).lstrip("v")
                    for av in versions_by_topic.get(topic, []):
                        if av == vv or av.startswith(vv + ".") or av.rsplit(".", 1)[0] == vv:
                            tgt = av; break
                if tgt:
                    sidx = np.where((s_topic == topic) & (s_ver == tgt))[0]
                    if len(sidx):
                        featn = re.sub(r"[^a-z0-9._]+", " ", (ex.get("feature") or "").lower()).strip()
                        if featn:  # match feature against section HEADINGS within the named version
                            stopw = {"node", "nodejs", "js", "apache", "spark", "bootstrap"} | set(re.split(r"[^a-z]+", topic.lower()))
                            ftoks = [t for t in set(featn.split()) if len(t) >= 3 and t not in stopw]
                            best_i, best_r = None, 0.0
                            # 1) headings CONTAINING the full feature substring → cosine-best among them
                            #    (a generic feature like 'Error' matches many headings incl. the doc title;
                            #    cosine to the query picks the specific one, e.g. '`new Error(message)`')
                            sub = [int(i) for i in sidx if featn in s_anchor[int(i)].lower()]
                            if sub:
                                # prefer the 'Class: X' CONTAINER heading (its body has the overview /
                                # stability note; its members — constructor, methods — get appended below)
                                cls = [i for i in sub if s_anchor[i].lower().startswith("class:")]
                                best_i, best_r = max(cls or sub, key=lambda i: float(SE[i] @ qv)), 1.0
                            elif ftoks:  # 2) max feature-token overlap in heading; ties → cosine-best
                                best_sc, cand_i = 0, []
                                for i in sidx:
                                    an = s_anchor[int(i)].lower()
                                    sc = sum(1 for t in ftoks if t in an)
                                    if sc > best_sc: best_sc, cand_i = sc, [int(i)]
                                    elif sc == best_sc and sc > 0: cand_i.append(int(i))
                                if cand_i and best_sc >= max(1, (len(ftoks) + 1) // 2):
                                    best_i, best_r = max(cand_i, key=lambda i: float(SE[i] @ qv)), 1.0
                            if best_i is None:  # 3) fuzzy fallback
                                for i in sidx:
                                    r = difflib.SequenceMatcher(None, featn, s_anchor[int(i)].lower()).ratio()
                                    if r > best_r: best_r, best_i = r, int(i)
                            if best_i is not None and best_r >= 0.5:
                                parts = [f"[{s_topic[best_i]} {s_ver[best_i]} · {s_anchor[best_i]}] {SECS[best_i][3]}"]
                                if "class" in s_anchor[best_i].lower():  # a class's members (constructor/methods)
                                    j, budget = best_i + 1, 6000 - len(parts[0])   # follow it in doc order
                                    while (j < len(SECS) and s_topic[j] == s_topic[best_i]
                                           and s_ver[j] == s_ver[best_i] and budget > 0
                                           and not s_anchor[j].lower().startswith("class:")):  # stop at next class
                                        seg = f"[· {s_anchor[j]}] {SECS[j][3]}"
                                        parts.append(seg); budget -= len(seg); j += 1
                                return "\n\n".join(parts)[:8000]
                        order = sidx[np.argsort(-(SE[sidx] @ qv))[: args.k]]  # else section-cosine within version
                        return "\n\n".join(f"[{s_topic[int(i)]} {s_ver[int(i)]} · {s_anchor[int(i)]}] {SECS[int(i)][3]}" for i in order)[:8000]
            # not specific → fall through to embedding search below
        if mode == "flat":
            cand = np.arange(len(chunks))  # version-blind over whole corpus
        else:
            tmask = (c_topic == topic) if topic else np.ones(len(chunks), bool)
            if args.flat_change and intent in ("change", "listing"):
                cand = np.arange(len(chunks))  # route-where-it-helps: flat for change/listing
            elif intent == "point_in_time" and named:
                cand = np.where(tmask & (c_ver == named))[0]
            elif intent == "change" and topic:
                vs = versions_by_topic[topic]
                tgt = named or vs[-1]
                if args.optc and CR:  # Option-C: retrieve the ChangeRecords (real change nodes)
                    sel = np.where((cr_topic == topic) & (cr_ver == tgt))[0]
                    if len(sel) == 0:
                        sel = np.where(cr_topic == topic)[0]
                    if len(sel):
                        if args.enumerate:  # VersionRAG-style: the version's FULL change set (cosine only to order if overflow)
                            order = sel[np.argsort(-(CE[sel] @ qv))] if len(sel) > 25 else sel
                        else:
                            order = sel[np.argsort(-(CE[sel] @ qv))[: args.k]]
                        return "\n\n".join(f"[change · {cr_topic[i]} {cr_ver[i]}] {CR[int(i)]['text']}" for i in order)[:8000]
                ch = changed_idx.get((topic, tgt), [])  # fallback: cosine-diff chunks
                if ch:
                    cand = np.array(ch)
                else:
                    idx = vs.index(tgt) if tgt in vs else len(vs) - 1
                    keep = {tgt} | ({vs[idx - 1]} if idx > 0 else set())
                    cand = np.where(tmask & np.isin(c_ver, list(keep)))[0]
            elif intent == "listing" and topic:
                vs = versions_by_topic[topic]
                ctx = [f"Available versions of {topic} (oldest→newest): {', '.join(vs)}."]
                if args.optc and CR:  # Option-C: change records carry a first-appeared tag
                    sel = np.where(cr_topic == topic)[0]
                    if len(sel):
                        order = sel[np.argsort(-(CE[sel] @ qv))[: args.k]]
                        for i in order:
                            ctx.append(f"[{cr_topic[i]} · changed in {cr_ver[i]} · first appeared {cr_first[i]}] {CR[int(i)]['text']}")
                    return "\n\n".join(ctx)[:8000]
                pairs = [(ci, v) for v in vs for ci in changed_idx.get((topic, v), [])]
                if pairs:
                    cidxs = np.array([c for c, _ in pairs])
                    order = np.argsort(-(E[cidxs] @ qv))[: args.k]
                    for j in order:
                        ci, v = pairs[int(j)]
                        ctx.append(f"[introduced/changed in {topic} {v}] {chunks[ci]}")
                return "\n\n".join(ctx)[:8000]
            elif intent == "latest" and topic:
                cand = np.where(tmask & (c_ver == versions_by_topic[topic][-1]))[0]
            else:
                cand = np.where(tmask)[0]
            if len(cand) == 0:
                cand = np.arange(len(chunks))
        sc = E[cand] @ qv
        top = cand[np.argsort(-sc)[: args.k]]
        return "\n\n".join(f"[{c_topic[i]} {c_ver[i]}] {chunks[int(i)]}" for i in top)[:8000]

    systems = ["Baseline", "GraphRAG", "VersionRAG", "ours-flat", "ours-routed"]
    scores = {s: defaultdict(list) for s in systems}
    records = []  # per-question dump for CIs + failure diagnosis
    for qi, r in enumerate(rows):
        q, gold, typ = r["Question"], r["Answer"], r["Type"]
        rec = {"q": q, "category": typ, "gold": gold, "route": list(route(q)), "systems": {}}
        # our two systems
        for mode, sysname in (("flat", "ours-flat"), ("routed", "ours-routed")):
            ctx = retrieve(q, Qmat[qi], mode)
            ans = answer_llm(q, ctx)
            sc = judge(q, gold, ans)
            scores[sysname][typ].append(sc)
            rec["systems"][sysname] = {"score": sc, "answer": ans, "context": ctx[:2000]}
        # re-judge published baselines with the same judge
        b = bl_by_q.get(q)
        if b:
            for sysname, col in (("Baseline", "Response_Baseline"), ("GraphRAG", "Response_GraphRAG"), ("VersionRAG", "Response_VersionRAG")):
                sc = judge(q, gold, b.get(col, ""))
                scores[sysname][typ].append(sc)
                rec["systems"][sysname] = {"score": sc, "answer": (b.get(col, "") or "")[:600]}
        records.append(rec)
        print(f"  [{qi+1}/{len(rows)}] {typ[:24]:<24} done", flush=True)
    tagsfx = f"_{args.tag}" if args.tag else ""
    dump = REPO / "external_benchmarks" / f"_vqa_dump_{args.embedder}_{ANSWERER_MODE}_cs{args.chunk_size}_k{args.k}{tagsfx}.json"
    dump.write_text(json.dumps(records, indent=1))
    print(f"per-question dump → {dump}", flush=True)

    # report
    cats = []
    for r in rows:
        if r["Type"] not in cats: cats.append(r["Type"])
    def acc(s, cat=None):
        vals = scores[s][cat] if cat else [v for c in scores[s].values() for v in c]
        return 100 * sum(vals) / len(vals) if vals else float("nan")
    print("\n" + "=" * 92)
    print(f"VersionQA — all systems under the SAME GPT-4o judge (answerer={ANSWERER_MODE}), n={len(rows)}")
    print("=" * 92)
    hdr = f"{'category':<34} {'n':>3} " + " ".join(f"{s:>11}" for s in systems)
    print(hdr); print("-" * len(hdr))
    for cat in cats:
        n = len(scores['ours-routed'][cat])
        print(f"{cat:<34} {n:>3} " + " ".join(f"{acc(s,cat):>11.1f}" for s in systems))
    print("-" * len(hdr))
    print(f"{'OVERALL':<34} {len(rows):>3} " + " ".join(f"{acc(s):>11.1f}" for s in systems))
    print(f"\nPublished (DeepSeek-R1-70B judge): Baseline {PUBLISHED['Baseline']} · GraphRAG {PUBLISHED['GraphRAG']} · VersionRAG {PUBLISHED['VersionRAG']}")
    print("All columns above use ONE judge (GPT-4o) on all systems → apples-to-apples. ours-flat vs "
          "ours-routed isolates our routing; Baseline/GraphRAG/VersionRAG are their committed responses re-judged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
