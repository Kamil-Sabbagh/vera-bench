"""TAPIR on Russian СП (Свод правил) — Streamlit explorer.

A graph-explorer + querying app over the construction-standards corpus loaded
into Neo4j by `src/ingestion/sp_graph_loader.py`. Three tabs:

  1. Graph Explorer  — pyvis network of Norms / Components / Actions with
                        depth filter, document multiselect, action toggle.
  2. TAPIR Query     — preset structural queries mirroring the 12 task types
                        TLR-Bench v2 measures, plus a free-form question box
                        that runs the LLM articulator over retrieved nodes.
  3. Document Inspector — pick a doc, see its hierarchy tree, its cross-refs,
                          and (for Izm files) its Action list.

Run::

    streamlit run app_construction.py --server.port 8502

Prereqs:
  - Neo4j on bolt://localhost:7688 (see docker/neo4j-construction/)
  - Corpus loaded:
        python -c "from src.ingestion.sp_graph_loader import load_sp_corpus; \\
                   load_sp_corpus('Construction_Documents/ocr')"
  - (Optional) LLM endpoint configured in LLMs/secrets.yaml — the app
    degrades gracefully when the endpoint is unreachable: structural answers
    still render, the LLM-articulation panel just shows a warning.
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
import tempfile
from pathlib import Path
from typing import Any, Optional

import streamlit as st

# Ensure src.* is importable
sys.path.insert(0, str(Path(__file__).parent))

# Load .env so NEO4J_PASSWORD / LLM_* set by the user take effect (Streamlit
# does not auto-load it). Best-effort: env vars set in the shell still work.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except Exception:
    pass

# ── Page config (first Streamlit call) ──────────────────────────────────────
st.set_page_config(
    page_title="TAPIR — СП Explorer",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# Connection (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def _driver():
    from neo4j import GraphDatabase
    import os
    # Credentials come from the environment (.env / shell). The fallbacks are a
    # convenience for local single-user dev only — set NEO4J_PASSWORD in your .env
    # for any shared or non-localhost deployment. See .env.example / README.
    return GraphDatabase.driver(
        os.environ.get("NEO4J_URI", "bolt://localhost:7688"),
        auth=(os.environ.get("NEO4J_USER", "neo4j"),
              os.environ.get("NEO4J_PASSWORD", "construction123")),
    )


def _run(cypher: str, **params) -> list[dict]:
    """Execute a Cypher query, return list of dicts. Reads only."""
    with _driver().session() as s:
        return [dict(r) for r in s.run(cypher, **params)]


@st.cache_data(ttl=300)
def graph_stats() -> dict:
    counts = {}
    for label in ("Norm", "Component", "CTV", "TextUnit", "Action"):
        r = _run(f"MATCH (n:{label}) RETURN count(n) AS c")
        counts[label] = r[0]["c"]
    counts["external_norms"] = _run(
        "MATCH (n:Norm) WHERE n.external = true RETURN count(n) AS c"
    )[0]["c"]
    counts["corpus_norms"] = counts["Norm"] - counts["external_norms"]
    return counts


@st.cache_data(ttl=300)
def list_norms(include_external: bool = False) -> list[dict]:
    where = "" if include_external else "WHERE NOT coalesce(n.external, false)"
    return _run(f"""
        MATCH (n:Norm) {where}
        OPTIONAL MATCH (n)-[:HAS_COMPONENT]->(c:Component)
        OPTIONAL MATCH (n)-[:HAS_ACTION]->(a:Action)
        RETURN n.norm_id AS norm_id,
               n.official_id AS official_id,
               n.title AS title,
               n.approval_date AS approval_date,
               n.supersedes_id AS supersedes,
               n.is_izm AS is_izm,
               n.izm_number AS izm_number,
               n.izm_targets AS izm_targets,
               count(DISTINCT c) AS n_components,
               count(DISTINCT a) AS n_actions
        ORDER BY n.is_izm, n.official_id
    """)


def llm_status() -> tuple[bool, str]:
    """Probe the LLM endpoint quickly. Returns (reachable, message)."""
    try:
        import yaml
        import socket
        from urllib.parse import urlparse
        cfg = yaml.safe_load(open("LLMs/secrets.yaml")).get("qwen_8b", {})
        url = cfg.get("model_url", "")
        if not url:
            return False, "no LLMs/secrets.yaml qwen_8b.model_url"
        p = urlparse(url)
        host = p.hostname or "localhost"
        port = p.port or (443 if p.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=2):
            return True, f"{host}:{port}"
    except Exception as e:  # noqa: BLE001
        return False, f"unreachable ({e.__class__.__name__})"


def call_articulator(prompt: str, system: str = "", *, model_key: str = "qwen_8b",
                      max_tokens: int = 600, enable_thinking: bool = False) -> tuple[bool, str]:
    """Call the LLM endpoint with graceful fallback.

    Returns (success, text). On failure returns (False, error message).
    """
    try:
        from src.llm_client import call_llm
        out = call_llm(
            prompt,
            system_prompt=system,
            max_tokens=max_tokens,
            temperature=0.0,
            model_key=model_key,
            enable_thinking=enable_thinking,
        )
        return True, out
    except Exception as e:  # noqa: BLE001
        return False, f"LLM call failed: {e}"


# Translation system prompt — used for both Russian→English and English→Russian.
# We are extremely explicit about NOT transliterating document codes because
# the LLM has a strong bias to do exactly that. The "пункт"/"раздел" Russian
# words also stay verbatim so the user can cross-reference the source clauses
# in the original Russian standards.
_TRANSLATE_SYSTEM = (
    "You are a precise technical translator specialising in Russian "
    "construction standards (Свод правил / СП).\n\n"
    "ABSOLUTE RULES (must follow exactly):\n"
    "(1) Document codes stay verbatim in Cyrillic. Never write 'SP' for "
    "'СП'. Never write 'SNiP' for 'СНиП'. Never write 'GOST' for 'ГОСТ'. "
    "If you see 'СП 54.13330.2022' in the source, write 'СП 54.13330.2022' "
    "in the translation — character-identical.\n"
    "(2) The Russian clause-type words 'пункт', 'подпункт', 'раздел', "
    "'подраздел', 'приложение' stay in Cyrillic verbatim. Never write "
    "'paragraph' for 'пункт', never 'section' for 'раздел'. The phrase "
    "'пункт 7.20' must appear in the output exactly as 'пункт 7.20'.\n"
    "(3) Citation tokens like '[СП 54.13330.2022 · пункт 7.20]' are "
    "byte-identical between source and target. The '·' separator and "
    "every character inside the brackets stays unchanged.\n"
    "(4) Translate the surrounding prose. Translate technical terms "
    "('звукоизоляция' → 'sound insulation'). But document references "
    "remain in their original Cyrillic form.\n"
    "(5) Preserve Markdown formatting (bullets, bold, headings).\n"
    "(6) Output ONLY the translation. No preface, no 'here is the "
    "translation', no commentary.\n\n"
    "EXAMPLES:\n"
    "Source: 'Согласно пункту 7.20 СП 54.13330.2022, стиральные машины...'\n"
    "Correct: 'According to пункт 7.20 of СП 54.13330.2022, washing "
    "machines...'\n"
    "WRONG: 'According to paragraph 7.20 of SP 54.13330.2022, ...'\n\n"
    "Source: '[СП 54.13330.2022 · пункт 5.11]'\n"
    "Correct: '[СП 54.13330.2022 · пункт 5.11]'\n"
    "WRONG: '[SP 54.13330.2022 · paragraph 5.11]'\n"
)


@st.cache_data(ttl=3600, show_spinner=False)
def translate_text(text: str, *, target: str = "en") -> tuple[bool, str]:
    """LLM-driven translation, cached so the same text isn't re-translated.

    Args:
        text: source string (Russian or English).
        target: 'en' for English output (default), 'ru' for Russian output.

    Returns (ok, translation). On LLM failure returns (False, error).
    """
    if not text or not text.strip():
        return True, ""
    direction = (
        "Translate the following text from Russian to English."
        if target == "en" else
        "Переведите следующий текст с английского на русский."
    )
    prompt = f"{direction}\n\n---\n{text}"
    # Allow slightly more tokens than the source to accommodate language expansion.
    max_tokens = max(400, min(2000, int(len(text) * 1.5)))
    return call_articulator(
        prompt,
        system=_TRANSLATE_SYSTEM,
        max_tokens=max_tokens,
        model_key="qwen_8b",
        enable_thinking=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Graph viz (pyvis)
# ─────────────────────────────────────────────────────────────────────────────

_NODE_COLORS = {
    "Norm": "#1E88E5",          # blue — document root
    "Razdel": "#43A047",         # green — level 1
    "Podrazdel": "#7CB342",      # lighter green — level 2
    "Punkt": "#C0CA33",          # yellow-green — level 3
    "Podpunkt": "#FDD835",       # yellow — level 4
    "Prilozhenie": "#8E24AA",    # purple — appendix
    "Action": "#E53935",         # red — amendment
    "External": "#9E9E9E",       # grey — phantom external Norm
}


def _color_for_component(level: int, is_appendix: bool) -> str:
    if is_appendix:
        return _NODE_COLORS["Prilozhenie"]
    return {1: _NODE_COLORS["Razdel"],
            2: _NODE_COLORS["Podrazdel"],
            3: _NODE_COLORS["Punkt"]}.get(level, _NODE_COLORS["Podpunkt"])


def build_interactive_graph_html(
    selected_norm_ids: list[str],
    *,
    show_actions: bool = True,
    show_cross_doc_refs: bool = True,
    show_versions: bool = True,
) -> tuple[str, dict]:
    """Click-to-expand graph.

    Initial render: each selected Norm + ONLY its level-1 раздел children
    (a tiny seed graph). Every node ships with two adjacency lists
    embedded in the HTML:

        CHILDREN[id]  → [{node-spec}, …]    components/actions/CTV-pairs
                                              that should appear when the
                                              user clicks this node
        EDGES_OF[id]  → [{edge-spec}, …]    edges to add alongside

    A small JS handler listens for click events on the vis.js network and
    toggles each node's children — add on first click, remove on second.

    Returns (html, stats). Stats describe the seed graph (initial-render
    counts); the user grows the graph by clicking.
    """
    from pyvis.network import Network
    net = Network(
        height="700px",
        width="100%",
        bgcolor="#FAFAFA",
        font_color="#212121",
        directed=True,
        cdn_resources="remote",
        layout=True,
    )
    net.set_options("""
    {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "UD",
          "sortMethod": "directed",
          "nodeSpacing": 180,
          "levelSeparation": 140,
          "treeSpacing": 220,
          "blockShifting": true,
          "edgeMinimization": true,
          "parentCentralization": true
        }
      },
      "physics": { "enabled": false },
      "edges": {
        "smooth": false,
        "arrows": { "to": { "enabled": true, "scaleFactor": 0.5 } }
      },
      "nodes": { "shape": "dot", "scaling": { "min": 8, "max": 24 } },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "tooltipDelay": 100,
        "hideEdgesOnDrag": true
      }
    }
    """)

    # ── Helpers to build node/edge specs that can be injected via JS ──

    def _comp_spec(c: dict) -> dict:
        cid = c["cid"]
        title = (c.get("title") or "")[:120]
        level = c.get("level", 4)
        is_appx = c.get("is_appendix", False)
        return {
            "id": cid,
            "label": (c.get("local_id") or cid[-12:]) + " ⊕",
            "title": f"{c.get('local_id')}: {title}\n(level {level}, page {c.get('page') or '?'})\n[click to expand children]",
            "color": _color_for_component(level, is_appx),
            "size": 10 + max(0, 6 - level) * 2,
            "shape": "dot",
        }

    def _action_spec(a: dict) -> dict:
        resolved = a.get("resolved", False)
        via_super = a.get("via_super", False)
        color = ("#FFEBEE" if not resolved
                  else "#FFB300" if via_super
                  else _NODE_COLORS["Action"])
        desc = (a.get("desc") or "")[:300]
        # Make the tooltip self-explanatory — answer "what does this mean?"
        # without the user needing to switch tabs.
        tooltip_lines = [
            f"Op: {a.get('op','?')}",
            f"Targets: пункт {a.get('target_lid', '?')} (in the source Izm's amended document)",
        ]
        if a.get("lands_in_norm") and a.get("lands_in_clause"):
            tooltip_lines.append(
                f"Lands in: {a['lands_in_norm']} · пункт {a['lands_in_clause']}"
                + (" (best-effort link via supersedes)" if via_super else "")
            )
        else:
            tooltip_lines.append(
                "Lands in: (no resolvable target — original base edition not in corpus)"
            )
        if desc:
            tooltip_lines.append("")
            tooltip_lines.append(desc[:200])
        return {
            "id": a["aid"],
            "label": f"Izm: {a['op']}\n→ {(a.get('target') or '?')[:25]}",
            "title": "\n".join(tooltip_lines),
            "color": color,
            "shape": "diamond",
            "size": 12,
        }

    def _ctv_specs_for_versioned(v: dict) -> tuple[list[dict], list[dict]]:
        """For an amended component → return (node-specs, edge-specs) for v1+v2."""
        nodes = [
            {
                "id": v["v1_id"],
                "label": f"v1\n(до {v['v1_end']})",
                "title": f"CTV v1 (superseded {v['v1_end']})",
                "color": "#BDBDBD", "shape": "dot", "size": 8,
            },
            {
                "id": v["v2_id"],
                "label": f"v2\n({v['v2_start']})",
                "title": f"CTV v2 (active from {v['v2_start']}, change_type={v.get('ctype')})",
                "color": "#66BB6A", "shape": "dot", "size": 10,
            },
        ]
        edges = [
            {"from": v["cid"], "to": v["v1_id"],
             "color": "#9E9E9E", "width": 1, "dashes": True,
             "title": "HAS_VERSION (superseded)"},
            {"from": v["cid"], "to": v["v2_id"],
             "color": "#43A047", "width": 2, "title": "HAS_VERSION (active)"},
            {"from": v["v2_id"], "to": v["v1_id"],
             "color": "#7B1FA2", "width": 2, "title": "SUPERSEDES"},
        ]
        return nodes, edges

    # ── 1) Seed nodes: Norms + their immediate level-1 children ──

    seed_nodes: list[dict] = []
    seed_edges: list[dict] = []
    children_of: dict[str, list[dict]] = {}     # id → list[node-spec]
    edges_of: dict[str, list[dict]] = {}        # id → list[edge-spec]

    for nid in selected_norm_ids:
        r = _run("MATCH (n:Norm {norm_id: $nid}) RETURN n", nid=nid)
        if not r:
            continue
        n = r[0]["n"]
        is_izm = n.get("is_izm", False)
        seed_nodes.append({
            "id": nid,
            "label": ("Izm " + str(n.get("izm_number"))) if is_izm
                      else (n.get("official_id") or nid),
            "title": (n.get("title") or "")[:200] + "\n[click to expand]",
            "color": "#FF9800" if is_izm else _NODE_COLORS["Norm"],
            "size": 28,
            "shape": "box",
        })

        # Immediate level-1 children that this Norm has
        comps_lvl1 = _run(
            """
            MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
            WHERE c.level = 1
            RETURN c.component_id AS cid, c.local_id AS local_id,
                   c.title AS title, c.level AS level,
                   c.is_appendix AS is_appendix, c.page AS page,
                   exists((c)-[:HAS_CHILD]->(:Component)) AS has_kids
            ORDER BY c.local_id
            """,
            nid=nid,
        )
        # Make them children of this Norm (lazy: not in seed yet)
        kid_specs: list[dict] = []
        kid_edges: list[dict] = []
        for c in comps_lvl1:
            spec = _comp_spec(c)
            # If this component itself has no children, drop the ⊕ marker
            if not c["has_kids"]:
                spec["label"] = (c.get("local_id") or spec["id"][-12:])
                spec["title"] = spec["title"].replace("[click to expand children]", "[leaf]")
            kid_specs.append(spec)
            kid_edges.append({
                "from": nid, "to": c["cid"],
                "color": "#BDBDBD", "width": 1, "dashes": True,
            })
        children_of[nid] = kid_specs
        edges_of[nid] = kid_edges

        # Also: this Norm's actions (Izm files) are "children" of the Norm too,
        # surfaced on first click.
        if show_actions:
            actions = _run(
                """
                MATCH (n:Norm {norm_id: $nid})-[:HAS_ACTION]->(a:Action)
                OPTIONAL MATCH (a)-[:RESULTED_IN]->(:CTV)<-[:HAS_VERSION]-(c2:Component)
                                <-[:HAS_COMPONENT]-(target_norm:Norm)
                RETURN a.action_id AS aid, a.op_type AS op,
                       a.target_clause AS target,
                       a.target_local_id AS target_lid,
                       a.target_resolved AS resolved,
                       a.linked_via_supersedes AS via_super,
                       a.description AS desc,
                       c2.component_id AS target_cid,
                       c2.local_id AS lands_in_clause,
                       target_norm.official_id AS lands_in_norm
                ORDER BY a.target_resolved DESC, a.target_clause
                """,
                nid=nid,
            )
            for a in actions:
                children_of.setdefault(nid, []).append(_action_spec(a))
                edges_of.setdefault(nid, []).append({
                    "from": nid, "to": a["aid"],
                    "color": "#E53935", "dashes": True, "width": 1,
                    "title": "HAS_ACTION",
                })
                # Action also points at its target Component (if resolved)
                if a.get("target_cid"):
                    edges_of[nid].append({
                        "from": a["aid"], "to": a["target_cid"],
                        "color": "#FB8C00", "width": 2,
                        "title": "RESULTED_IN",
                    })

    # ── 2) For every Component in the graph (lazy-loaded or seed-rendered),
    # pre-compute its children + version chain so JS can reveal them on click.
    all_components = _run(
        """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
        WHERE n.norm_id IN $nids
        RETURN c.component_id AS cid
        """,
        nids=selected_norm_ids,
    )
    comp_ids = [c["cid"] for c in all_components]
    if comp_ids:
        child_rows = _run(
            """
            MATCH (p:Component)-[:HAS_CHILD]->(c:Component)
            WHERE p.component_id IN $cids
            RETURN p.component_id AS p,
                   c.component_id AS cid, c.local_id AS local_id,
                   c.title AS title, c.level AS level,
                   c.is_appendix AS is_appendix, c.page AS page,
                   exists((c)-[:HAS_CHILD]->(:Component)) AS has_kids
            ORDER BY c.local_id
            """,
            cids=comp_ids,
        )
        for r in child_rows:
            spec = _comp_spec(r)
            if not r["has_kids"]:
                spec["label"] = (r.get("local_id") or spec["id"][-12:])
                spec["title"] = spec["title"].replace("[click to expand children]", "[leaf]")
            children_of.setdefault(r["p"], []).append(spec)
            edges_of.setdefault(r["p"], []).append({
                "from": r["p"], "to": r["cid"],
                "color": "#757575", "width": 2,
            })

        # Version chains for amended components
        if show_versions:
            ver_rows = _run(
                """
                MATCH (c:Component)-[:HAS_VERSION]->(v2:CTV {is_active: true})
                      -[:SUPERSEDES]->(v1:CTV)
                WHERE c.component_id IN $cids
                RETURN c.component_id AS cid,
                       v1.ctv_id AS v1_id, v1.date_end AS v1_end,
                       v2.ctv_id AS v2_id, v2.date_start AS v2_start,
                       v2.change_type AS ctype
                """,
                cids=comp_ids,
            )
            for v in ver_rows:
                ns, es = _ctv_specs_for_versioned(v)
                children_of.setdefault(v["cid"], []).extend(ns)
                edges_of.setdefault(v["cid"], []).extend(es)

    # ── 3) Cross-doc REFERENCES between visible Norms (in seed graph) ──
    if show_cross_doc_refs and selected_norm_ids:
        ref_edges = _run(
            """
            MATCH (a:Norm)-[r:REFERENCES]->(b:Norm)
            WHERE a.norm_id IN $nids AND b.norm_id IN $nids
            RETURN a.norm_id AS a, b.norm_id AS b
            """,
            nids=selected_norm_ids,
        )
        for e in ref_edges:
            seed_edges.append({
                "from": e["a"], "to": e["b"],
                "color": "#1976D2", "width": 2, "title": "REFERENCES",
            })

    # ── 4) Compile to JSON for the JS layer ──

    import json as _json
    children_js = _json.dumps(children_of, ensure_ascii=False)
    edges_js = _json.dumps(edges_of, ensure_ascii=False)

    # ── 5) Render the seed via pyvis, then post-process the HTML to inject
    # our adjacency maps + click handler.
    for s in seed_nodes:
        nid = s.pop("id")
        net.add_node(nid, **s)
        # Restore the spec for the JS map (we mutated s when popping the id;
        # but seed nodes aren't referenced from CHILDREN/EDGES_OF, so this is
        # fine — they're already on the graph as starting points).
        s["id"] = nid
    for e in seed_edges:
        net.add_edge(
            e["from"], e["to"],
            **{k: v for k, v in e.items() if k not in ("from", "to")},
        )

    tmpfile = Path(tempfile.gettempdir()) / "sp_graph_interactive.html"
    net.save_graph(str(tmpfile))
    html = tmpfile.read_text(encoding="utf-8")

    # JS to inject: maps of children + an on('click') handler that toggles them.
    expand_js = f"""
    <script type="text/javascript">
    (function() {{
      // Wait for vis.js to be initialized
      function whenReady(cb) {{
        if (typeof network !== 'undefined' && typeof nodes !== 'undefined') {{
          cb();
        }} else {{
          setTimeout(function() {{ whenReady(cb); }}, 60);
        }}
      }}
      whenReady(function() {{
        const CHILDREN = {children_js};
        const EDGES_OF = {edges_js};
        const expanded = new Set();          // node-ids currently expanded
        const childrenOnGraph = new Map();   // node-id → [child-ids it added]

        function expandNode(parentId) {{
          if (expanded.has(parentId)) return;
          const kids = CHILDREN[parentId] || [];
          const myEdges = EDGES_OF[parentId] || [];
          if (kids.length === 0 && myEdges.length === 0) return;
          expanded.add(parentId);
          const addedKidIds = [];
          for (const spec of kids) {{
            // Only add if not already on graph (a node may be a descendant of
            // multiple parents in rare cases; treat as multi-parent reference)
            if (!nodes.get(spec.id)) {{
              nodes.add(spec);
              addedKidIds.push(spec.id);
            }}
          }}
          for (const ed of myEdges) {{
            // Only add the edge if both endpoints are on the graph
            if (nodes.get(ed.from) && nodes.get(ed.to)) {{
              try {{
                edges.add(Object.assign({{}},
                  ed,
                  {{ id: ed.from + '__' + ed.to + '__' + Math.random().toString(36).slice(2,6) }}
                ));
              }} catch (e) {{ /* duplicate-id; ignore */ }}
            }}
          }}
          childrenOnGraph.set(parentId, addedKidIds);
          // Update the parent's label to a "⊖" marker so users see it's open
          const cur = nodes.get(parentId);
          if (cur && cur.label && cur.label.endsWith(' ⊕')) {{
            nodes.update({{ id: parentId, label: cur.label.replace(/ ⊕$/, ' ⊖') }});
          }}
        }}

        function collapseNode(parentId) {{
          if (!expanded.has(parentId)) return;
          const kidIds = childrenOnGraph.get(parentId) || [];
          // Recursively collapse any expanded descendants first
          for (const kid of kidIds) {{
            if (expanded.has(kid)) collapseNode(kid);
            // Remove the kid + all incident edges
            try {{
              const incident = network.getConnectedEdges(kid);
              edges.remove(incident);
              nodes.remove(kid);
            }} catch (e) {{ /* node already gone — fine */ }}
          }}
          childrenOnGraph.delete(parentId);
          expanded.delete(parentId);
          const cur = nodes.get(parentId);
          if (cur && cur.label && cur.label.endsWith(' ⊖')) {{
            nodes.update({{ id: parentId, label: cur.label.replace(/ ⊖$/, ' ⊕') }});
          }}
        }}

        network.on('click', function(params) {{
          if (params.nodes.length === 0) return;
          const id = params.nodes[0];
          if (expanded.has(id)) {{
            collapseNode(id);
          }} else {{
            expandNode(id);
          }}
        }});

        // Auto-expand the seed: click each Norm once so the level-1 раздел
        // children are visible from the start.
        const seedNorms = nodes.getIds().filter(function(nid) {{
          // crude: Norms have shape 'box' in our seed (set above)
          const n = nodes.get(nid);
          return n && n.shape === 'box';
        }});
        for (const nid of seedNorms) {{
          expandNode(nid);
        }}
      }});
    }})();
    </script>
    """
    # Inject right before </body>
    html = html.replace("</body>", expand_js + "\n</body>")

    stats = {
        "rendered_seed_nodes": len(seed_nodes),
        "expandable_total_nodes": sum(len(v) for v in children_of.values()),
        "selected_norms": len(selected_norm_ids),
        "interactive": True,
    }
    return html, stats


def build_graph_html(
    selected_norm_ids: list[str],
    *,
    max_depth: int = 3,
    show_actions: bool = True,
    show_cross_doc_refs: bool = True,
    show_external_targets: bool = False,
    show_versions: bool = True,
    node_cap: int = 200,
    highlight_node_ids: Optional[set] = None,
) -> tuple[str, dict]:
    """Build a pyvis HTML graph for the selected Norms with given depth.

    Returns (html, stats) where stats describes how many nodes/edges of each
    type were rendered and whether any were truncated by the node cap.

    Heavy-page mitigations:
      - `node_cap` truncates the result so the browser doesn't freeze.
        Default 200 — works smoothly; 500 still tolerable; >1000 freezes.
      - Components are added in priority order (level 1 first, then 2, ...),
        so when the cap is hit you keep the most important nodes.
      - Physics stabilises for a finite number of steps then disables — no
        infinite re-balancing on hover.
    """
    from pyvis.network import Network
    net = Network(
        height="700px",
        width="100%",
        bgcolor="#FAFAFA",
        font_color="#212121",
        directed=True,
        cdn_resources="remote",
        layout=True,  # enables hierarchical layout we configure below
    )
    # Hierarchical top-to-bottom layout, with physics disabled after initial
    # stabilization so the browser doesn't keep simulating forever.
    net.set_options("""
    {
      "layout": {
        "hierarchical": {
          "enabled": true,
          "direction": "UD",
          "sortMethod": "directed",
          "nodeSpacing": 180,
          "levelSeparation": 140,
          "treeSpacing": 220,
          "blockShifting": true,
          "edgeMinimization": true,
          "parentCentralization": true
        }
      },
      "physics": {
        "enabled": false
      },
      "edges": {
        "smooth": false,
        "arrows": { "to": { "enabled": true, "scaleFactor": 0.5 } }
      },
      "nodes": { "shape": "dot", "scaling": { "min": 8, "max": 24 } },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "tooltipDelay": 100,
        "hideEdgesOnDrag": true
      }
    }
    """)
    highlight_node_ids = highlight_node_ids or set()
    # Track all node-ids we've added (so we never emit an edge to a node that
    # was skipped due to the cap).
    added: set[str] = set()
    truncated = False

    def _add_node(nid_: str, **kw) -> bool:
        nonlocal truncated
        if nid_ in added:
            return True
        if len(added) >= node_cap:
            truncated = True
            return False
        net.add_node(nid_, **kw)
        added.add(nid_)
        return True

    def _add_edge(src: str, dst: str, **kw) -> None:
        # Only emit the edge if BOTH endpoints exist in the rendered graph.
        if src in added and dst in added:
            net.add_edge(src, dst, **kw)

    # 1) Add selected Norm nodes
    for nid in selected_norm_ids:
        r = _run("MATCH (n:Norm {norm_id: $nid}) RETURN n", nid=nid)
        if not r:
            continue
        n = r[0]["n"]
        label = n.get("official_id") or n["norm_id"]
        is_izm = n.get("is_izm", False)
        col = "#FF9800" if is_izm else _NODE_COLORS["Norm"]
        _add_node(
            nid,
            label=("Izm " + str(n.get("izm_number"))) if is_izm else label,
            title=(n.get("title") or "")[:200],
            color=col,
            size=28,
            shape="box",
            borderWidth=4 if nid in highlight_node_ids else 1,
        )

    # 2) Add Components for each Norm, up to max_depth, level-by-level (so we
    #    add all level-1 nodes first, then level-2, etc., and the node-cap
    #    truncates the deepest levels first when budget is tight).
    for nid in selected_norm_ids:
        comps = _run(
            """
            MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
            WHERE c.level <= $maxd
            RETURN c.component_id AS cid, c.local_id AS lid,
                   c.title AS title, c.level AS level,
                   c.is_appendix AS appx, c.page AS page
            ORDER BY c.level, c.local_id
            """,
            nid=nid, maxd=max_depth,
        )
        for c in comps:
            cid = c["cid"]
            ok = _add_node(
                cid,
                label=c["lid"] or cid[-12:],
                title=f"{c['lid']}: {c['title'][:120]}\n(level {c['level']}, page {c.get('page') or '?'})",
                color=_color_for_component(c["level"], c.get("appx", False)),
                size=10 + max(0, 6 - c["level"]) * 2,
                borderWidth=4 if cid in highlight_node_ids else 1,
            )
            if not ok:
                continue
        # HAS_COMPONENT edges (Norm → top-level Component)
        for c in comps:
            _add_edge(nid, c["cid"], color="#BDBDBD", width=1, dashes=True)

    # 3) HAS_CHILD edges within selected Norms (only between added nodes)
    child_edges = _run(
        """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(p:Component)-[:HAS_CHILD]->(c:Component)
        WHERE n.norm_id IN $nids AND p.level <= $maxd AND c.level <= $maxd
        RETURN p.component_id AS p, c.component_id AS c
        """,
        nids=selected_norm_ids, maxd=max_depth,
    )
    for e in child_edges:
        _add_edge(e["p"], e["c"], color="#757575", width=2)

    # 4) Action nodes + the new-version chain when an Action created a v2.
    #    Prioritise resolved (connected) actions — they tell the temporal-
    #    versioning story we want users to see. Unresolved actions are
    #    visually noisy; we cap them more aggressively.
    if show_actions:
        actions = _run(
            """
            MATCH (n:Norm)-[:HAS_ACTION]->(a:Action)
            WHERE n.norm_id IN $nids
            OPTIONAL MATCH (a)-[:RESULTED_IN]->(v2:CTV)<-[:HAS_VERSION]-(c2:Component)
            RETURN a.action_id AS aid, a.op_type AS op, a.target_clause AS target,
                   a.target_resolved AS resolved, a.amendment_date AS d,
                   a.linked_via_supersedes AS via_super,
                   a.description AS desc, n.norm_id AS src,
                   c2.component_id AS target_cid,
                   c2.local_id AS target_local_id
            ORDER BY a.target_resolved DESC, a.target_clause
            """,
            nids=selected_norm_ids,
        )
        for a in actions:
            aid = a["aid"]
            tt = (a["target"] or "?")
            via_super = a.get("via_super", False)
            resolved = a.get("resolved", False)
            color = (
                "#FFEBEE" if not resolved
                else "#FFB300" if via_super
                else _NODE_COLORS["Action"]
            )
            ok = _add_node(
                aid,
                label=f"Izm: {a['op']}\n→ {tt[:25]}",
                title=(a.get("desc") or "")[:300]
                      + ("\n[linked via supersedes]" if via_super else ""),
                color=color,
                shape="diamond",
                size=12,
                borderWidth=4 if aid in highlight_node_ids else (1 if resolved else 2),
            )
            if not ok:
                continue
            # Edge from source Izm Norm
            _add_edge(a["src"], aid, color="#E53935", dashes=True, width=1,
                       title="HAS_ACTION")
            # Edge from Action to the target Component (the visual link)
            if a["target_cid"]:
                _add_edge(aid, a["target_cid"], color="#FB8C00", width=2,
                           dashes=False, title="RESULTED_IN (amendment target)")

    # 5) Two-version chains — show v1 (terminated) + v2 (active) for any
    # Component that has been amended. Each pair adds 2 nodes + 3 edges, so
    # we render these only when show_versions is True AND the parent
    # Component is already in the graph (no point showing CTVs without their
    # owning clause).
    if show_versions:
        versioned = _run(
            """
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
                  -[:HAS_VERSION]->(v2:CTV {is_active: true})
                  -[:SUPERSEDES]->(v1:CTV)
            WHERE n.norm_id IN $nids AND c.level <= $maxd
            RETURN c.component_id AS cid,
                   v1.ctv_id AS v1_id, v1.date_end AS v1_end,
                   v2.ctv_id AS v2_id, v2.date_start AS v2_start,
                   v2.change_type AS ctype
            """,
            nids=selected_norm_ids, maxd=max_depth,
        )
        for v in versioned:
            if v["cid"] not in added:
                # Parent Component wasn't rendered (truncated by cap or out
                # of depth) — skip the CTV pair too.
                continue
            _add_node(
                v["v1_id"],
                label=f"v1\n(до {v['v1_end']})",
                title=f"CTV v1 (superseded {v['v1_end']})",
                color="#BDBDBD",
                shape="dot",
                size=8,
            )
            _add_node(
                v["v2_id"],
                label=f"v2\n({v['v2_start']})",
                title=f"CTV v2 (active from {v['v2_start']}, change_type={v.get('ctype')})",
                color="#66BB6A",
                shape="dot",
                size=10,
            )
            _add_edge(v["cid"], v["v1_id"], color="#9E9E9E", width=1, dashes=True,
                       title="HAS_VERSION (superseded)")
            _add_edge(v["cid"], v["v2_id"], color="#43A047", width=2,
                       title="HAS_VERSION (active)")
            _add_edge(v["v2_id"], v["v1_id"], color="#7B1FA2", width=2,
                       title="SUPERSEDES")

    # 6) Cross-doc REFERENCES (only between selected, OR to externals if toggled)
    if show_cross_doc_refs:
        ref_edges = _run(
            """
            MATCH (a:Norm)-[r:REFERENCES]->(b:Norm)
            WHERE a.norm_id IN $nids
              AND (b.norm_id IN $nids OR $show_ext)
            RETURN a.norm_id AS a, b.norm_id AS b,
                   b.external AS b_ext, b.official_id AS b_offi
            """,
            nids=selected_norm_ids, show_ext=show_external_targets,
        )
        for e in ref_edges:
            bid = e["b"]
            if e.get("b_ext") and bid not in selected_norm_ids:
                _add_node(
                    bid,
                    label=e["b_offi"] or bid,
                    title="external reference",
                    color=_NODE_COLORS["External"],
                    shape="box",
                    size=16,
                )
            _add_edge(e["a"], bid, color="#1976D2", width=2,
                       dashes=False, title="REFERENCES")

    # Write to a tempfile
    tmpfile = Path(tempfile.gettempdir()) / "sp_graph.html"
    net.save_graph(str(tmpfile))

    stats = {
        "rendered_nodes": len(added),
        "node_cap": node_cap,
        "truncated": truncated,
        "selected_norms": len(selected_norm_ids),
        "max_depth": max_depth,
    }
    return tmpfile.read_text(encoding="utf-8"), stats


# ─────────────────────────────────────────────────────────────────────────────
# TAPIR-style task handlers (Cypher templates)
# ─────────────────────────────────────────────────────────────────────────────

class TapirTask:
    """A preset TAPIR query mapped to TLR-Bench v2 task taxonomy."""

    def __init__(self, key, label, description, sample_input, run_fn):
        self.key = key
        self.label = label
        self.description = description
        self.sample_input = sample_input
        self.run_fn = run_fn


def _t_amendment_attribution(norm_id: str, clause: str) -> dict:
    """Which amendments (Izm) modified clause X in norm Y?"""
    actions = _run(
        """
        MATCH (a:Action)
        WHERE (a.target_clause CONTAINS $clause
               OR a.target_component_id ENDS WITH $clause_norm)
          AND a.source_norm_id <> $nid
        OPTIONAL MATCH (src:Norm {norm_id: a.source_norm_id})
        RETURN a.action_id AS id, a.op_type AS op,
               a.target_clause AS target,
               a.amendment_number AS izm,
               a.amendment_date AS date,
               a.description AS desc,
               a.new_text AS new_text,
               a.target_resolved AS resolved,
               src.norm_id AS source_norm
        ORDER BY a.amendment_date
        """,
        nid=norm_id, clause=clause, clause_norm=clause.replace(".", "_"),
    )
    return {"task": "amendment_attribution",
            "query": {"norm_id": norm_id, "clause": clause},
            "rows": actions}


def _t_point_in_time(norm_id: str, date_iso: str) -> dict:
    """What did this Norm say on this date? (returns all active components on that date)"""
    comps = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
              -[:HAS_VERSION]->(v:CTV)
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE v.date_start <= $date
          AND (v.date_end IS NULL OR v.date_end > $date)
        RETURN c.component_id AS cid, c.local_id AS local_id,
               c.title AS title, c.level AS level,
               v.version_number AS version,
               left(t.full_text, 280) AS preview, t.length AS tlen
        ORDER BY c.level, c.local_id
        LIMIT 30
        """,
        nid=norm_id, date=date_iso,
    )
    return {"task": "point_in_time",
            "query": {"norm_id": norm_id, "date": date_iso},
            "rows": comps}


def _t_content_retrieval(norm_id: str, clause: str) -> dict:
    """Pull active text of a specific clause."""
    rows = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
              -[:HAS_VERSION]->(v:CTV)
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE c.local_id = $clause
        RETURN c.component_id AS cid, c.local_id AS local_id,
               c.title AS title, t.full_text AS text
        """,
        nid=norm_id, clause=clause,
    )
    return {"task": "content_retrieval",
            "query": {"norm_id": norm_id, "clause": clause},
            "rows": rows}


def _t_hierarchical_impact(norm_id: str, clause: str) -> dict:
    """If clause X is modified, which ancestor sections are affected?"""
    rows = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $clause})
        MATCH path = (anc:Component)-[:HAS_CHILD*0..]->(c)
        RETURN DISTINCT anc.local_id AS local_id, anc.title AS title, anc.level AS level
        ORDER BY anc.level
        """,
        nid=norm_id, clause=clause,
    )
    return {"task": "hierarchical_impact",
            "query": {"norm_id": norm_id, "clause": clause},
            "rows": rows}


def _t_hierarchical_cascade(norm_id: str, ancestor_clause: str) -> dict:
    """All descendants of an ancestor clause (e.g. all sub-points of раздел 5)."""
    rows = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(anc:Component {local_id: $clause})
        OPTIONAL MATCH (anc)-[:HAS_CHILD*1..6]->(desc:Component)
        RETURN desc.local_id AS local_id, desc.title AS title, desc.level AS level
        ORDER BY desc.level, desc.local_id
        LIMIT 100
        """,
        nid=norm_id, clause=ancestor_clause,
    )
    return {"task": "hierarchical_cascade",
            "query": {"norm_id": norm_id, "ancestor": ancestor_clause},
            "rows": rows}


def _t_cross_references_in(norm_id: str) -> dict:
    """All cross-doc REFERENCES out of this Norm."""
    rows = _run(
        """
        MATCH (a:Norm {norm_id: $nid})-[r:REFERENCES]->(b:Norm)
        RETURN b.official_id AS target, b.norm_id AS target_id,
               b.external AS is_external, r.year AS year,
               r.has_amendments AS has_amendments, r.raw AS raw
        ORDER BY b.external, b.official_id
        """,
        nid=norm_id,
    )
    return {"task": "cross_references_out",
            "query": {"norm_id": norm_id},
            "rows": rows}


def _t_cross_references_to(norm_id: str) -> dict:
    """Inbound REFERENCES — which Norms cite this one."""
    rows = _run(
        """
        MATCH (a:Norm)-[r:REFERENCES]->(b:Norm {norm_id: $nid})
        RETURN a.official_id AS source, a.norm_id AS source_id,
               r.year AS year, r.raw AS raw
        ORDER BY a.official_id
        """,
        nid=norm_id,
    )
    return {"task": "cross_references_in",
            "query": {"norm_id": norm_id},
            "rows": rows}


def _t_version_change(target_norm_id: str) -> dict:
    """All ops across all Izm files that target this Norm — your 'version change log'."""
    rows = _run(
        """
        MATCH (izm:Norm)-[:HAS_ACTION]->(a:Action)
        WHERE izm.is_izm = true AND izm.izm_targets = $tgt
        RETURN izm.norm_id AS source_izm, izm.izm_number AS izm_n,
               izm.approval_date AS date,
               a.op_type AS op, a.target_clause AS clause,
               a.target_resolved AS resolved,
               left(a.new_text, 200) AS new_preview
        ORDER BY izm.izm_number, a.target_clause
        """,
        tgt=target_norm_id,
    )
    return {"task": "version_change",
            "query": {"target_norm_id": target_norm_id},
            "rows": rows}


def _t_negative_temporal(norm_id: str, clause: str) -> dict:
    """Does this Norm contain this clause? (negative-temporal test on the corpus)"""
    r = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $clause})
        RETURN count(c) AS count
        """,
        nid=norm_id, clause=clause,
    )
    return {"task": "negative_temporal",
            "query": {"norm_id": norm_id, "clause": clause},
            "rows": r,
            "answer": "EXISTS" if r[0]["count"] > 0 else "DOES_NOT_EXIST"}


TASKS = {
    "amendment_attribution": (
        "Amendment attribution",
        "Which Izm modified a specific clause?",
        _t_amendment_attribution,
    ),
    "point_in_time": (
        "Point-in-time retrieval",
        "What does this Norm contain (as of a given date)?",
        _t_point_in_time,
    ),
    "content_retrieval": (
        "Content retrieval",
        "Fetch the text of a specific clause.",
        _t_content_retrieval,
    ),
    "hierarchical_impact": (
        "Hierarchical impact",
        "Which ancestor sections contain this clause?",
        _t_hierarchical_impact,
    ),
    "hierarchical_cascade": (
        "Hierarchical cascade",
        "All sub-clauses under an ancestor clause.",
        _t_hierarchical_cascade,
    ),
    "cross_references_out": (
        "Cross-references out",
        "Which other documents does this one cite?",
        _t_cross_references_in,
    ),
    "cross_references_in": (
        "Cross-references in",
        "Which other documents cite this one?",
        _t_cross_references_to,
    ),
    "version_change": (
        "Version-change log",
        "All Izm operations targeting a specific Norm.",
        _t_version_change,
    ),
    "negative_temporal": (
        "Negative-temporal check",
        "Does this Norm contain this clause?",
        _t_negative_temporal,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    st.sidebar.title("🏗️ TAPIR — СП Explorer")

    # Connection probe
    try:
        s = graph_stats()
        st.sidebar.success(f"Neo4j: {s['corpus_norms']} corpus norms, "
                           f"{s['Component']} components, {s['Action']} actions")
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Neo4j connection failed: {e}")
        st.stop()

    # LLM probe
    reachable, msg = llm_status()
    if reachable:
        st.sidebar.success(f"LLM endpoint: ✓ {msg}")
    else:
        st.sidebar.warning(f"LLM endpoint: ✗ {msg}\n\n"
                           "Structural retrieval still works; the articulator "
                           "step will be skipped.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Documents")
    norms = list_norms(include_external=False)
    norm_options = {f"{n['official_id'] or n['norm_id']}"
                    f"{' (Изм ' + str(n['izm_number']) + ')' if n['is_izm'] else ''}"
                    f"  · {n['n_components']} comps / {n['n_actions']} ops": n["norm_id"]
                    for n in norms}
    default_keys = [k for k in norm_options
                    if "СП 54.13330.2022" in k or "Izm 1" in k or "Izm 2" in k or "Izm 3" in k]
    if not default_keys:
        default_keys = list(norm_options.keys())[:4]
    chosen = st.sidebar.multiselect(
        "Norms to show on graph",
        list(norm_options.keys()),
        default=default_keys,
    )
    selected_norm_ids = [norm_options[k] for k in chosen]

    st.sidebar.markdown("### Graph filters")
    graph_mode = st.sidebar.radio(
        "Graph mode",
        ["Interactive (click to expand)", "Flat (fixed depth)"],
        index=0,
        help=(
            "**Interactive**: each visible node has a ⊕ marker; click to expand "
            "its immediate children, click again to collapse. Starts with just "
            "the Norms + their level-1 разделs.\n\n"
            "**Flat**: classic depth slider — show everything at once down to "
            "the selected level."
        ),
    )
    if graph_mode == "Flat (fixed depth)":
        max_depth = st.sidebar.slider("Hierarchy depth", 1, 6, 2,
                                       help="Lower = lighter graph.")
        node_cap = st.sidebar.slider("Max nodes to render", 50, 600, 200, step=50)
    else:
        max_depth = 1   # not used by the interactive renderer
        node_cap = 9999

    show_versions = st.sidebar.checkbox(
        "Show v1/v2 CTV pairs (amended clauses)", value=True,
        help="For each amended Component, render its v1 (terminated) and v2 "
             "(active) CTV nodes with the SUPERSEDES edge between them.",
    )
    show_actions = st.sidebar.checkbox("Show Action (Izm) nodes", value=True)
    show_refs = st.sidebar.checkbox("Show cross-doc REFERENCES", value=True)
    show_ext = st.sidebar.checkbox("Include external Norms (ГОСТ/СНиП)", value=False,
                                    help="Phantom Norm nodes for refs to documents "
                                         "not in this corpus. (Flat mode only.)")

    return dict(
        selected_norm_ids=selected_norm_ids,
        norms=norms,
        graph_mode=graph_mode,
        max_depth=max_depth,
        node_cap=node_cap,
        show_versions=show_versions,
        show_actions=show_actions,
        show_refs=show_refs,
        show_ext=show_ext,
        llm_reachable=reachable,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Graph Explorer
# ─────────────────────────────────────────────────────────────────────────────

def render_graph_tab(ctx: dict) -> None:
    st.header("🕸️ Graph Explorer")
    st.caption("Each document is a Norm. Each Norm contains a hierarchy of Components "
               "(раздел → подраздел → пункт → подпункт). Izm (amendment) files contain "
               "Action nodes pointing at the clauses they modify.")

    if not ctx["selected_norm_ids"]:
        st.info("Pick at least one Norm from the sidebar.")
        return

    interactive = ctx.get("graph_mode", "").startswith("Interactive")

    with st.spinner("Building graph…"):
        if interactive:
            html, stats = build_interactive_graph_html(
                ctx["selected_norm_ids"],
                show_actions=ctx["show_actions"],
                show_cross_doc_refs=ctx["show_refs"],
                show_versions=ctx["show_versions"],
            )
        else:
            html, stats = build_graph_html(
                ctx["selected_norm_ids"],
                max_depth=ctx["max_depth"],
                show_actions=ctx["show_actions"],
                show_cross_doc_refs=ctx["show_refs"],
                show_external_targets=ctx["show_ext"],
                show_versions=ctx["show_versions"],
                node_cap=ctx["node_cap"],
            )

    # Render stats banner
    if interactive:
        cs = st.columns(3)
        cs[0].metric("Seed nodes", stats["rendered_seed_nodes"])
        cs[1].metric("Norms", stats["selected_norms"])
        cs[2].metric("Expandable nodes (lazy)", stats["expandable_total_nodes"])
        st.caption(
            "👉 **Click any node with a ⊕ marker to expand it. Click again to "
            "collapse.** Norms come pre-expanded showing their level-1 разделs. "
            "Drill all the way down to bullet level by clicking deeper."
        )
    else:
        cs = st.columns(4)
        cs[0].metric("Nodes rendered", stats["rendered_nodes"])
        cs[1].metric("Cap", stats["node_cap"])
        cs[2].metric("Depth", stats["max_depth"])
        cs[3].metric("Norms", stats["selected_norms"])
        if stats["truncated"]:
            st.warning(
                f"⚠️ Node cap of {stats['node_cap']} reached — deeper levels were "
                "truncated to keep the browser responsive. Lower the depth slider "
                "or raise the cap if you have a fast machine."
            )
    st.components.v1.html(html, height=750, scrolling=True)

    # Legend
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(f"<span style='color:{_NODE_COLORS['Norm']}'>■</span> Norm (corpus)",
                 unsafe_allow_html=True)
    c2.markdown(f"<span style='color:{_NODE_COLORS['Razdel']}'>■</span> Razdel / Podrazdel",
                 unsafe_allow_html=True)
    c3.markdown(f"<span style='color:{_NODE_COLORS['Punkt']}'>■</span> Punkt / Podpunkt",
                 unsafe_allow_html=True)
    c4.markdown(f"<span style='color:{_NODE_COLORS['Prilozhenie']}'>■</span> Prilozhenie",
                 unsafe_allow_html=True)
    c5.markdown(f"<span style='color:{_NODE_COLORS['Action']}'>◆</span> Izm Action",
                 unsafe_allow_html=True)
    c6.markdown(f"<span style='color:{_NODE_COLORS['External']}'>■</span> External Norm",
                 unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: TAPIR Query
# ─────────────────────────────────────────────────────────────────────────────

# Suggested questions are loaded from the corpus-grounded file generated by
# scripts/generate_sp_questions.py. If the file is missing we fall back to a
# tiny hand-written set so the app still works.
_QUESTIONS_PATH = Path(__file__).parent / "Construction_Documents" / "suggested_questions.json"
_FALLBACK_QUESTIONS = {
    "topical": [
        {"q": "Какие требования предъявляются к лестницам в жилых зданиях?", "source": "СП 54.13330.2022"},
        {"q": "Какие санитарно-эпидемиологические требования действуют для жилых зданий?", "source": "СП 54.13330.2022"},
    ],
    "syntactical": [
        {"q": "Какие документы ссылаются на СП 54.13330.2022?", "source": "СП 54.13330.2022"},
        {"q": "Что изменилось в пункте 4.2.6 после Изменения № 3?", "source": "Izm 3"},
    ],
}


@st.cache_data
def load_suggested_questions() -> dict:
    """Read corpus-grounded suggested questions from disk."""
    if _QUESTIONS_PATH.exists():
        try:
            return json.loads(_QUESTIONS_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return _FALLBACK_QUESTIONS


def _render_task_result(result: dict) -> None:
    if not result.get("rows"):
        st.info("No rows returned. (For TAPIR-on-СП, an empty result usually means "
                "the clause exists in the 2016 base but not in the 2022 OCR'd edition, "
                "or the clause id is misspelt.)")
        return

    st.write(f"**Returned {len(result['rows'])} row(s).**")
    if result["task"] == "negative_temporal":
        ans = result["answer"]
        if ans == "EXISTS":
            st.success("✓ EXISTS in the graph")
        else:
            st.warning("✗ DOES NOT EXIST in the graph")
        return

    # Render as a dataframe
    try:
        import pandas as pd
        df = pd.DataFrame(result["rows"])
        # Truncate long text columns for display
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].apply(
                    lambda v: (v[:200] + "…") if isinstance(v, str) and len(v) > 200 else v
                )
        st.dataframe(df, width="stretch", height=min(420, 36 + 35 * len(df)))
    except ImportError:
        st.json(result["rows"][:20])


# ─── Intent routing for free-form questions ──────────────────────────

_CLAUSE_ID_RX = re.compile(
    r"(?:пункт[еауы]?|подпункт[еауы]?|раздел[еауы]?|подраздел[еауы]?|"
    r"приложени[еия]|статья|статьи|статье)\s+"
    r"(?P<cid>[А-ЯЁ]?\.?\d+(?:\.\d+){0,5}(?:[а-я]?)?)",
    re.IGNORECASE,
)
_BARE_DOTTED_ID_RX = re.compile(r"\b(\d+(?:\.\d+){1,5})\b")
_NORM_REF_RX = re.compile(
    r"(?:СП|СНиП|ГОСТ)\s*(\d+(?:[.\-]\d+)*(?:\.\d{4})?)",
    re.IGNORECASE,
)

# Keyword → intent label
_STRUCTURAL_INTENT_KW = {
    "подраздел": "children",
    "подразделы": "children",
    "подразделах": "children",
    "перечисли": "children",
    "содержит": "children",
    "содержание": "content",
    "содержании": "content",
    "говорит": "content",
    "сказан": "content",
    "указано": "content",
    "указаны": "content",
    "написано": "content",
    "регламентирует": "content",
    "требования": "content",
    "ссылаются": "refs_in",
    "ссылается": "refs_in",
    "цитирует": "refs_in",
    "изменилось": "amendments",
    "изменения": "amendments",
    "изменены": "amendments",
    "редакции": "amendments",
}


def _detect_intent(query: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (intent, clause_id, norm_hint) detected from the question."""
    q_low = query.lower()
    intent: Optional[str] = None
    for kw, label in _STRUCTURAL_INTENT_KW.items():
        if kw in q_low:
            intent = label
            break

    clause_id: Optional[str] = None
    m = _CLAUSE_ID_RX.search(query)
    if m:
        clause_id = m.group("cid").strip(".")
    else:
        bare = list(_BARE_DOTTED_ID_RX.finditer(query))
        if bare:
            clause_id = max((x.group(1) for x in bare),
                             key=lambda s: len(s.split(".")))

    norm_hint: Optional[str] = None
    nh = _NORM_REF_RX.search(query)
    if nh:
        norm_hint = nh.group(0).strip()
    return intent, clause_id, norm_hint


def _filter_scope_by_norm_hint(scope: list[str],
                                norm_hint: Optional[str]) -> list[str]:
    """Narrow the retrieval scope to Norms matching the hint.

    Strategy:
      - If the hint has a full version (e.g. 'СП 54.13330.2022'), match
        the slugified form ('sp_54_13330_2022') exactly.
      - If only a code number ('СП 54'), match any *non-Izm* sp_54_*
        — Izm files always start with 'izm' so they're excluded.
      - Fallback: return the unfiltered scope rather than empty.
    """
    if not norm_hint:
        return scope
    # Slugify the hint the same way the loader did
    slug = norm_hint.lower().replace("сп", "sp").replace("снип", "snip")
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    # First: exact slug match (e.g. 'sp_54_13330_2022')
    exact = [nid for nid in scope if nid == slug]
    if exact:
        return exact
    # Second: prefix match against the digit segments — but EXCLUDE Izm files
    # (their norm_id starts with 'izm', not 'sp')
    digits = re.findall(r"\d+", norm_hint)
    if not digits:
        return scope
    first_num = digits[0]
    matching = [
        nid for nid in scope
        if not nid.startswith("izm")
        and (f"_{first_num}_" in nid or nid.endswith(f"_{first_num}")
             or nid.startswith(f"sp_{first_num}_"))
    ]
    return matching or scope


def _retrieve_structural_children(clause_id: str, scope: list[str]) -> list[dict]:
    """Direct children of a Component with this local_id."""
    return _run(
        """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(p:Component {local_id: $cid})
              -[:HAS_CHILD]->(c:Component)
        OPTIONAL MATCH (c)-[:HAS_VERSION]->(:CTV {is_active: true})
                       -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE n.norm_id IN $nids
        RETURN n.norm_id AS norm_id, n.official_id AS norm,
               c.component_id AS cid, c.local_id AS local_id,
               c.title AS title, c.level AS level,
               left(coalesce(t.full_text, ''), 400) AS preview,
               100 AS score
        ORDER BY n.official_id, c.local_id
        LIMIT 30
        """,
        nids=scope, cid=clause_id,
    )


def _retrieve_structural_content(clause_id: str, scope: list[str]) -> list[dict]:
    """The clause's own text + its direct children (for context)."""
    rows = _run(
        """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component {local_id: $cid})
              -[:HAS_VERSION]->(v:CTV {is_active: true})
              -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE n.norm_id IN $nids
        RETURN n.norm_id AS norm_id, n.official_id AS norm,
               c.component_id AS cid, c.local_id AS local_id,
               c.title AS title, c.level AS level,
               left(t.full_text, 1200) AS preview, 100 AS score
        ORDER BY n.official_id
        LIMIT 5
        """,
        nids=scope, cid=clause_id,
    )
    children = _run(
        """
        MATCH (n:Norm)-[:HAS_COMPONENT]->(p:Component {local_id: $cid})
              -[:HAS_CHILD]->(c:Component)
        OPTIONAL MATCH (c)-[:HAS_VERSION]->(:CTV {is_active: true})
                       -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        WHERE n.norm_id IN $nids
        RETURN n.norm_id AS norm_id, n.official_id AS norm,
               c.component_id AS cid, c.local_id AS local_id,
               c.title AS title, c.level AS level,
               left(coalesce(t.full_text, ''), 600) AS preview, 80 AS score
        ORDER BY n.official_id, c.local_id
        LIMIT 15
        """,
        nids=scope, cid=clause_id,
    )
    return rows + children


def _retrieve_structural_refs_in(norm_hint: Optional[str],
                                   scope: list[str]) -> list[dict]:
    if not norm_hint:
        return []
    digits = re.findall(r"\d+", norm_hint)
    if not digits:
        return []
    first_num = digits[0]
    return _run(
        """
        MATCH (a:Norm)-[r:REFERENCES]->(b:Norm)
        WHERE b.norm_id CONTAINS $num AND NOT coalesce(a.external, false)
        RETURN a.norm_id AS norm_id, a.official_id AS norm,
               '—' AS cid, '—' AS local_id,
               'References ' + coalesce(b.official_id, b.norm_id) AS title,
               1 AS level,
               coalesce(r.raw, '') AS preview, 100 AS score
        ORDER BY a.official_id
        LIMIT 30
        """,
        num=f"_{first_num}_",
    )


def _retrieve_structural_amendments(clause_id: Optional[str]) -> list[dict]:
    if not clause_id:
        return []
    return _run(
        """
        MATCH (izm:Norm)-[:HAS_ACTION]->(a:Action)
        WHERE a.target_local_id = $cid OR a.target_clause CONTAINS $cid
        RETURN izm.norm_id AS norm_id,
               coalesce(izm.official_id, izm.norm_id) AS norm,
               a.action_id AS cid, a.target_clause AS local_id,
               'Изменение № ' + toString(coalesce(izm.izm_number, '?'))
                  + ' — ' + a.op_type AS title,
               1 AS level,
               coalesce(a.new_text, a.description) AS preview, 100 AS score
        ORDER BY izm.izm_number
        LIMIT 20
        """,
        cid=clause_id,
    )


def _retrieve_for_free_form(query: str, scope_norm_ids: list[str]) -> list[dict]:
    """Hybrid retrieval over the corpus.

    Routing strategy:
      1. Detect structural intent (children / content / refs_in / amendments)
         AND a clause id / norm hint from the question.
      2. If found, run the appropriate Cypher traversal.
      3. If the structural query returns nothing OR there was no structural
         intent, fall back to keyword search over component text.
      4. Always merge a direct-clause lookup if a clause id was mentioned.

    Returns rows in priority order (structural > clause-direct > keyword),
    deduplicated by component_id.
    """
    intent, clause_id, norm_hint = _detect_intent(query)
    scope = _filter_scope_by_norm_hint(scope_norm_ids, norm_hint)

    structural_rows: list[dict] = []
    if intent == "children" and clause_id:
        structural_rows = _retrieve_structural_children(clause_id, scope)
    elif intent == "content" and clause_id:
        structural_rows = _retrieve_structural_content(clause_id, scope)
    elif intent == "amendments" and clause_id:
        structural_rows = _retrieve_structural_amendments(clause_id)
    elif intent == "refs_in" and norm_hint:
        structural_rows = _retrieve_structural_refs_in(norm_hint, scope)

    # Direct-clause fallback when a clause is mentioned but structural
    # query came up empty (e.g. "что в пункте 5.4 о вентиляции?" — intent
    # may be None but the clause id is real).
    direct_clause: list[dict] = []
    if clause_id and not structural_rows:
        direct_clause = _retrieve_structural_content(clause_id, scope)

    # Keyword search — useful for topical questions OR as fallback when
    # structural routing came up empty.
    stopwords = {
        "и", "в", "на", "с", "по", "что", "как", "к", "это", "то", "о", "об",
        "из", "от", "для", "не", "при", "если", "или", "а", "но", "же", "тот",
        "этот", "эта", "эти", "до", "после", "над", "под", "со", "ко",
        "есть", "быть", "был", "была", "были", "будет",
        "какие", "какой", "какая", "каких", "каким", "каков", "когда",
        "где", "почему", "зачем", "пункт", "пункте", "разделе", "раздел",
        "подраздел", "подразделы", "статья", "статье", "сп", "снип", "гост",
        "изменение", "изменения", "изм", "документ", "документы", "документов",
        "the", "a", "an", "and", "or", "what", "which", "are", "is",
    }
    tokens = [t.lower() for t in re.findall(r"[\w\-]+", query) if len(t) > 2]
    tokens = [t for t in tokens if t not in stopwords and not t.isdigit()][:8]
    keyword_rows: list[dict] = []
    if tokens:
        keyword_rows = _run(
            """
            MATCH (n:Norm)-[:HAS_COMPONENT]->(c:Component)
                  -[:HAS_VERSION]->(v:CTV {is_active: true})
                  -[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            WHERE n.norm_id IN $nids
            WITH n, c, t,
                 reduce(s = 0, kw IN $kws |
                        s + CASE WHEN toLower(coalesce(t.full_text, '')) CONTAINS kw THEN 2 ELSE 0 END
                              + CASE WHEN toLower(coalesce(c.title, '')) CONTAINS kw THEN 3 ELSE 0 END
                 ) AS score
            WHERE score > 0
            RETURN n.norm_id AS norm_id, n.official_id AS norm,
                   c.component_id AS cid, c.local_id AS local_id,
                   c.title AS title, c.level AS level,
                   left(t.full_text, 800) AS preview,
                   score
            ORDER BY score DESC, c.level ASC
            LIMIT 8
            """,
            nids=scope, kws=tokens,
        )

    # Merge in priority order, dedup by component_id.
    seen: set = set()
    combined: list[dict] = []
    for r in structural_rows + direct_clause + keyword_rows:
        key = r.get("cid")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        combined.append(r)
    return combined[:12]


def _pretty_norm(norm_id: str) -> str:
    """sp_54_13330_2022 → 'СП 54.13330.2022'; izm1_k_sp_54 → 'Изм. № 1 к СП 54'."""
    if not norm_id:
        return "?"
    s = norm_id.lower()
    if s.startswith("sp_"):
        return "СП " + ".".join(s.split("_")[1:])
    if s.startswith("izm"):
        m = s.split("_")
        if len(m) >= 4 and m[1] == "k" and m[2] == "sp":
            return f"Изм. № {m[0][3:] or '?'} к СП " + ".".join(m[3:])
    return norm_id


_TAPIR_PIPELINE = {"planner": None, "hybrid": None}


def _get_tapir_pipeline():
    """Lazily build the REAL TAPIR pipeline (planner + hybrid retriever) used
    by the benchmark — embedding-based, multilingual, version-aware. Cached so
    the sentence-transformer loads once per app session."""
    if _TAPIR_PIPELINE["hybrid"] is None:
        import os as _os
        _os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
        _os.environ.setdefault("NEO4J_PASSWORD", "construction123")
        from src.benchmark.sp_query_planner import SPQueryPlanner
        from src.benchmark.sp_retriever import SPHybridRetriever
        _TAPIR_PIPELINE["planner"] = SPQueryPlanner()
        _TAPIR_PIPELINE["hybrid"] = SPHybridRetriever()
    return _TAPIR_PIPELINE["planner"], _TAPIR_PIPELINE["hybrid"]


def _plan_explanation(plan) -> dict:
    """Turn a SPQueryPlan into a structured, human-readable explanation of WHAT
    the planner extracted and WHY it chose this route — for the Query tab."""
    qt = plan.query_type.value
    extracted = {
        "Норматив (norm)":        plan.target_norm or "—",
        "Пункт/раздел (clause)":  plan.target_local_id or "—",
        "Дата/версия (date)":     plan.target_date.isoformat() if plan.target_date else "—",
        "Номер Изменения (Изм)":  plan.amendment_number if plan.amendment_number is not None else "—",
        "Запрос изменения (diff)": "да" if plan.wants_diff else "нет",
        "Только действующие":     "да" if plan.use_active_only else "нет (учитывается дата)",
    }
    # Why this route
    if qt == "provenance":
        why = ("Вопрос об ИСТОРИИ изменения (какое Изменение / когда изменили / что "
               "было до) → маршрут PROVENANCE: обход узлов Action/Изм и цепочки версий "
               "(SUPERSEDES / RESULTED_IN) через Cypher.")
    elif qt == "point_in_time":
        if plan.target_norm and plan.target_local_id:
            why = ("Названы и норматив, и пункт → маршрут POINT_IN_TIME: точный Cypher-"
                   "запрос к (норматив, пункт). Детерминированно, один проход.")
        elif plan.target_local_id:
            why = ("Назван пункт без норматива → POINT_IN_TIME: поиск этого пункта по "
                   "всем нормативам через Cypher.")
        else:
            why = ("Назван норматив без пункта → POINT_IN_TIME (Case C): эмбеддинг-поиск "
                   "по активным пунктам ТОЛЬКО этого норматива.")
    elif qt == "hybrid":
        why = ("Есть дата + структурная ссылка → HYBRID: Cypher с фильтром по дате "
               "версии (выбирается версия, действовавшая на указанную дату).")
    else:
        why = ("Структурных ссылок (норматив/пункт/дата/Изм) не найдено → маршрут "
               "SEMANTIC: косинусный иерархический спуск по эмбеддингам, без Cypher.")
    if plan.wants_diff:
        why += (" Кроме того, вопрос требует СРАВНЕНИЯ с предыдущей редакцией → к каждому "
                "найденному пункту дополнительно подтягивается его устаревшая версия.")
    return {"route": qt, "extracted": extracted, "why": why,
            "semantic_query": plan.semantic_query or plan.original_query}


def _explain_tapir_process(question: str, plan_expl: dict, trace: list,
                           rows: list[dict], answer: str) -> str:
    """Ask the tunnel LLM to narrate the whole TAPIR run in plain Russian:
    how the question was classified, what graph queries ran, why these clauses,
    and how the answer was built. Grounded strictly in the actual trace."""
    cy = [t for t in trace if t.get("cypher")]
    cypher_block = "\n".join(
        f"- [{t['label']}] вернул {t['rows']} строк; Cypher: "
        f"{' '.join(t['cypher'].split())[:240]}" for t in cy
    ) or "Cypher не выполнялся (использован векторный/эмбеддинговый маршрут)."
    notes = "\n".join(f"- {t['label']}: {t.get('note','')}"
                      for t in trace if not t.get("cypher")) or "—"
    clause_block = "\n".join(
        f"- [{r['norm']} · пункт {r['local_id']}] score={r['score']}"
        f"{' (синтетич.)' if r.get('is_synthetic') else ''}"
        for r in rows[:8]
    ) or "ничего не извлечено"
    extracted = ", ".join(f"{k}={v}" for k, v in plan_expl.get("extracted", {}).items())
    sys_p = (
        "Вы — инженер-эксперт по системе TAPIR (SAT-Graph-RAG): двухтрековый "
        "ретривер над темпоральным графом знаний российских СП (схема LRMoo: "
        "Norm→Component→CTV-версия→CLV→TextUnit). Объясните ПОНЯТНО и по шагам, "
        "что именно произошло при обработке этого запроса, на основе приведённой "
        "трассы. Не выдумывайте шаги, которых нет в данных. 4–7 коротких абзацев."
    )
    user = (
        f"ВОПРОС ПОЛЬЗОВАТЕЛЯ:\n{question}\n\n"
        f"1) ПЛАНИРОВЩИК выбрал маршрут: {plan_expl.get('route')}.\n"
        f"   Извлечённые поля: {extracted}\n"
        f"   Обоснование: {plan_expl.get('why')}\n\n"
        f"2) ЗАПРОСЫ К ГРАФУ:\n{cypher_block}\n"
        f"   Неструктурные шаги:\n{notes}\n\n"
        f"3) ИЗВЛЕЧЁННЫЕ ПУНКТЫ:\n{clause_block}\n\n"
        f"4) ИТОГОВЫЙ ОТВЕТ LLM:\n{(answer or '')[:600]}\n\n"
        "Объясните: (а) как и почему вопрос был классифицирован именно так; "
        "(б) что делали запросы к графу и почему такой путь; (в) почему выбраны "
        "именно эти пункты и как учтена версионность (действующая vs устаревшая); "
        "(г) как из пунктов собран финальный ответ. Пишите по-русски."
    )
    ok, out = call_articulator(user, system=sys_p, max_tokens=900)
    return out if ok else f"(ошибка генерации объяснения: {out})"


def _tapir_retrieve(question: str, top_k: int = 8) -> tuple[list[dict], str, bool, dict, list]:
    """Run the real TAPIR pipeline WITH explainability trace. Returns
    (rows, route_label, wants_diff, plan_explanation, cypher_trace).

    rows use the shape the Query tab expects: norm / local_id / title /
    preview / score / is_active / is_synthetic / source_path.
    """
    planner, hybrid = _get_tapir_pipeline()
    plan = planner.plan(question)
    results = hybrid.retrieve(plan, top_k=top_k, explain=True)
    trace = list(hybrid.trace or [])
    route = plan.query_type.value
    if plan.target_norm or plan.target_local_id:
        route += f" (norm={plan.target_norm or '—'}, clause={plan.target_local_id or '—'})"
    if plan.wants_diff:
        route += " · diff (current vs previous edition)"
    rows = []
    for r in results:
        rows.append({
            "norm": _pretty_norm(r.norm_id),
            "norm_id": r.norm_id,
            "local_id": r.comp_local_id,
            "title": "",
            "preview": r.text or "",
            "score": round(getattr(r, "score", 0.0) or 0.0, 3),
            "is_active": getattr(r, "is_active", True),
            "is_synthetic": getattr(r, "is_synthetic", False),
            "source_path": getattr(r, "source_path", ""),
            "prev_text": getattr(r, "prev_text", None),
            "prev_version_label": getattr(r, "prev_version_label", None),
        })
    return rows, route, plan.wants_diff, _plan_explanation(plan), trace


def render_query_tab(ctx: dict) -> None:
    st.header("🔍 Query")
    st.caption("Ask any question (RU or EN) — TAPIR plans the query "
               "(topical vs. clause/version-specific), retrieves across the "
               "corpus with embedding + graph search, and the LLM articulates "
               "a grounded answer with citations. Same pipeline as the benchmark.")

    if not ctx["llm_reachable"]:
        st.error(
            "🔌 LLM endpoint is not reachable at `localhost:4000`. Open the "
            "SSH tunnel: `bash scripts/_local/tunnel.sh` (this script is "
            "gitignored — runs the same private-key ssh -L command you used "
            "before)."
        )

    # ── Load corpus-grounded suggested questions ──
    suggested = load_suggested_questions()
    topical = suggested.get("topical", []) or []
    syntactical = suggested.get("syntactical", []) or []

    # ── Examples (collapsible) ──
    with st.expander(f"📚 {len(topical) + len(syntactical)} example questions from the corpus",
                      expanded=True):
        st.caption(
            "Generated by reading the OCR'd documents and asking the LLM to "
            "produce realistic questions a building engineer might ask. Click "
            "any to load it into the box below."
        )
        ex_col1, ex_col2 = st.columns(2)
        with ex_col1:
            st.markdown("**Topical** (про лестницы, пожарную безопасность, теплозащиту, …)")
            for i, item in enumerate(topical[:5]):
                q = item["q"]
                source = item.get("source", "")
                if st.button(f"💡 {q}", key=f"topical_{i}",
                              help=f"From {source}", use_container_width=True):
                    st.session_state["free_form_q"] = q
        with ex_col2:
            st.markdown("**Syntactical** (про конкретные пункты, разделы, ссылки, изменения)")
            for i, item in enumerate(syntactical[:5]):
                q = item["q"]
                source = item.get("source", "")
                if st.button(f"🔧 {q}", key=f"syn_{i}",
                              help=f"From {source}", use_container_width=True):
                    st.session_state["free_form_q"] = q

    st.markdown("---")

    # ── The single question box ──
    question = st.text_area(
        "Your question",
        value=st.session_state.get("free_form_q", ""),
        height=100,
        placeholder=(
            "Например:\n"
            "  • Какие требования к лестницам в жилых зданиях?\n"
            "  • Что говорит пункт 5.4.2 о вентиляции?\n"
            "  • Что изменилось в пункте 4.2.6 после Изменения № 3?\n"
            "  • Какие документы ссылаются на СП 54.13330.2022?"
        ),
    )

    # Always search across the full corpus.
    scope = [n["norm_id"] for n in ctx["norms"]]

    run = st.button("🚀 Run TAPIR pipeline", type="primary",
                     disabled=not question.strip())

    # When the user clicks Run, execute the pipeline and stash everything in
    # session_state — translation buttons rerun the script but we don't want
    # to repeat retrieval + articulation on every click.
    if run:
        st.session_state["last_question"] = question
        with st.spinner("Planning + retrieving…"):
            t0 = time.time()
            rows, route, wants_diff, plan_expl, cypher_trace = _tapir_retrieve(question, top_k=8)
            t_ret = time.time() - t0
        st.session_state["last_rows"] = rows
        st.session_state["last_t_ret"] = t_ret
        st.session_state["last_route"] = route
        st.session_state["last_wants_diff"] = wants_diff
        st.session_state["last_plan_expl"] = plan_expl
        st.session_state["last_cypher_trace"] = cypher_trace
        # Pre-empt earlier articulation/translations + process narrative
        for k in ("last_answer", "last_t_art", "q_translation", "a_translation",
                  "last_process_explain"):
            st.session_state.pop(k, None)
        if rows and ctx["llm_reachable"]:
            # Cap per-clause text AND the total context so a pathologically large
            # clause (some СП clauses are 100k+ chars from table/parse artifacts)
            # can never blow the model's 32k-token window.
            _PER_CLAUSE_CHARS = 1500
            _TOTAL_CTX_CHARS = 18000

            def _ctx_row(r):
                head = (f"[{r['norm']} · пункт {r['local_id']}] {r['title']}\n"
                        f"{(r['preview'] or '')[:_PER_CLAUSE_CHARS]}")
                if wants_diff and (r.get("prev_text") or "").strip():
                    lbl = (r.get("prev_version_label") or "предыдущая редакция").upper()
                    head += f"\n  ↳ {lbl}: {r['prev_text'][:_PER_CLAUSE_CHARS]}"
                return head

            ctx_parts, used = [], 0
            for r in rows:
                part = _ctx_row(r)
                if used + len(part) > _TOTAL_CTX_CHARS and ctx_parts:
                    break  # keep the highest-ranked clauses within budget
                ctx_parts.append(part)
                used += len(part)
            ctx_block = "\n\n".join(ctx_parts)
            system = (
                "Вы — специалист по российским сводам правил (СП). "
                "Отвечайте ТОЛЬКО на основе предоставленных пунктов нормативов. "
                "Если в предоставленных пунктах нет ответа на вопрос, прямо "
                "скажите об этом. Для каждого утверждения указывайте источник "
                "в формате [СП XXX.YYYYY · пункт N.M]. "
                "НЕ ограничивайтесь номером пункта: изложите ПО СУЩЕСТВУ, что "
                "именно установлено в пункте (ключевой факт/значение/требование "
                "из текста), а не только его расположение. Не повторяйте вопрос "
                "вместо ответа. Если ответа в пунктах нет — прямо скажите, что "
                "в корпусе этого нет, и не выдумывайте."
            )
            if wants_diff:
                system += (" Вопрос требует СРАВНЕНИЯ с предыдущей редакцией. Где даны "
                           "действующая и предыдущая редакции пункта, ЯВНО укажите, что "
                           "изменилось (старое значение → новое значение).")
            user = (
                f"ВОПРОС:\n{question}\n\n"
                f"ИЗВЛЕЧЁННЫЕ ПУНКТЫ НОРМАТИВОВ:\n{ctx_block}\n\n"
                f"Дайте чёткий, точный ответ на русском языке."
            )
            with st.spinner("Articulating…"):
                t0 = time.time()
                ok, out = call_articulator(user, system=system, max_tokens=800)
            st.session_state["last_answer_ok"] = ok
            st.session_state["last_answer"] = out
            st.session_state["last_t_art"] = time.time() - t0

    # ── If nothing has been run yet, stop here ──
    if "last_question" not in st.session_state:
        return

    # Pull stashed state — these are stable across reruns triggered by the
    # translation buttons.
    q = st.session_state["last_question"]
    rows = st.session_state.get("last_rows", [])
    t_ret = st.session_state.get("last_t_ret", 0.0)

    # ── Question echo + translate ──
    with st.expander(f"❓ Question: {q[:90]}", expanded=True):
        col1, col2 = st.columns([5, 1])
        with col1:
            st.markdown(f"**{q}**")
        with col2:
            if st.button("🌐 Translate", key="translate_q"):
                with st.spinner("Translating question…"):
                    ok, tr = translate_text(q, target="en")
                st.session_state["q_translation"] = tr if ok else f"(error: {tr})"
        if "q_translation" in st.session_state:
            st.markdown("**Translation:**")
            st.markdown(st.session_state["q_translation"])
            with st.expander("📋 Copy translated question"):
                st.code(st.session_state["q_translation"], language=None)

    # ── Step 1: Query planning (classify intent + extract structure) ──
    plan_expl = st.session_state.get("last_plan_expl", {})
    with st.expander("Step 1 — Query planning · classify intent & extract structure",
                      expanded=True):
        st.write(f"**Маршрут (route):** `{plan_expl.get('route', '?')}`")
        st.caption("Планировщик (SPQueryPlanner) разбирает вопрос регулярными "
                   "выражениями по шаблонам российских СП. Если назван норматив / "
                   "пункт / версия / Изменение → детерминированный Cypher. Если нет "
                   "→ векторный (эмбеддинговый) поиск. Никакой LLM на этом шаге не "
                   "используется — это быстрый и воспроизводимый разбор.")
        ex = plan_expl.get("extracted", {})
        if ex:
            import pandas as pd
            st.table(pd.DataFrame([{"извлечённое поле": k, "значение": v}
                                   for k, v in ex.items()]))
        if plan_expl.get("why"):
            st.markdown(f"**Почему выбран этот маршрут:** {plan_expl['why']}")
        sq = plan_expl.get("semantic_query")
        if sq and sq.strip() != q.strip():
            st.caption(f"Очищенный семантический запрос (даты/Изм убраны): _{sq}_")

    # ── Step 2: Knowledge-graph query (generated Cypher) / embedding descent ──
    trace = st.session_state.get("last_cypher_trace", [])
    cy_steps = [t for t in trace if t.get("cypher")]
    with st.expander("Step 2 — Knowledge-graph query · generated Cypher / embedding descent",
                      expanded=True):
        if cy_steps:
            st.write(f"Выполнено **{len(cy_steps)} Cypher-запрос(ов)** к Neo4j по схеме "
                     "LRMoo: `Norm → Component → CTV (версия) → CLV → TextUnit`. "
                     "Запросы — дословно те, что отправлены в граф:")
        elif trace:
            st.write("Cypher не использовался — это **векторный** маршрут (см. шаги ниже).")
        else:
            st.caption("Трасса не записана.")
        for i, t in enumerate(trace, 1):
            label = t.get("label", "шаг")
            if t.get("cypher"):
                st.markdown(f"**{i}. {label}** — вернул строк: **{t['rows']}**")
                st.code(t["cypher"], language="cypher")
                if t.get("params"):
                    st.caption("Параметры: " + ", ".join(
                        f"`{k}` = `{v}`" for k, v in t["params"].items()))
            else:
                st.markdown(f"**{i}. {label}**")
                if t.get("note"):
                    st.caption(t["note"])
                if t.get("formula"):
                    st.caption(f"Формула ранжирования: `{t['formula']}`  "
                               f"(модель: {t.get('model', '—')})")

    # ── Step 3: Retrieved clauses ──
    route = st.session_state.get("last_route", "")
    with st.expander("Step 3 — Retrieved clauses (results table + full text)",
                      expanded=True):
        st.write(f"Retrieved **{len(rows)} clause(s)** in {t_ret:.2f}s. "
                  f"Query route: **{route}**.")
        wants_diff = st.session_state.get("last_wants_diff", False)
        if wants_diff:
            st.caption("Route is decided by the planner. This is a DIFF query "
                       "('how did X change vs the previous edition?'), so for each "
                       "matched clause TAPIR also pulls its superseded predecessor "
                       "from the version history — the current AND previous text are "
                       "shown so the change can be stated.")
        else:
            st.caption("Route is decided by the planner: a question naming a norm/"
                       "clause/version goes through deterministic Cypher; a topical "
                       "question goes through embedding-based hierarchical descent. "
                       "Active (current) versions are retrieved (plus the superseded "
                       "predecessor on diff/comparison queries).")
        if rows:
            import pandas as pd
            df = pd.DataFrame([{
                "norm": r["norm"], "clause": r["local_id"],
                "score": r["score"],
                "active": "✓" if r.get("is_active", True) else "⊗",
                "synthetic": "🧪" if r.get("is_synthetic") else "",
                "prev": "↳" if (r.get("prev_text") or "").strip() else "",
                "path": r.get("source_path", ""),
            } for r in rows])
            st.dataframe(df, width="stretch")
            with st.expander("Show full retrieved text"):
                for r in rows:
                    st.markdown(f"**[{r['norm']} · пункт {r['local_id']}]** "
                                f"(score {r['score']})")
                    st.text((r["preview"] or "")[:800])
                    if (r.get("prev_text") or "").strip():
                        lbl = r.get("prev_version_label") or "предыдущая редакция"
                        st.markdown(f"_↳ {lbl}:_")
                        st.text((r["prev_text"] or "")[:800])
                    st.markdown("---")
        else:
            st.warning(
                "TAPIR retrieved nothing — for a topical query this means no "
                "clause cleared the relevance threshold (the system refuses "
                "rather than guessing); for a norm/clause query it means the "
                "reference wasn't found in the corpus."
            )
            return

    # ── Step 4: LLM articulation + translate ──
    with st.expander("Step 4 — LLM articulation (grounded answer with citations)",
                      expanded=True):
        if not ctx["llm_reachable"]:
            st.warning(
                "LLM endpoint not reachable — showing raw retrieval only. "
                "Open the tunnel and re-run to get an articulated answer."
            )
            return
        out = st.session_state.get("last_answer", "")
        ok = st.session_state.get("last_answer_ok", False)
        t_art = st.session_state.get("last_t_art", 0.0)
        st.caption(f"LLM call: {t_art:.1f}s · модель qwen_8b, температура 0, "
                   "ответ строго из извлечённых пунктов (с цитатами [СП … · пункт …]).")
        if not ok:
            st.error(out or "(no answer)")
            return
        # Rendered markdown (for reading)
        st.markdown(out)
        # Translation button for the answer
        col1, col2 = st.columns([5, 1])
        with col2:
            if st.button("🌐 Translate", key="translate_a"):
                with st.spinner("Translating answer…"):
                    ok_tr, tr = translate_text(out, target="en")
                st.session_state["a_translation"] = tr if ok_tr else f"(error: {tr})"
        if "a_translation" in st.session_state:
            st.markdown("**Translation:**")
            st.markdown(st.session_state["a_translation"])
            with st.expander("📋 Copy translated answer"):
                st.code(st.session_state["a_translation"], language=None)
        # Plain-text copy of original answer
        with st.expander("📋 Copy answer as plain text"):
            st.code(out, language=None)

    # ── Step 5: LLM explanation of the whole TAPIR process ──
    with st.expander("Step 5 — How TAPIR answered (plain-language explanation)",
                      expanded=False):
        st.caption("Нажмите, чтобы LLM (qwen_8b через туннель) объяснил весь путь: "
                   "как классифицирован вопрос, какие запросы к графу выполнены, "
                   "почему выбраны эти пункты и как из них собран ответ.")
        if not ctx["llm_reachable"]:
            st.info("LLM endpoint not reachable — open the tunnel to generate this.")
        else:
            if st.button("🧠 Explain the process", key="explain_process"):
                with st.spinner("Generating explanation…"):
                    st.session_state["last_process_explain"] = _explain_tapir_process(
                        q, plan_expl, trace, rows,
                        st.session_state.get("last_answer", ""))
            expl = st.session_state.get("last_process_explain")
            if expl:
                st.markdown(expl)
                col1, col2 = st.columns([5, 1])
                with col2:
                    if st.button("🌐 Translate", key="translate_expl"):
                        with st.spinner("Translating…"):
                            ok_tr, tr = translate_text(expl, target="en")
                        st.session_state["expl_translation"] = tr if ok_tr else f"(error: {tr})"
                if "expl_translation" in st.session_state:
                    st.markdown("**Translation:**")
                    st.markdown(st.session_state["expl_translation"])
    return
def _maybe_articulate(result: dict, ctx: dict) -> None:
    """Optional LLM articulation step over structural query results."""
    if not result.get("rows"):
        return
    if not ctx["llm_reachable"]:
        return
    with st.expander("🤖 LLM articulation (optional)", expanded=False):
        if not st.button("Articulate this result with LLM",
                          key=f"articulate_{result['task']}"):
            return
        rows_text = json.dumps(result["rows"][:10], ensure_ascii=False, default=str, indent=2)
        prompt = (
            f"Вот результаты Cypher-запроса (TAPIR task: {result['task']}) на графе российских СП:\n\n"
            f"Параметры запроса: {result.get('query')}\n\n"
            f"Строки результата:\n{rows_text[:4000]}\n\n"
            f"Дайте краткое (3-5 предложений) человеко-читаемое объяснение того, "
            f"что показывают эти результаты, на русском языке."
        )
        t0 = time.time()
        ok, out = call_articulator(prompt, max_tokens=600)
        st.caption(f"LLM call: {time.time()-t0:.1f}s")
        if ok:
            st.markdown(out)
        else:
            st.error(out)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Document inspector
# ─────────────────────────────────────────────────────────────────────────────

def render_inspect_tab(ctx: dict) -> None:
    st.header("📄 Document Inspector")
    norms = ctx["norms"]
    norm_ids = [n["norm_id"] for n in norms]
    chosen = st.selectbox(
        "Pick a Norm",
        norm_ids,
        format_func=lambda x: next(
            (n["official_id"] or x for n in norms if n["norm_id"] == x), x),
    )
    n = next((x for x in norms if x["norm_id"] == chosen), None)
    if not n:
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Components", n["n_components"])
    c2.metric("Actions (Izm ops)", n["n_actions"])
    c3.metric("Approval date", str(n["approval_date"] or "—"))

    st.markdown(f"**Title:** {n['title']}")
    if n["supersedes"]:
        st.markdown(f"**Supersedes:** `{n['supersedes']}`")
    if n["is_izm"]:
        st.markdown(f"**Izm number:** {n['izm_number']}  →  targets `{n['izm_targets']}`")

    # Hierarchy tree (top-level + their children, abbreviated)
    st.markdown("---")
    st.markdown("### Hierarchy (top 3 levels)")
    comps = _run(
        """
        MATCH (no:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component)
        WHERE c.level <= 3
        RETURN c.local_id AS lid, c.title AS title, c.level AS level
        ORDER BY c.local_id
        """,
        nid=chosen,
    )
    for c in comps[:80]:
        indent = "  " * (c["level"] - 1)
        st.markdown(f"`{indent}{c['lid']}` — {c['title'][:100]}")

    # Cross-refs
    st.markdown("---")
    st.markdown("### Cross-references out")
    refs = _t_cross_references_in(chosen)["rows"]
    if refs:
        import pandas as pd
        df = pd.DataFrame(refs)
        st.dataframe(df.head(50), width="stretch")
        st.caption(f"{len(refs)} total")
    else:
        st.write("(none)")

    # Actions
    if n["is_izm"]:
        st.markdown("---")
        st.markdown("### Amendment operations (Izm ops)")
        st.caption(
            f"This is **{n['official_id']}** — a 2019 приказ that amends "
            f"**{n['izm_targets']}**. Clause numbers like ‘пункт 4.7’ are "
            f"**relative to {n['izm_targets']}**, not universal. Below: each "
            f"operation + where you can read the resulting active text in the "
            f"successor edition (СП 54.13330.2022)."
        )
        actions = _run(
            """
            MATCH (no:Norm {norm_id: $nid})-[:HAS_ACTION]->(a:Action)
            OPTIONAL MATCH (a)-[:RESULTED_IN]->(v2:CTV)<-[:HAS_VERSION]-(target:Component)
                            <-[:HAS_COMPONENT]-(target_norm:Norm)
            OPTIONAL MATCH (v2)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
            RETURN a.target_clause AS target_clause,
                   a.op_type AS op,
                   a.target_local_id AS target_lid,
                   a.target_resolved AS resolved,
                   a.linked_via_supersedes AS via_super,
                   left(a.new_text, 300) AS new_preview,
                   target_norm.official_id AS lands_in_norm,
                   target.local_id AS lands_in_clause,
                   left(coalesce(t.full_text, ''), 300) AS landed_text
            ORDER BY a.target_clause
            """,
            nid=chosen,
        )
        for a in actions:
            with st.expander(
                f"📌 {a['target_clause']}  →  **{a['op']}**"
                + ("  ✅ linked" if a['resolved'] else "  ⚠️ orphan target"),
                expanded=False,
            ):
                st.markdown(f"**Target (in {n['izm_targets']}):** `пункт {a['target_lid']}`")
                st.markdown(f"**Operation:** `{a['op']}`")
                if a['new_preview']:
                    st.markdown("**New text from the Izm file:**")
                    st.code(a['new_preview'], language=None)
                if a['resolved']:
                    via = " (best-effort, linked-via-supersedes)" if a['via_super'] else ""
                    st.markdown(
                        f"**Where to read the result:** "
                        f"this Action created CTV v2 of **{a['lands_in_norm']}** · "
                        f"`пункт {a['lands_in_clause']}`{via}."
                    )
                    if a['landed_text']:
                        st.markdown("**Active v2 text in the successor edition:**")
                        st.code(a['landed_text'], language=None)
                else:
                    st.markdown(
                        f"**Orphan target:** the clause `{a['target_lid']}` was renumbered "
                        f"or removed between {n['izm_targets']} and its successor edition "
                        f"(СП 54.13330.2022). The Izm op is recorded but not linked to a "
                        f"current Component. To resolve this fully, OCR the original 2016 "
                        f"PDF and re-run the loader."
                    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def render_story_tab(ctx: dict) -> None:
    """Walk-through of the full pipeline — what we built and why."""
    import json as _json
    from pathlib import Path as _Path
    from collections import Counter as _Counter

    REPO = _Path(__file__).resolve().parent
    BENCH_DIR = REPO / "data" / "benchmark_synth"
    RESULTS_DIR = BENCH_DIR / "results"

    st.header("📖 Story: how we built this benchmark")
    st.caption(
        "Five-phase walk-through from raw documents to evaluation results. "
        "All numbers below are live."
    )

    # ── Phase 1 ────────────────────────────────────────────────────────────
    with st.expander("📥 **Phase 1 — Corpus**", expanded=True):
        st.markdown(
            "We assembled a Russian СП (Свод правил / construction standards) "
            "corpus from the Минстрой РФ documents directory. PDFs were "
            "downloaded, OCR'd into text, parsed for hierarchical structure "
            "(разделы / подразделы / пункты), and loaded into a knowledge "
            "graph with full version history."
        )

        norms = _run("""
            MATCH (n:Norm)
            WHERE NOT coalesce(n.external, false)
            OPTIONAL MATCH (n)-[:HAS_COMPONENT]->(c:Component)
            OPTIONAL MATCH (n)-[:HAS_ACTION]->(a:Action)
            RETURN n.norm_id AS nid, n.official_id AS oid,
                   coalesce(n.is_izm,false) AS izm,
                   count(DISTINCT c) AS comps, count(DISTINCT a) AS acts
            ORDER BY izm, oid
        """)
        n_sp = sum(1 for x in norms if not x["izm"])
        n_izm = sum(1 for x in norms if x["izm"])
        total_comps = sum(x["comps"] for x in norms)
        c1, c2, c3 = st.columns(3)
        c1.metric("Main СП norms", n_sp)
        c2.metric("Изменение files", n_izm)
        c3.metric("Total пункты", total_comps)

        st.markdown("**Documents currently in the corpus:**")
        st.dataframe(
            [{"document": x["oid"], "type": "Изм" if x["izm"] else "СП",
              "пункты": x["comps"], "amendments": x["acts"]}
             for x in norms],
            use_container_width=True, hide_index=True,
        )

    # ── Phase 2 ────────────────────────────────────────────────────────────
    with st.expander("🧪 **Phase 2 — Synthetic amendments**"):
        st.markdown(
            "To rigorously test version-awareness, we generate synthetic "
            "amendments to real clauses. Each synthetic edit changes one пункт "
            "in a controlled way (replace text, add a sub-clause, delete a "
            "requirement, re-issue with a new structure), and we record "
            "exactly what the *new* answer should be — something we can't do "
            "with the real corpus alone."
        )

        specs_dir = BENCH_DIR / "change_specs"
        drafts_dir = BENCH_DIR / "synthetic_docs"
        n_specs = len(list(specs_dir.glob("*.json"))) if specs_dir.exists() else 0
        n_drafts = len(list(drafts_dir.glob("*.md"))) if drafts_dir.exists() else 0

        ct_counter: _Counter = _Counter()
        if specs_dir.exists():
            for p in specs_dir.glob("*.json"):
                try:
                    ct_counter[_json.loads(p.read_text())["change_type"]] += 1
                except Exception:
                    pass

        c1, c2, c3 = st.columns(3)
        c1.metric("Synthetic amendments", n_specs)
        c2.metric("Generated draft texts", n_drafts)
        c3.metric("Amendment kinds", len(ct_counter))

        st.markdown("**How the synthetic edits break down:**")
        kind_labels = {
            "amend_replace": "Replace text in a clause",
            "amend_add": "Add a new sub-clause",
            "amend_delete": "Delete a clause",
            "reissue_split": "Split one clause into two",
            "reissue_merge": "Merge two clauses into one",
            "reissue_renumber": "Renumber clauses",
        }
        st.dataframe(
            [{"amendment kind": kind_labels.get(k, k), "count": v}
             for k, v in ct_counter.most_common()],
            use_container_width=True, hide_index=True,
        )

        st.markdown("**Example synthetic amendment (one of the generated drafts):**")
        sample_draft = next(iter(sorted(drafts_dir.glob("*.md"))), None) if drafts_dir.exists() else None
        if sample_draft:
            st.code(sample_draft.read_text(encoding="utf-8")[:800], language="markdown")

    # ── Phase 3 ────────────────────────────────────────────────────────────
    with st.expander("🕸️ **Phase 3 — Knowledge graph**"):
        st.markdown(
            "Every пункт in every document becomes a node. Amendments create "
            "*new* version-nodes that supersede the old ones — the graph "
            "preserves the full version history, so we can always ask both "
            "*\"what does this say now?\"* and *\"what did this say in 2016?\"*"
        )
        st.markdown(
            "**Schema** (based on the LRMoo cultural-heritage standard, adapted "
            "for legal versioning):"
        )
        st.markdown(
            "- **Norm** — a whole document (e.g. СП 54.13330.2022)\n"
            "- **Component** — one пункт within a norm (e.g. 5.8)\n"
            "- **CTV** *(Component Temporal Version)* — one version of a "
            "пункт; only one is `is_active` at a time\n"
            "- **TextUnit** — the actual Russian text of that version\n"
            "- **Action** — a recorded amendment that supersedes one version "
            "with another\n\n"
            "When an amendment is loaded, the old version is marked superseded, "
            "a new version is attached to the same пункт, and a `SUPERSEDES` "
            "edge links them. This is what TAPIR walks during retrieval."
        )

        ctv_counts = _run("""
            MATCH (v:CTV) WITH coalesce(v.synthetic,false) AS synth,
                              coalesce(v.is_active,true) AS active, count(v) AS n
            RETURN synth, active, n
        """)
        # Render counts nicely
        rows = []
        for r in ctv_counts:
            kind = "Synthetic" if r["synth"] else "Real"
            status = "current" if r["active"] else "superseded"
            rows.append({"version kind": f"{kind} · {status}", "count": r["n"]})
        st.markdown("**Version nodes in the graph:**")
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            "Tip: use the **Graph Explorer** tab to visually inspect amended "
            "пункты — they appear with two version branches, green for the "
            "current edition and grey for the superseded one."
        )

    # ── Phase 4 ────────────────────────────────────────────────────────────
    with st.expander("📊 **Phase 4 — Benchmark questions**"):
        st.markdown(
            "Each synthetic amendment yields a benchmark question with a known "
            "correct answer (the new text) and known *wrong* answers — most "
            "importantly the **outdated** text, which would catch a system "
            "that doesn't track versions properly."
        )

        synth_path = BENCH_DIR / "benchmark_rows.jsonl"
        anchor_path = BENCH_DIR / "real_anchor_rows.jsonl"

        def _load_jsonl(p):
            if not p.exists():
                return []
            return [_json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
                    if l.strip()]

        synth_rows = _load_jsonl(synth_path)
        anchor_rows = _load_jsonl(anchor_path)

        c1, c2, c3 = st.columns(3)
        c1.metric("Questions from synthetic edits", len(synth_rows))
        c2.metric("Questions from real Изм history", len(anchor_rows))
        c3.metric("Total questions", len(synth_rows) + len(anchor_rows))

        qt_labels = {
            "temporal": "Current vs old version",
            "cross_reference": "Cross-document reference",
            "topical_current": "What is the rule today?",
            "syntactical": "Structure / numbering",
            "refusal": "Asks about deleted / absent content",
        }

        if synth_rows:
            st.markdown("**Question kinds (synthetic split):**")
            qt_counter = _Counter(r["question_type"] for r in synth_rows)
            st.dataframe(
                [{"question kind": qt_labels.get(k, k), "count": v}
                 for k, v in qt_counter.most_common()],
                use_container_width=True, hide_index=True,
            )

        st.markdown(
            "**Two question sources:**\n"
            "- **Synthetic split** — questions about the synthetic amendments. "
            "Lets us measure version-awareness on the kind of edits the real "
            "corpus doesn't have enough of.\n"
            "- **Real-data anchor** — 24 questions extracted from the real СП 54 "
            "→ Изм. № 1–3 history in our corpus. Acts as a sanity check: if a "
            "system aces synthetic but fails on real data, the synthetic test "
            "is too easy."
        )

        st.markdown(
            "**Sample question** (so you can see what a benchmark row looks like):"
        )
        if synth_rows:
            sample = next((r for r in synth_rows
                            if r["wrong_answers"]
                            and any(w["label"] == "wrong:outdated"
                                    for w in r["wrong_answers"])),
                           synth_rows[0])
            outdated = next((w for w in sample["wrong_answers"]
                              if w["label"] == "wrong:outdated"), None)
            st.markdown(f"**Question:** {sample['question']}")
            st.markdown(f"**Correct answer:** {sample['gold_answer'][:300]}")
            if outdated:
                st.markdown(
                    f"**Trap answer (outdated):** {outdated['text'][:300]}"
                )
                st.caption(
                    "A system that returns the trap answer is using the "
                    "superseded version — exactly the failure mode this "
                    "benchmark catches."
                )

        st.markdown(
            "**Independent judge:** each system answer is scored 0–3 by an "
            "LLM that wasn't involved in either generation or retrieval. The "
            "judge specifically penalizes answers that match the outdated "
            "trap text."
        )

        st.markdown(
            "**Anchor split (real data, no synthesis)** — 24 questions extracted "
            "from real СП 54.13330.2022 Component/CTV pairs that were superseded "
            "by Изм. № 1-3. These act as the calibration set: if TAPIR aces "
            "synthetics but fails the anchor, the synthetics are too easy."
        )

    # ── Phase 5 ────────────────────────────────────────────────────────────
    with st.expander("🏆 **Phase 5 — Results & failure examples**", expanded=True):
        st.markdown(
            "Three retrieval systems are compared on the exact same corpus, "
            "so the only difference is *what they do with the version "
            "history*:"
        )
        st.markdown(
            "- **TAPIR** — the version-aware graph retriever. Walks "
            "SUPERSEDES edges, filters out superseded versions, picks seeds "
            "by semantic similarity, then expands through the graph.\n"
            "- **Dense RAG** — a naive baseline. Returns the most "
            "semantically-similar text from *anywhere* in the corpus, "
            "including superseded versions. Has no concept of \"current\".\n"
            "- **Latest-only** — middle ground. Filters to current versions "
            "but uses no graph reasoning."
        )

        if RESULTS_DIR.exists():
            from collections import defaultdict as _dd
            cells: dict = _dd(lambda: _dd(list))
            for p in sorted(RESULTS_DIR.glob("*.json")):
                stem = p.stem
                if "_" not in stem:
                    continue
                sys_, split = stem.rsplit("_", 1)
                for r in _json.loads(p.read_text()):
                    cells[(sys_, split)][r["question_type"]].append(float(r["score"]))
                    cells[(sys_, split)]["ALL"].append(float(r["score"]))

            qt_short = {
                "temporal":         "current vs old",
                "cross_reference":  "cross-doc ref",
                "topical_current":  "what's the rule now",
                "syntactical":      "structure",
                "refusal":          "asks-about-deleted",
                "ALL":              "ALL",
            }
            sys_label = {
                "tapir":       "TAPIR",
                "dense_rag":   "Dense RAG",
                "latest_only": "Latest-only",
            }
            split_label = {
                "anchor":  "Real-data anchor (24 real Изм questions)",
                "synth":   "Synthetic split (31 questions across 5 kinds)",
            }
            for split in sorted({k[1] for k in cells}):
                st.markdown(f"### {split_label.get(split, split)}")
                qtypes = ["temporal", "cross_reference", "topical_current",
                          "syntactical", "refusal", "ALL"]
                table = []
                for sys_ in sorted({k[0] for k in cells if k[1] == split}):
                    row = {"system": sys_label.get(sys_, sys_)}
                    for qt in qtypes:
                        s = cells[(sys_, split)].get(qt, [])
                        row[qt_short[qt]] = (
                            f"{sum(s)/len(s):.2f}  (n={len(s)})" if s else "—"
                        )
                    table.append(row)
                st.dataframe(table, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown("**Where the systems still fall short — concrete examples:**")
            st.caption(
                "Cases where TAPIR returned a wrong answer. Reading the "
                "trap-answer column shows whether it was caught by the "
                "outdated-version trap (system trusted a superseded clause) "
                "or by something else."
            )
            synth_by_id = {r["row_id"]: r for r in synth_rows}
            tapir_synth_p = RESULTS_DIR / "tapir_synth.json"
            if tapir_synth_p.exists():
                tres = _json.loads(tapir_synth_p.read_text())
                fails = [r for r in tres if r["raw_score"] == 0][:3]
                for r in fails:
                    b = synth_by_id.get(r["row_id"], {})
                    qt_human = qt_short.get(r["question_type"], r["question_type"])
                    st.markdown(f"**Question kind:** {qt_human}")
                    st.markdown(f"**Question:** {b.get('question','')[:240]}")
                    st.markdown(
                        f"**Correct answer:** {b.get('gold_answer','')[:240]}"
                    )
                    wrongs = b.get("wrong_answers", [])
                    outd = next((w for w in wrongs
                                  if w["label"] == "wrong:outdated"), None)
                    if outd:
                        st.markdown(
                            f"**Trap (outdated):** {outd['text'][:240]}"
                        )
                    st.markdown(f"**TAPIR returned:** {r.get('answer','')[:240]}")
                    st.markdown(
                        f"**Judge's reasoning:** _{r['reason'][:240]}_"
                    )
                    st.markdown("---")
        else:
            st.info("No evaluation results yet — run the benchmark first.")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 5: Benchmark Explorer — per-question deep dive
# ─────────────────────────────────────────────────────────────────────────────

def _benchmark_version_graph_html(norm_id: str, local_id: str) -> tuple[str, list[dict]]:
    """Build a focused pyvis graph for one Component's full version chain.

    Shows the Component, every CTV version (active=green, superseded=grey),
    its TextUnit snippet, the SUPERSEDES edge, and any Action (Изм) node that
    produced a version. Returns (html, version_rows).
    """
    from pyvis.network import Network
    rows = _run(
        """
        MATCH (n:Norm {norm_id: $nid})-[:HAS_COMPONENT]->(c:Component {local_id: $lid})
        MATCH (c)-[:HAS_VERSION]->(v:CTV)
        OPTIONAL MATCH (v)-[:EXPRESSED_IN]->(:CLV)-[:HAS_TEXT]->(t:TextUnit)
        OPTIONAL MATCH (v)<-[:RESULTED_IN]-(a:Action)
        OPTIONAL MATCH (v)-[:SUPERSEDES]->(prev:CTV)
        RETURN v.ctv_id            AS vid,
               v.version_number    AS vnum,
               coalesce(v.is_active, false)  AS active,
               coalesce(v.synthetic, false)  AS synth,
               substring(coalesce(t.full_text, ''), 0, 400) AS text,
               a.action_id         AS aid,
               a.op_type           AS op,
               prev.ctv_id         AS prev_vid
        ORDER BY v.version_number
        """,
        nid=norm_id, lid=local_id,
    )
    net = Network(height="420px", width="100%", directed=True,
                  bgcolor="#ffffff", font_color="#222")
    net.toggle_physics(False)

    comp_node = f"comp:{norm_id}:{local_id}"
    net.add_node(comp_node, label=f"пункт {local_id}", shape="box",
                 color="#1565C0", font={"color": "#fff"},
                 title=f"{norm_id} · Component {local_id}", x=-300, y=0)

    y = -150
    for r in rows:
        vid = r["vid"]
        active = r["active"]
        synth = r["synth"]
        vcolor = "#43A047" if active else "#9E9E9E"        # green active / grey superseded
        vlabel = f"v{r['vnum']}" + (" ✓актуальная" if active else " ⊗устаревшая")
        if synth:
            vlabel += " (синт.)"
        net.add_node(vid, label=vlabel, shape="ellipse", color=vcolor,
                     font={"color": "#fff"},
                     title=f"CTV v{r['vnum']} · active={active} · synthetic={synth}",
                     x=0, y=y)
        net.add_edge(comp_node, vid,
                     color=("#43A047" if active else "#BDBDBD"),
                     title="HAS_VERSION" + (" (active)" if active else " (superseded)"))
        # TextUnit
        if r["text"]:
            tnode = f"txt:{vid}"
            net.add_node(tnode, label=(r["text"][:60] + "…"), shape="box",
                         color="#FFF8E1", font={"color": "#333", "size": 10},
                         title=r["text"], x=320, y=y)
            net.add_edge(vid, tnode, color="#FFB300", title="HAS_TEXT")
        # SUPERSEDES edge
        if r["prev_vid"]:
            net.add_edge(vid, r["prev_vid"], color="#7B1FA2", width=2,
                         title="SUPERSEDES")
        # Action node
        if r["aid"]:
            anode = f"act:{r['aid']}"
            net.add_node(anode, label=f"Изм: {r['op'] or 'amend'}", shape="diamond",
                         color="#E53935", font={"color": "#fff"},
                         title=f"Action {r['aid']} (op={r['op']})", x=0, y=y - 70)
            net.add_edge(anode, vid, color="#E53935", title="RESULTED_IN")
        y += 160

    try:
        html = net.generate_html(notebook=False)
    except Exception:
        html = net.generate_html()
    return html, rows


def render_benchmark_tab(ctx: dict) -> None:
    import json as _json
    from pathlib import Path as _Path
    import streamlit.components.v1 as components

    REPO = _Path(__file__).resolve().parent
    EXPLORER = REPO / "data" / "benchmark_synth" / "benchmark_explorer.json"

    st.header("🔬 Benchmark Explorer")
    st.caption(
        "Per-question deep dive: the question (RU + EN), ground truth, how it "
        "was extracted, the version graph (with outdated versions shown), and "
        "the comparison of each system's answer against the ground truth."
    )

    if not EXPLORER.exists():
        st.warning(
            "Enrichment file not found. Run "
            "`scripts/build_benchmark_explorer.py` to generate "
            "`data/benchmark_synth/benchmark_explorer.json` first."
        )
        return

    rows = _json.loads(EXPLORER.read_text(encoding="utf-8")).get("rows", [])
    if not rows:
        st.warning("No enriched rows yet.")
        return

    _src_emoji = {"synthetic": "🧪", "real_anchor": "📚"}
    _qt_label = {
        "temporal": "Current vs old version", "cross_reference": "Cross-doc ref",
        "topical_current": "What's the rule now", "syntactical": "Structure",
        "refusal": "Asks about deleted/absent",
    }

    # Filters — derive source options from the data actually present
    present_sources = sorted({r["source"] for r in rows})
    c1, c2 = st.columns([1, 1])
    src_filter = c1.selectbox("Source", ["all"] + present_sources,
                               format_func=lambda x: {"all": "All",
                                   "synthetic": "🧪 Synthetic",
                                   "real_anchor": "📚 Real anchor"}.get(x, x))
    types = sorted({r["question_type"] for r in rows})
    type_filter = c2.selectbox("Question type", ["all"] + types,
                                format_func=lambda x: "All" if x == "all"
                                else _qt_label.get(x, x))

    filtered = [
        r for r in rows
        if (src_filter == "all" or r["source"] == src_filter)
        and (type_filter == "all" or r["question_type"] == type_filter)
    ]
    # Correctness summary across the filtered set (by TAPIR score)
    def _status_of(r):
        tap = r.get("systems", {}).get("tapir")
        if not tap:
            return "na"
        sc = tap.get("score", 0.0)
        return "ok" if sc >= 0.67 else ("partial" if sc >= 0.34 else "wrong")
    counts = {"ok": 0, "partial": 0, "wrong": 0, "na": 0}
    for r in filtered:
        counts[_status_of(r)] += 1
    st.caption(
        f"{len(filtered)} of {len(rows)} questions match · TAPIR: "
        f"✅ {counts['ok']} correct · 🟡 {counts['partial']} partial · "
        f"❌ {counts['wrong']} wrong"
        + (f" · ⚪ {counts['na']} n/a" if counts['na'] else "")
        + "  (✅ score≥0.67 · 🟡 0.34–0.66 · ❌ <0.34)"
    )
    if not filtered:
        return

    def _tapir_status(r):
        """✅ correct / 🟡 partial / ❌ wrong / ⚪ n/a — based on TAPIR's score."""
        tap = r.get("systems", {}).get("tapir")
        if not tap:
            return "⚪"
        sc = tap.get("score", 0.0)
        if sc >= 0.67:
            return "✅"
        if sc >= 0.34:
            return "🟡"
        return "❌"

    def _opt_label(r):
        emoji = _src_emoji.get(r["source"], "")
        return f"{_tapir_status(r)} {emoji} {r['row_id']} · {r['question_ru'][:65]}"

    chosen = st.selectbox("Pick a question", filtered, format_func=_opt_label)
    if not chosen:
        return

    st.markdown("---")

    # Header badges
    b1, b2, b3 = st.columns(3)
    b1.metric("Source", "🧪 Synthetic" if chosen["source"] == "synthetic"
              else "📚 Real anchor")
    b2.metric("Type", _qt_label.get(chosen["question_type"], chosen["question_type"]))
    tgt = (f"{chosen['target_norm']} · {chosen['target_clause']}"
           if chosen["target_clause"] else chosen["target_norm"])
    b3.metric("Target", chosen["target_clause"] or "—")

    # Question + ground truth, bilingual
    st.subheader("Question")
    qc1, qc2 = st.columns(2)
    qc1.markdown(f"**🇷🇺 Russian**\n\n{chosen['question_ru']}")
    qc2.markdown(f"**🇬🇧 English**\n\n{chosen['question_en']}")

    st.subheader("Ground truth")
    gc1, gc2 = st.columns(2)
    gc1.markdown(f"**🇷🇺 Russian**\n\n{chosen['gold_ru']}")
    gc2.markdown(f"**🇬🇧 English**\n\n{chosen['gold_en']}")

    # Outdated trap
    for w in chosen.get("wrong_answers", []):
        if w["label"] == "wrong:outdated":
            with st.expander("⊗ Outdated / trap answer (a system returning this scores 0)"):
                st.markdown(f"**🇷🇺** {w['text_ru'][:600]}")
                if w.get("text_en"):
                    st.markdown(f"**🇬🇧** {w['text_en'][:600]}")

    # How extracted (bilingual)
    st.subheader("How this question was found")
    hc1, hc2 = st.columns(2)
    hc1.markdown(f"**🇷🇺 Russian**\n\n{chosen['how_extracted']}")
    if chosen.get("how_extracted_en"):
        hc2.markdown(f"**🇬🇧 English**\n\n{chosen['how_extracted_en']}")
    if chosen.get("change_type"):
        cc1, cc2 = st.columns(2)
        cc1.markdown(f"**Old text:**\n\n{chosen.get('old_text','') or '—'}")
        cc2.markdown(f"**New text:**\n\n{chosen.get('new_text','') or '—'}")

    # Version graph
    st.subheader("Version graph for the target clause")
    st.caption("Green = current (active) version · Grey = superseded (outdated) · "
               "Red diamond = the amendment (Изм / Action) · Purple = SUPERSEDES.")
    if chosen["target_norm"] and chosen["target_clause"]:
        try:
            html, vrows = _benchmark_version_graph_html(
                chosen["target_norm"], chosen["target_clause"])
            components.html(html, height=440, scrolling=False)
            with st.expander(f"Version details ({len(vrows)} versions)"):
                for v in vrows:
                    flag = "✓ active" if v["active"] else "⊗ superseded"
                    synth = " · synthetic" if v["synth"] else ""
                    st.markdown(f"**v{v['vnum']}** ({flag}{synth}) — "
                                f"{(v['text'] or '')[:300]}")
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not render version graph: {e}")
    else:
        st.caption("No specific target clause for this question.")

    # System comparison
    st.subheader("System results vs ground truth")
    sysd = chosen.get("systems", {})
    if sysd:
        table = []
        for sn in ("tapir", "dense_rag", "latest_only"):
            s = sysd.get(sn)
            if s:
                table.append({
                    "system": {"tapir": "TAPIR", "dense_rag": "Dense RAG",
                               "latest_only": "Latest-only"}.get(sn, sn),
                    "score": f"{s.get('score', 0):.2f}",
                    "raw": s.get("raw_score", 0),
                    "judge reason": (s.get("reason", "") or "")[:140],
                })
        st.dataframe(table, use_container_width=True, hide_index=True)

        with st.expander("Full system answers"):
            for sn in ("tapir", "dense_rag", "latest_only"):
                s = sysd.get(sn)
                if s:
                    st.markdown(f"**{sn}** (score {s.get('score',0):.2f}):")
                    st.markdown(f"> {s.get('answer','')[:600]}")
                    st.markdown("")

    # Analysis (bilingual)
    if chosen.get("analysis"):
        st.subheader("Analysis — TAPIR vs ground truth")
        ac1, ac2 = st.columns(2)
        ac1.markdown(f"**🇷🇺 Russian**\n\n{chosen['analysis']}")
        if chosen.get("analysis_en"):
            ac2.markdown(f"**🇬🇧 English**\n\n{chosen['analysis_en']}")


def render_legalbench_tab(ctx: dict) -> None:
    """External retrieval-validity result: TAPIR's retrieval on LegalBench-RAG."""
    import pandas as pd

    st.header("⚖️ LegalBench-RAG — external retrieval validity")
    st.caption("Does our retrieval generalise beyond the Russian СП corpus? We "
               "run our embedding retrieval on a standard, expert-annotated "
               "English legal-IR benchmark and compare to the published baseline.")

    st.markdown(
        "**What this tests (and what it doesn't).** "
        "[LegalBench-RAG](https://github.com/zeroentropy-ai/legalbenchrag) "
        "(Pipitone & Houir Alami, 2024) evaluates the **retrieval step** of legal "
        "RAG: 6,889 expert-annotated queries over 714 documents (CUAD, MAUD, "
        "ContractNLI, PrivacyQA), scored by **character-level recall/precision** "
        "against exact gold spans. It has **no document versions**, so it "
        "exercises only our *retrieval* subsystem — **not** the temporal-graph "
        "contribution (that is validated separately). We run the **mini** split "
        "(194 queries/dataset, 776 total)."
    )

    st.subheader("Headline — same embedder as the paper, at-parity-or-better")
    st.markdown(
        "Holding the embedder fixed at the paper's exact "
        "`text-embedding-3-large` (RCTS chunking, **no reranker**), our pipeline "
        "**matches or beats** the published numbers on every dataset, and the "
        "hierarchical boost reaches **recall@64 = 0.715** vs the paper's 0.622 "
        "average — beating them outright on ContractNLI, MAUD, and CUAD."
    )
    per_ds = pd.DataFrame([
        {"Dataset": "PrivacyQA",   "Ours hier (recall@64)": 0.834, "Paper (recall@64)": 0.842},
        {"Dataset": "ContractNLI", "Ours hier (recall@64)": 0.846, "Paper (recall@64)": 0.617},
        {"Dataset": "MAUD",        "Ours hier (recall@64)": 0.366, "Paper (recall@64)": 0.283},
        {"Dataset": "CUAD",        "Ours hier (recall@64)": 0.816, "Paper (recall@64)": 0.747},
        {"Dataset": "AVERAGE",     "Ours hier (recall@64)": 0.715, "Paper (recall@64)": 0.622},
    ])
    st.dataframe(per_ds, width="stretch", hide_index=True)
    st.caption("Same embedder (text-embedding-3-large), same chunking, no reranker. "
               "Caveat: the mini split (sorted-by-document, 72 docs) has fewer "
               "distractors than the full 6,889-query benchmark, inflating absolute "
               "recall for everyone — so read this as at-parity, not new SOTA.")

    st.subheader("The embedding model is the dominant factor (recall@64)")
    st.markdown(
        "Same pipeline + chunking (RCTS, 500 chars), same mini split — only the "
        "embedder changes. Absolute recall is **embedder-bound**, but the "
        "hierarchical boost helps at every tier (and *most* where the embedder is "
        "weakest):"
    )
    by_model = pd.DataFrame([
        {"Embedding model": "MiniLM-L12 (our СП model)", "dim": 384,  "access": "open/local",
         "flat recall@64": 0.257, "hier recall@64": 0.301, "hier lift": "+17%"},
        {"Embedding model": "e5-large-v2",               "dim": 1024, "access": "open/local",
         "flat recall@64": 0.536, "hier recall@64": 0.570, "hier lift": "+6%"},
        {"Embedding model": "text-embedding-3-large",    "dim": 3072, "access": "OpenAI API",
         "flat recall@64": 0.673, "hier recall@64": 0.715, "hier lift": "+6%"},
        {"Embedding model": "paper (3-large + RCTS)",     "dim": 3072, "access": "—",
         "flat recall@64": None,  "hier recall@64": 0.622, "hier lift": "—"},
    ])
    st.dataframe(by_model, width="stretch", hide_index=True)
    st.caption("MiniLM → e5 → 3-large roughly doubles then lifts recall again; the "
               "pipeline/hierarchy is the constant. The weaker the embedder, the "
               "bigger the relative hier gain (MiniLM +17% vs +6%).")

    st.subheader("Hierarchy helps — flat vs hierarchical, same model & chunks")
    st.markdown(
        "Ablation of our hierarchical **doc-context boost** "
        "(`score = chunk_cos + α·doc_cos`, α=0.15) against flat dense retrieval, "
        "with the **identical** embedding model and chunks — so the delta is "
        "purely the hierarchy signal. Shown for both embedders (776 queries):"
    )
    st.markdown("**text-embedding-3-large** (paper's embedder):")
    abl = pd.DataFrame([
        {"k": 8,  "flat recall": 0.314, "hier recall": 0.333},
        {"k": 16, "flat recall": 0.435, "hier recall": 0.464},
        {"k": 32, "flat recall": 0.552, "hier recall": 0.584},
        {"k": 64, "flat recall": 0.673, "hier recall": 0.715},
    ])
    st.dataframe(abl, width="stretch", hide_index=True)
    try:
        st.line_chart(abl.set_index("k")[["flat recall", "hier recall"]])
    except Exception:
        pass
    st.markdown("**intfloat/e5-large-v2** (open model — fully reproducible, no API):")
    abl_e5 = pd.DataFrame([
        {"k": 8,  "flat recall": 0.246, "hier recall": 0.257},
        {"k": 16, "flat recall": 0.332, "hier recall": 0.356},
        {"k": 32, "flat recall": 0.436, "hier recall": 0.460},
        {"k": 64, "flat recall": 0.536, "hier recall": 0.570},
    ])
    st.dataframe(abl_e5, width="stretch", hide_index=True)
    st.caption("The hierarchical boost gives a consistent recall lift at every k "
               "with BOTH embedders — the mechanism generalises beyond the СП "
               "corpus and is independent of the embedding model.")

    with st.expander("Honest caveats & how to reproduce"):
        st.markdown(
            "- **Cleanest claims:** (1) the hier-vs-flat **lift** (identical "
            "model+chunks, no confound); (2) **at-parity-or-better** with the "
            "paper using *their* embedder. Read absolute parity with care — the "
            "mini split has fewer distractor docs than the full benchmark.\n"
            "- This validates **retrieval only**; the temporal-graph claim is a "
            "separate test (real Изм amendments / version-aware questions).\n"
            "- Absolute recall is **embedder-bound** (MiniLM≈0.17 → e5≈0.57 → "
            "3-large≈0.72 @ recall@64); the **pipeline/hierarchy** is the constant "
            "that helps across all of them.\n"
            "- Next: confirm on the full 6,889-query benchmark.\n"
            "- Reproduce: `python scripts/legalbench_rag_spike.py --per-bench 194 "
            "--model openai:text-embedding-3-large` (or `intfloat/e5-large-v2`). "
            "Full method + numbers in `docs/LEGALBENCH_RAG_SPIKE.md`."
        )


def main() -> None:
    ctx = render_sidebar()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🕸️ Graph Explorer",
        "🔍 TAPIR Query",
        "📄 Document Inspector",
        "📖 Story",
        "🔬 Benchmark Explorer",
        "⚖️ LegalBench-RAG",
    ])
    with tab1:
        render_graph_tab(ctx)
    with tab2:
        render_query_tab(ctx)
    with tab3:
        render_inspect_tab(ctx)
    with tab4:
        render_story_tab(ctx)
    with tab5:
        render_benchmark_tab(ctx)
    with tab6:
        render_legalbench_tab(ctx)


if __name__ == "__main__":
    main()
