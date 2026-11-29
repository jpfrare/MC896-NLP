"""Self-contained interactive HTML/SVG Knowledge Graph renderer.

Works completely offline (zero external CDN or library dependencies) inside
Streamlit's `components.v1.html(...)` or as a standalone HTML export, while
keeping a clean single-function boundary so `ana`'s P2 visualization can be
plugged in anytime if desired.
"""

from __future__ import annotations

import html
import json
from typing import Any

try:
    from .models import CaseGraph
except ImportError:
    from models import CaseGraph

NODE_COLORS: dict[str, str] = {
    "PATIENT": "#2563eb",
    "SYMPTOM": "#d97706",
    "HISTORY": "#f97316",
    "PROCEDURE": "#7c3aed",
    "FINDING": "#059669",
    "VALUE": "#0891b2",
    "DIAGNOSIS": "#dc2626",
    "MEDICATION": "#db2777",
    "TREATMENT": "#e11d48",
    "CONTEXT": "#64748b",
}

_LAYER_ORDER: dict[str, int] = {
    "PATIENT": 0,
    "CONTEXT": 0,
    "SYMPTOM": 1,
    "HISTORY": 1,
    "PROCEDURE": 2,
    "FINDING": 3,
    "VALUE": 3,
    "DIAGNOSIS": 4,
    "MEDICATION": 4,
    "TREATMENT": 4,
}


def build_render_payload(
    graph: CaseGraph,
    unlocked_ids: set[str],
    node_statuses: dict[str, str] | None = None,
    reveal_all: bool = False,
) -> dict[str, Any]:
    """Build JSON-serializable nodes and edges for progressive or debrief rendering."""
    visible_ids = set(graph.nodes.keys()) if reveal_all else set(unlocked_ids)
    statuses = node_statuses or {}

    nodes_out: list[dict[str, Any]] = []
    by_layer: dict[int, list[str]] = {}

    for nid, node in graph.nodes.items():
        if nid not in visible_ids:
            continue
        layer = _LAYER_ORDER.get(node.type, 2)
        by_layer.setdefault(layer, []).append(nid)

    positions: dict[str, tuple[float, float]] = {}
    layer_x = {0: 95, 1: 270, 2: 470, 3: 660, 4: 850}
    for layer, nids in by_layer.items():
        x = layer_x.get(layer, 470)
        count = len(nids)
        spacing = max(56, min(95, 420 // max(1, count)))
        start_y = max(55, 250 - ((count - 1) * spacing) / 2)
        for idx, nid in enumerate(nids):
            positions[nid] = (x, start_y + idx * spacing)

    for nid, node in graph.nodes.items():
        if nid not in visible_ids:
            continue
        x, y = positions[nid]
        status = statuses.get(nid, "unlocked")
        nodes_out.append({
            "id": nid,
            "type": node.type,
            "text": node.display_text(),
            "short_text": node.text,
            "color": NODE_COLORS.get(node.type, "#475569"),
            "status": status,
            "attrs": node.attrs,
            "x": x,
            "y": y,
        })

    edges_out: list[dict[str, Any]] = []
    for edge in graph.edges:
        if edge.source in visible_ids and edge.target in visible_ids:
            edges_out.append({
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "attrs": edge.attrs,
                "missed": (
                    reveal_all
                    and (
                        statuses.get(edge.source) == "missed"
                        or statuses.get(edge.target) == "missed"
                    )
                ),
            })

    return {"nodes": nodes_out, "edges": edges_out, "reveal_all": reveal_all}


def render_graph_html(
    graph: CaseGraph,
    unlocked_ids: set[str],
    node_statuses: dict[str, str] | None = None,
    reveal_all: bool = False,
    height: int = 540,
) -> str:
    """Return a standalone interactive SVG/JS HTML snippet for the KG."""
    payload = build_render_payload(graph, unlocked_ids, node_statuses=node_statuses, reveal_all=reveal_all)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    legend_items = "".join(
        f'<span class="leg-item"><span class="dot" style="background:{color}"></span>{html.escape(ntype)}</span>'
        for ntype, color in NODE_COLORS.items()
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; background: #0f172a; color: #e2e8f0; }}
  .wrap {{ display: flex; flex-direction: column; height: {height}px; border: 1px solid #1e293b; border-radius: 10px; overflow: hidden; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 8px 12px; background: #1e293b; font-size: 11px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 4px; color: #cbd5e1; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .stage {{ position: relative; flex: 1; background: radial-gradient(circle at top left, #172554 0%, #0f172a 65%); overflow: hidden; }}
  svg {{ width: 100%; height: 100%; cursor: grab; user-select: none; }}
  svg:active {{ cursor: grabbing; }}
  .inspector {{ padding: 8px 12px; background: #0b1120; border-top: 1px solid #1e293b; font-size: 12px; min-height: 54px; max-height: 92px; overflow-y: auto; }}
  .hint {{ color: #94a3b8; font-size: 11px; margin-left: auto; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 600; margin-right: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="toolbar">
    {legend_items}
    <span class="hint">Drag nodes • Scroll/wheel to zoom • Click node or edge to inspect</span>
  </div>
  <div class="stage">
    <svg id="kg-svg" viewBox="0 0 980 500">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
        </marker>
        <marker id="arrow-missed" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
        </marker>
      </defs>
      <g id="viewport"></g>
    </svg>
  </div>
  <div class="inspector" id="inspector">
    <span style="color:#94a3b8;">Click any node or edge to inspect its type, evidence, values, and attributes.</span>
  </div>
</div>
<script>
const DATA = {data_json};
const svg = document.getElementById("kg-svg");
const vp = document.getElementById("viewport");
const inspector = document.getElementById("inspector");

const nodeMap = {{}};
DATA.nodes.forEach(n => nodeMap[n.id] = n);

let scale = 1.0, panX = 0, panY = 0;
let dragNode = null, panning = false, startX = 0, startY = 0;

function esc(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

function showInspector(title, badgeColor, bodyHtml) {{
  inspector.innerHTML = `<span class="badge" style="background:${{badgeColor}};color:#fff">${{esc(title)}}</span>` + bodyHtml;
}}

function formatAttrs(attrs) {{
  const entries = Object.entries(attrs || {{}});
  if (!entries.length) return '<span style="color:#64748b"> (no extra attributes)</span>';
  return entries.map(([k, v]) => ` <b>${{esc(k)}}:</b> ${{esc(v)}}`).join(" • ");
}}

function trunc(s, n) {{
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}}

function render() {{
  vp.setAttribute("transform", `translate(${{panX}},${{panY}}) scale(${{scale}})`);
  vp.innerHTML = "";

  // Draw edges
  DATA.edges.forEach((e, idx) => {{
    const s = nodeMap[e.source], t = nodeMap[e.target];
    if (!s || !t) return;
    const dx = t.x - s.x, dy = t.y - s.y;
    const len = Math.hypot(dx, dy) || 1;
    const r = 22;
    const x1 = s.x + (dx / len) * r, y1 = s.y + (dy / len) * r;
    const x2 = t.x - (dx / len) * (r + 5), y2 = t.y - (dy / len) * (r + 5);
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - 10;

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.style.cursor = "pointer";

    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", `M ${{x1}} ${{y1}} Q ${{mx}} ${{my}} ${{x2}} ${{y2}}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", e.missed ? "#475569" : "#64748b");
    path.setAttribute("stroke-width", e.missed ? "1.3" : "1.8");
    if (e.missed) path.setAttribute("stroke-dasharray", "4 3");
    path.setAttribute("marker-end", e.missed ? "url(#arrow-missed)" : "url(#arrow)");

    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", mx);
    label.setAttribute("y", my);
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("fill", e.missed ? "#64748b" : "#94a3b8");
    label.setAttribute("font-size", "9");
    label.textContent = e.relation;

    g.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      showInspector(e.relation, "#334155", `<b>${{esc(s.text)}}</b> → <b>${{esc(t.text)}}</b><br>${{formatAttrs(e.attrs)}}`);
    }});

    g.appendChild(path);
    g.appendChild(label);
    vp.appendChild(g);
  }});

  // Draw nodes
  DATA.nodes.forEach(n => {{
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const titleEl = document.createElementNS("http://www.w3.org/2000/svg", "title");
    titleEl.textContent = n.text;
    g.appendChild(titleEl);
    g.style.cursor = "pointer";
    const isMissed = n.status === "missed";

    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", n.x);
    circle.setAttribute("cy", n.y);
    circle.setAttribute("r", 17);
    circle.setAttribute("fill", n.color);
    circle.setAttribute("fill-opacity", isMissed ? "0.35" : "0.92");
    circle.setAttribute("stroke", isMissed ? "#94a3b8" : "#f8fafc");
    circle.setAttribute("stroke-width", (n.status === "target_diagnosis" || n.status === "target_treatment") ? "3" : "1.5");
    if (isMissed) circle.setAttribute("stroke-dasharray", "3 2");

    const tag = document.createElementNS("http://www.w3.org/2000/svg", "text");
    tag.setAttribute("x", n.x);
    tag.setAttribute("y", n.y + 3);
    tag.setAttribute("text-anchor", "middle");
    tag.setAttribute("fill", "#ffffff");
    tag.setAttribute("font-size", "8.5");
    tag.setAttribute("font-weight", "700");
    tag.textContent = n.type.slice(0, 4);

    const lbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
    lbl.setAttribute("x", n.x);
    lbl.setAttribute("y", n.y + 30);
    lbl.setAttribute("text-anchor", "middle");
    lbl.setAttribute("fill", isMissed ? "#94a3b8" : "#f1f5f9");
    lbl.setAttribute("font-size", "10.5");
    lbl.textContent = trunc(n.short_text || n.text, 22);

    g.addEventListener("mousedown", (ev) => {{
      ev.stopPropagation();
      dragNode = n;
      startX = ev.clientX;
      startY = ev.clientY;
    }});
    g.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      const st = n.status && n.status !== "unlocked" ? ` [<i>${{esc(n.status)}}</i>]` : "";
      showInspector(n.type, n.color, `<b>${{esc(n.text)}}</b>${{st}}<br>${{formatAttrs(n.attrs)}}`);
    }});

    g.appendChild(circle);
    g.appendChild(tag);
    g.appendChild(lbl);
    vp.appendChild(g);
  }});
}}

svg.addEventListener("mousedown", (ev) => {{
  panning = true;
  startX = ev.clientX;
  startY = ev.clientY;
}});

window.addEventListener("mousemove", (ev) => {{
  if (dragNode) {{
    dragNode.x += (ev.clientX - startX) / scale;
    dragNode.y += (ev.clientY - startY) / scale;
    startX = ev.clientX;
    startY = ev.clientY;
    render();
  }} else if (panning) {{
    panX += ev.clientX - startX;
    panY += ev.clientY - startY;
    startX = ev.clientX;
    startY = ev.clientY;
    render();
  }}
}});

window.addEventListener("mouseup", () => {{ dragNode = null; panning = false; }});

svg.addEventListener("wheel", (ev) => {{
  ev.preventDefault();
  const factor = ev.deltaY < 0 ? 1.08 : 0.92;
  scale = Math.min(2.5, Math.max(0.45, scale * factor));
  render();
}}, {{ passive: false }});

if (DATA.nodes.length) {{
  const maxY = Math.max(...DATA.nodes.map(n => n.y)) + 60;
  if (maxY > 500) {{
    scale = Math.max(0.45, 480 / maxY);
  }}
}}

render();
</script>
</body>
</html>
"""
