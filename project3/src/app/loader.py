"""Format-agnostic loader/adapter for Virtual Patient clinical graphs.

Translates different possible input formats (mock/internal JSON, pipeline
CSV folders `nodes.csv` + `edges.csv`, or single-case `gold_v2`-style JSON)
into `dict[str, CaseGraph]`, joining MultiCaRe metadata when available.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .models import CaseGraph, KGEdge, KGNode
except ImportError:
    from models import CaseGraph, KGEdge, KGNode

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
MULTICARE_DIR = PROJECT_ROOT / "data" / "raw" / "multiCare"
SPLITS_PATH = PROJECT_ROOT / "data" / "gold_v2" / "splits.csv"
GRAPHS_DIR = PROJECT_ROOT / "data" / "processed" / "graphs"
MOCK_CASES_PATH = APP_DIR / "mock_cases.json"

_CORE_NODE_KEYS = {"case_id", "node_id", "id", "type", "label", "text", "mention", "name"}
_CORE_EDGE_KEYS = {"case_id", "source_id", "source", "from", "target_id", "target", "to", "relation", "type", "rel"}


def _clean_attrs(raw: dict[str, Any], excluded_keys: set[str]) -> dict[str, Any]:
    """Keep only non-empty optional attributes."""
    attrs: dict[str, Any] = {}
    for k, v in raw.items():
        if k in excluded_keys or v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        attrs[k] = v
    return attrs


def _parse_list_field(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw or raw == "[]":
        return []
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            inner = raw[1:-1]
            return [x.strip(" '\"") for x in inner.split(",") if x.strip(" '\"")]
    return [raw]


def load_multicare_metadata(
    multicare_dir: Path = MULTICARE_DIR,
    splits_path: Path = SPLITS_PATH,
) -> dict[str, dict[str, Any]]:
    """Load case demographics, splits, and publication metadata keyed by case_id."""
    splits: dict[str, str] = {}
    if splits_path.exists():
        with splits_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                splits[row["case_id"]] = row.get("split", "")

    articles: dict[str, dict[str, Any]] = {}
    meta_file = multicare_dir / "metadata.csv"
    if meta_file.exists():
        with meta_file.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                articles[row["article_id"]] = {
                    "title": row.get("title", ""),
                    "journal": row.get("journal", ""),
                    "year": row.get("year", ""),
                    "link": row.get("link", ""),
                    "doi": row.get("doi", ""),
                    "major_mesh_terms": _parse_list_field(row.get("major_mesh_terms", "")),
                    "keywords": _parse_list_field(row.get("keywords", "")),
                }

    out: dict[str, dict[str, Any]] = {}
    cases_file = multicare_dir / "cases.csv"
    if cases_file.exists():
        with cases_file.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cid = row["case_id"]
                aid = row.get("article_id") or cid.split("_")[0]
                art = articles.get(aid, {})
                out[cid] = {
                    "case_id": cid,
                    "article_id": aid,
                    "age": row.get("age", ""),
                    "gender": row.get("gender", ""),
                    "case_text": row.get("case_text", ""),
                    "split": splits.get(cid, ""),
                    **art,
                }
    return out


def _attach_metadata(graphs: dict[str, CaseGraph], meta_by_case: dict[str, dict[str, Any]]) -> None:
    for cid, graph in graphs.items():
        if cid in meta_by_case:
            merged = dict(meta_by_case[cid])
            merged.update(graph.metadata)
            graph.metadata = merged


def _normalize_node(raw: dict[str, Any], idx: int) -> KGNode:
    nid = str(raw.get("node_id") or raw.get("id") or f"n{idx}")
    ntype = str(raw.get("type") or raw.get("label") or "FINDING").strip().upper()
    text = str(raw.get("text") or raw.get("mention") or raw.get("name") or nid).strip()
    nested = raw.get("attrs") if isinstance(raw.get("attrs"), dict) else {}
    attrs = {**_clean_attrs(raw, _CORE_NODE_KEYS | {"attrs"}), **nested}
    return KGNode(id=nid, type=ntype, text=text, attrs=attrs)


def _normalize_edge(raw: dict[str, Any]) -> KGEdge | None:
    src = raw.get("source_id") or raw.get("source") or raw.get("from")
    tgt = raw.get("target_id") or raw.get("target") or raw.get("to")
    rel = raw.get("relation") or raw.get("type") or raw.get("rel")
    if not src or not tgt or not rel:
        return None
    nested = raw.get("attrs") if isinstance(raw.get("attrs"), dict) else {}
    attrs = {**_clean_attrs(raw, _CORE_EDGE_KEYS | {"attrs"}), **nested}
    return KGEdge(source=str(src), target=str(tgt), relation=str(rel).strip().upper(), attrs=attrs)


def _case_from_dict(payload: dict[str, Any], fallback_id: str = "case_1") -> CaseGraph:
    cid = str(payload.get("case_id") or fallback_id)
    raw_nodes = payload.get("nodes") or payload.get("entities") or []
    raw_edges = payload.get("edges") or payload.get("relations") or []

    nodes: dict[str, KGNode] = {}
    for idx, item in enumerate(raw_nodes, start=1):
        node = _normalize_node(item, idx)
        nodes[node.id] = node

    edges: list[KGEdge] = []
    for item in raw_edges:
        edge = _normalize_edge(item)
        if edge and edge.source in nodes and edge.target in nodes:
            edges.append(edge)

    meta = dict(payload.get("metadata") or {})
    if "text" in payload and "case_text" not in meta:
        meta["case_text"] = payload["text"]
    if "split" in payload and "split" not in meta:
        meta["split"] = payload["split"]
    return CaseGraph(case_id=cid, nodes=nodes, edges=edges, metadata=meta)


def load_from_json_payload(payload: Any, meta_by_case: dict[str, dict[str, Any]] | None = None) -> dict[str, CaseGraph]:
    """Load internal JSON or gold_v2-style JSON (single case, list of cases, or {cases: [...]})."""
    if isinstance(payload, dict) and "cases" in payload and isinstance(payload["cases"], list):
        items = payload["cases"]
    elif isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = [payload]
    else:
        raise ValueError("Unsupported JSON payload for case graphs.")

    graphs: dict[str, CaseGraph] = {}
    for idx, item in enumerate(items, start=1):
        g = _case_from_dict(item, fallback_id=f"case_{idx}")
        graphs[g.case_id] = g

    if meta_by_case:
        _attach_metadata(graphs, meta_by_case)
    return graphs


def load_from_csv_rows(
    node_rows: list[dict[str, Any]],
    edge_rows: list[dict[str, Any]],
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Load standard schema.py CSV rows (or similar CSV dicts) into CaseGraph objects."""
    graphs: dict[str, CaseGraph] = {}

    for idx, row in enumerate(node_rows, start=1):
        cid = str(row.get("case_id") or "case_1")
        graph = graphs.setdefault(cid, CaseGraph(case_id=cid))
        node = _normalize_node(row, idx)
        graph.nodes[node.id] = node

    for row in edge_rows:
        cid = str(row.get("case_id") or "case_1")
        graph = graphs.get(cid)
        if not graph:
            continue
        edge = _normalize_edge(row)
        if edge and edge.source in graph.nodes and edge.target in graph.nodes:
            graph.edges.append(edge)

    if meta_by_case:
        _attach_metadata(graphs, meta_by_case)
    return graphs


def load_from_csv_folder(
    folder: Path,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Load `nodes.csv` and `edges.csv` from a pipeline output folder."""
    nodes_path = folder / "nodes.csv"
    edges_path = folder / "edges.csv"
    if not nodes_path.exists() or not edges_path.exists():
        raise FileNotFoundError(f"Expected nodes.csv and edges.csv in {folder}")

    with nodes_path.open(newline="", encoding="utf-8") as f:
        node_rows = list(csv.DictReader(f))
    with edges_path.open(newline="", encoding="utf-8") as f:
        edge_rows = list(csv.DictReader(f))
    return load_from_csv_rows(node_rows, edge_rows, meta_by_case=meta_by_case)


def load_graphs_from_path(
    source: Path | str,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Auto-detect whether `source` is a CSV folder or a JSON file and load CaseGraphs."""
    path = Path(source)
    if meta_by_case is None:
        meta_by_case = load_multicare_metadata()

    if path.is_dir():
        return load_from_csv_folder(path, meta_by_case=meta_by_case)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return load_from_json_payload(payload, meta_by_case=meta_by_case)
    raise ValueError(f"Unsupported graph source: {path}")


def discover_graph_sources() -> dict[str, Path]:
    """Discover built-in mock cases and any generated pipeline graph folders."""
    sources: dict[str, Path] = {}
    if MOCK_CASES_PATH.exists():
        sources["Demo Mock Cases (3 dev cases)"] = MOCK_CASES_PATH
    if GRAPHS_DIR.exists():
        for child in sorted(GRAPHS_DIR.iterdir()):
            if child.is_dir() and (child / "nodes.csv").exists() and (child / "edges.csv").exists():
                sources[f"Pipeline: {child.name}"] = child
    return sources
