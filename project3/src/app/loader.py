"""Format-agnostic loader/adapter for Virtual Patient clinical graphs.

Translates different possible input formats into `dict[str, CaseGraph]`:
- mock/internal JSON (nodes + edges arrays)
- MACCROBAT JSON (entities + relations arrays)
- gold_v2-style JSON (single-case or multi-case)
- JSONL with one case object per line (e.g., `structured` / `output` payload)
- pipeline CSV folder with `nodes.csv` + `edges.csv`
- pipeline CSV folder with per-case `{case_id}.csv` triplet files
- single triplet CSV with columns:
      doc_id, e1_text, e1_type, e2_text, e2_type, intermediate_text, relation_label
    (rows with NOT_ENTITY or NO_RELATION are skipped)

All formats join MultiCaRe metadata when available.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

try:
    from .consolidate import consolidate_maccrobat_graph, is_maccrobat_graph
    from .models import CaseGraph, KGEdge, KGNode
except ImportError:
    from consolidate import consolidate_maccrobat_graph, is_maccrobat_graph
    from models import CaseGraph, KGEdge, KGNode

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]
MULTICARE_DIR = PROJECT_ROOT / "data" / "raw" / "multiCare"
GRAPHS_DIR = PROJECT_ROOT / "data" / "processed" / "graphs"
MOCK_CASES_PATH = APP_DIR / "mock_cases.json"
EXAMPLE_INPUT_PATH = APP_DIR / "input_example.json"

_CORE_NODE_KEYS = {"case_id", "node_id", "id", "type", "label", "text", "mention", "name"}
_CORE_EDGE_KEYS = {"case_id", "source_id", "source", "from", "target_id", "target", "to", "relation", "type", "rel"}

# Maps MACCROBAT (and similar clinical NER) labels onto the simulator's canonical types
# while keeping the original type in attrs["raw_type"].
_TYPE_ALIASES: dict[str, str] = {
    "PATIENT": "PATIENT",
    "AGE": "PATIENT",
    "SEX": "PATIENT",
    "SUBJECT": "PATIENT",
    "PERSONAL_BACKGROUND": "PATIENT",
    "OCCUPATION": "PATIENT",
    "SYMPTOM": "SYMPTOM",
    "SIGN_SYMPTOM": "SYMPTOM",
    "DIAGNOSIS": "DIAGNOSIS",
    "DISEASE_DISORDER": "DIAGNOSIS",
    "FINDING": "FINDING",
    "PROCEDURE": "PROCEDURE",
    "DIAGNOSTIC_PROCEDURE": "PROCEDURE",
    "TREATMENT": "TREATMENT",
    "THERAPEUTIC_PROCEDURE": "TREATMENT",
    "MEDICATION": "MEDICATION",
    "VALUE": "VALUE",
    "LAB_VALUE": "VALUE",
    "DOSAGE": "VALUE",
    "SEVERITY": "VALUE",
    "DURATION": "VALUE",
    "FREQUENCY": "VALUE",
    "QUANTITATIVE_CONCEPT": "VALUE",
    "QUALITATIVE_CONCEPT": "VALUE",
    "DISTANCE": "VALUE",
    "VOLUME": "VALUE",
    "MASS": "VALUE",
    "HEIGHT": "VALUE",
    "WEIGHT": "VALUE",
    "AREA": "VALUE",
    "ADMINISTRATION": "VALUE",
    "HISTORY": "HISTORY",
    "FAMILY_HISTORY": "HISTORY",
    "CONTEXT": "CONTEXT",
    "CLINICAL_EVENT": "CONTEXT",
    "NONBIOLOGICAL_LOCATION": "CONTEXT",
    "BIOLOGICAL_STRUCTURE": "CONTEXT",
    "DETAILED_DESCRIPTION": "CONTEXT",
    "DATE": "CONTEXT",
    "TIME": "CONTEXT",
    "OUTCOME": "CONTEXT",
    "SHAPE": "CONTEXT",
    "COLOR": "CONTEXT",
    "TEXTURE": "CONTEXT",
    "ACTIVITY": "CONTEXT",
    "BIOLOGICAL_ATTRIBUTE": "CONTEXT",
    "COREFERENCE": "CONTEXT",
    "OTHER_EVENT": "CONTEXT",
    "OTHER_ENTITY": "CONTEXT",
}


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
) -> dict[str, dict[str, Any]]:
    """Load case demographics and publication metadata keyed by case_id."""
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
    raw_type = str(raw.get("type") or raw.get("label") or "FINDING").strip().upper()
    ntype = _TYPE_ALIASES.get(raw_type, raw_type)
    text = str(raw.get("text") or raw.get("mention") or raw.get("name") or nid).strip()
    nested = raw.get("attrs") if isinstance(raw.get("attrs"), dict) else {}
    attrs = {**_clean_attrs(raw, _CORE_NODE_KEYS | {"attrs"}), **nested}
    if raw_type != ntype and "raw_type" not in attrs:
        attrs["raw_type"] = raw_type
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
    if isinstance(payload.get("structured"), dict):
        inner = payload["structured"]
    elif isinstance(payload.get("output"), dict):
        inner = payload["output"]
    else:
        inner = payload

    raw_nodes = inner.get("nodes") or inner.get("entities") or []
    raw_edges = inner.get("edges") or inner.get("relations") or []

    nodes: dict[str, KGNode] = {}
    for idx, item in enumerate(raw_nodes, start=1):
        if not isinstance(item, dict):
            continue
        if not (item.get("text") or item.get("mention") or item.get("name")):
            continue
        node = _normalize_node(item, idx)
        nodes[node.id] = node

    overlap_groups = inner.get("overlap_groups") or payload.get("overlap_groups")
    if isinstance(overlap_groups, list):
        for g_idx, group in enumerate(overlap_groups, start=1):
            if not isinstance(group, list):
                continue
            for nid in group:
                if str(nid) in nodes:
                    nodes[str(nid)].attrs.setdefault("overlap_groups", []).append(g_idx)

    edges: list[KGEdge] = []
    for item in raw_edges:
        edge = _normalize_edge(item)
        if edge and edge.source in nodes and edge.target in nodes:
            edges.append(edge)

    meta = dict(payload.get("metadata") or {})
    if "text" in payload and "case_text" not in meta:
        meta["case_text"] = payload["text"]
    if isinstance(overlap_groups, list):
        meta["overlap_groups"] = overlap_groups
        
    graph = CaseGraph(case_id=cid, nodes=nodes, edges=edges, metadata=meta)
    if is_maccrobat_graph(graph):
        graph = consolidate_maccrobat_graph(graph)
    return graph


def _looks_like_single_case(payload: dict[str, Any]) -> bool:
    return any(k in payload for k in ("nodes", "entities", "edges", "relations", "output", "structured"))


def load_from_json_payload(payload: Any, meta_by_case: dict[str, dict[str, Any]] | None = None) -> dict[str, CaseGraph]:
    """Load internal JSON, MACCROBAT JSON, or gold_v2 JSON (single, list, {cases}, or {case_id: {...}})."""
    items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(payload, dict) and "cases" in payload and isinstance(payload["cases"], list):
        items = [(str(item.get("case_id") or f"case_{i}"), item) for i, item in enumerate(payload["cases"], start=1)]
    elif isinstance(payload, list):
        items = [(str(item.get("case_id") or f"case_{i}"), item) for i, item in enumerate(payload, start=1)]
    elif isinstance(payload, dict) and _looks_like_single_case(payload):
        items = [(str(payload.get("case_id") or "case_1"), payload)]
    elif isinstance(payload, dict) and payload and all(isinstance(v, dict) for v in payload.values()):
        items = [(str(k), v) for k, v in payload.items()]
    else:
        raise ValueError("Unsupported JSON payload for case graphs.")

    graphs: dict[str, CaseGraph] = {}
    for fallback_cid, item in items:
        g = _case_from_dict(item, fallback_id=fallback_cid)
        graphs[g.case_id] = g

    if meta_by_case:
        _attach_metadata(graphs, meta_by_case)
    return graphs


def load_from_jsonl(
    path: Path,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Load a JSONL file with one case object per line."""
    graphs: dict[str, CaseGraph] = {}
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object on line {idx} of {path}")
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


def load_from_triplet_csv(
    path: Path,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
    default_case_id: str | None = None,
) -> dict[str, CaseGraph]:
    """Load a triplet-style CSV file into CaseGraph objects."""
    graphs: dict[str, CaseGraph] = {}
    fallback_cid = default_case_id or path.stem or "case_1"

    if default_case_id:
        graphs[default_case_id] = CaseGraph(case_id=default_case_id)

    _node_key: dict[tuple[str, str, str], str] = {}
    _node_counters: dict[str, int] = {}

    def _get_or_create_node(cid: str, text: str, raw_type: str) -> str:
        canon = _TYPE_ALIASES.get(raw_type.upper(), raw_type.upper())
        key = (cid, text.lower().strip(), canon)
        if key in _node_key:
            return _node_key[key]

        _node_counters[cid] = _node_counters.get(cid, 0) + 1
        nid = f"n{_node_counters[cid]}"
        _node_key[key] = nid
        graph = graphs[cid]
        node = KGNode(
            id=nid,
            type=canon,
            text=text.strip(),
            attrs={"raw_type": raw_type.upper()} if raw_type.upper() != canon else {},
        )
        graph.nodes[nid] = node
        return nid

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = (row.get("doc_id") or "").strip() or fallback_cid
            e1_text = (row.get("e1_text") or "").strip()
            e1_type = (row.get("e1_type") or "").strip().upper()
            e2_text = (row.get("e2_text") or "").strip()
            e2_type = (row.get("e2_type") or "").strip().upper()
            relation = (row.get("relation_label") or "").strip().upper()

            if not e1_text or not e2_text:
                continue
            if e1_type == "NOT_ENTITY" or e2_type == "NOT_ENTITY":
                continue
            if relation in ("NO_RELATION", ""):
                continue

            graphs.setdefault(cid, CaseGraph(case_id=cid))

            src_id = _get_or_create_node(cid, e1_text, e1_type)
            tgt_id = _get_or_create_node(cid, e2_text, e2_type)

            inter = (row.get("intermediate_text") or "").strip()
            attrs = {"intermediate_text": inter} if inter else {}
            edge = KGEdge(source=src_id, target=tgt_id, relation=relation, attrs=attrs)
            graphs[cid].edges.append(edge)

    if meta_by_case:
        _attach_metadata(graphs, meta_by_case)
    return graphs


def load_from_triplet_folder(
    folder: Path,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Load a pipeline folder containing one `{case_id}.csv` triplet file per case."""
    csv_files = sorted(folder.glob("*.csv"))
    triplet_files = [f for f in csv_files if _is_triplet_csv(f)]
    if not triplet_files:
        raise FileNotFoundError(f"No valid triplet CSV files found in {folder}")

    graphs: dict[str, CaseGraph] = {}
    for csv_file in triplet_files:
        case_graphs = load_from_triplet_csv(
            csv_file,
            meta_by_case=None,
            default_case_id=csv_file.stem,
        )
        graphs.update(case_graphs)

    if meta_by_case:
        _attach_metadata(graphs, meta_by_case)
    return graphs


def _is_triplet_csv(path: Path) -> bool:
    """Return True if the CSV file has the triplet-relation columns."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        cols = {c.strip().lower() for c in header}
        return {"e1_text", "e1_type", "e2_text", "e2_type", "relation_label"}.issubset(cols)
    except Exception:
        return False


def load_graphs_from_path(
    source: Path | str,
    meta_by_case: dict[str, dict[str, Any]] | None = None,
) -> dict[str, CaseGraph]:
    """Auto-detect the graph source format and load CaseGraphs.

    Supported formats:
    - Directory with ``nodes.csv`` + ``edges.csv`` (pipeline folder)
    - Directory with per-case ``{case_id}.csv`` triplet files (pipeline folder)
    - Single triplet CSV (columns: doc_id, e1_text, e1_type, e2_text, e2_type, relation_label)
    - JSON (internal mock, MACCROBAT, or gold_v2)
    - JSONL (one case JSON object per line)
    """
    path = Path(source)
    if meta_by_case is None:
        meta_by_case = load_multicare_metadata()

    if path.is_dir():
        if (path / "nodes.csv").exists() and (path / "edges.csv").exists():
            return load_from_csv_folder(path, meta_by_case=meta_by_case)
        if any(_is_triplet_csv(f) for f in path.glob("*.csv")):
            return load_from_triplet_folder(path, meta_by_case=meta_by_case)
        raise FileNotFoundError(
            f"Directory {path} must contain either (nodes.csv + edges.csv) or {{case_id}}.csv triplet files."
        )

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return load_from_json_payload(payload, meta_by_case=meta_by_case)
    if suffix == ".jsonl":
        return load_from_jsonl(path, meta_by_case=meta_by_case)
    if suffix == ".csv" and _is_triplet_csv(path):
        return load_from_triplet_csv(path, meta_by_case=meta_by_case)
    raise ValueError(f"Unsupported graph source: {path}")


def discover_graph_sources() -> dict[str, Path]:
    """Discover built-in mock cases, example input, and generated pipeline graph folders/files."""
    sources: dict[str, Path] = {}
    if MOCK_CASES_PATH.exists():
        sources["Demo Mock Cases (3 dev cases)"] = MOCK_CASES_PATH
    if EXAMPLE_INPUT_PATH.exists():
        sources["Example Input (MACCROBAT JSON)"] = EXAMPLE_INPUT_PATH
    if GRAPHS_DIR.exists():
        for child in sorted(GRAPHS_DIR.iterdir()):
            if child.is_dir():
                has_pair = (child / "nodes.csv").exists() and (child / "edges.csv").exists()
                has_triplets = any(_is_triplet_csv(f) for f in child.glob("*.csv"))
                if has_pair or has_triplets:
                    sources[f"Pipeline: {child.name}"] = child

                for file in sorted(child.iterdir()):
                    if file.is_file() and file.suffix.lower() == ".jsonl":
                        sources[f"Pipeline: {child.name}/{file.name}"] = file
            elif child.suffix.lower() == ".jsonl":
                sources[f"Pipeline: {child.name}"] = child
            elif child.suffix.lower() == ".csv" and _is_triplet_csv(child):
                sources[f"Triplet CSV: {child.name}"] = child
    return sources