import pandas as pd

NODE_TYPES = ["PATIENT", "SYMPTOM", "DIAGNOSIS", "FINDING", "PROCEDURE", "MEDICATION", "VALUE"]
RELATION_TYPES = ["HAS_SYMPTOM", "UNDERWENT_PROCEDURE", "SUPPORTS", "TREATED_BY", "HAS_VALUE"]
NO_RELATION = "NO_RELATION"
NOT_ENTITY = "NOT_ENTITY"

NODE_COLUMNS = ["case_id", "node_id", "type", "text", "norm", "cui", "start", "end",
                "value", "unit", "frequency", "score"]
EDGE_COLUMNS = ["case_id", "source_id", "target_id", "relation", "evidence", "score"]
REQUIRED_NODE = ["case_id", "node_id", "type", "text"]
REQUIRED_EDGE = ["case_id", "source_id", "target_id", "relation"]


def empty_nodes():
    return pd.DataFrame(columns=NODE_COLUMNS)


def empty_edges():
    return pd.DataFrame(columns=EDGE_COLUMNS)


def conform(nodes, edges):
    nodes, edges = nodes.copy(), edges.copy()
    for col in NODE_COLUMNS:
        if col not in nodes.columns:
            nodes[col] = pd.NA
    for col in EDGE_COLUMNS:
        if col not in edges.columns:
            edges[col] = pd.NA
    return nodes[NODE_COLUMNS], edges[EDGE_COLUMNS]


def _blank(series):
    return int(series.isna().sum() + (series.astype(str).str.strip() == "").sum())


def validate(nodes, edges):
    errors = [f"nodes: coluna obrigatória ausente: {c}" for c in REQUIRED_NODE if c not in nodes.columns]
    errors += [f"edges: coluna obrigatória ausente: {c}" for c in REQUIRED_EDGE if c not in edges.columns]
    if errors:
        return errors
    errors += [f"nodes: {n} linha(s) com '{c}' vazio" for c in REQUIRED_NODE if (n := _blank(nodes[c]))]
    errors += [f"edges: {n} linha(s) com '{c}' vazio" for c in REQUIRED_EDGE if (n := _blank(edges[c]))]
    if bad := sorted(set(nodes["type"].dropna()) - set(NODE_TYPES)):
        errors.append(f"nodes: tipos fora do esquema: {bad}")
    if bad := sorted(set(edges["relation"].dropna()) - set(RELATION_TYPES)):
        errors.append(f"edges: relações fora do esquema: {bad}")
    if dup := int(nodes.duplicated(["case_id", "node_id"]).sum()):
        errors.append(f"nodes: {dup} node_id duplicado(s) no mesmo case_id")
    keys = set(zip(nodes["case_id"], nodes["node_id"]))
    for end in ("source_id", "target_id"):
        if missing := sum((c, n) not in keys for c, n in zip(edges["case_id"], edges[end])):
            errors.append(f"edges: {missing} '{end}' sem nó correspondente")
    return errors
