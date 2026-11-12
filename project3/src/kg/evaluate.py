import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import data, schema

_TOK = re.compile(r"[a-z0-9]+")

# --- casamento de menções


def _tokens(text):
    return frozenset(_TOK.findall(str(text).lower()))


def overlap(a, b):
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def match_mentions(gold_texts, pred_texts, thr=data.MATCH_THRESHOLD):
    cands = sorted(((overlap(g, p), i, j) for i, g in enumerate(gold_texts)
                    for j, p in enumerate(pred_texts)), reverse=True)
    used_g, used_p, out = set(), set(), {}
    for s, i, j in cands:
        if s < thr:
            break
        if i not in used_g and j not in used_p:
            out[i] = j
            used_g.add(i)
            used_p.add(j)
    return out

# --- métricas


def _prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


def _bootstrap(stat, n):
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(data.SEED)
    vals = [stat(rng.integers(0, n, n)) for _ in range(data.BOOTSTRAP_SAMPLES)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _macro(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=schema.RELATION_TYPES, average="macro", zero_division=0)
    return float(p), float(r), float(f)


def eval_relations(y_true, y_pred):
    y_true = y_true.astype(str).to_numpy()
    y_pred = y_pred.fillna(schema.NO_RELATION).astype(str).to_numpy()
    p, r, f = _macro(y_true, y_pred)
    per = precision_recall_fscore_support(y_true, y_pred, labels=schema.RELATION_TYPES, zero_division=0)
    labels_cm = schema.RELATION_TYPES + [schema.NO_RELATION]
    return {
        "macro_precision": p, "macro_recall": r, "macro_f1": f,
        "macro_f1_ci": _bootstrap(lambda idx: _macro(y_true[idx], y_pred[idx])[2], len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "per_class": {lab: {"f1": float(per[2][k]), "support": int(per[3][k])}
                      for k, lab in enumerate(schema.RELATION_TYPES)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels_cm),
        "n": len(y_true),
    }


def eval_entities(gold_ents, nodes, types=None, thr=data.MATCH_THRESHOLD):
    if types is not None:
        gold_ents = gold_ents[gold_ents["type"].isin(types)]
        nodes = nodes[nodes["type"].isin(types)]
    nodes = nodes[nodes["case_id"].isin(set(gold_ents["case_id"]))]
    by_case = {c: g for c, g in nodes.groupby("case_id")}
    hits, det_tp, per_type_tp = [], 0, {}
    for case_id, g in gold_ents.groupby("case_id"):
        p = by_case.get(case_id, nodes.iloc[0:0])
        m = match_mentions(g["text"].tolist(), p["text"].tolist(), thr)
        ptypes = p["type"].tolist()
        for i, gt in enumerate(g["type"].tolist()):
            pt = ptypes[m[i]] if i in m else None
            det_tp += pt is not None
            hits.append(int(pt == gt))
            if pt == gt:
                per_type_tp[gt] = per_type_tp.get(gt, 0) + 1
    hits = np.array(hits)
    pred_counts = nodes["type"].value_counts().to_dict()
    gold_counts = gold_ents["type"].value_counts().to_dict()
    return {
        "detection": _prf(det_tp, len(nodes), len(hits)),
        "typed": _prf(int(hits.sum()), len(nodes), len(hits)),
        "typed_recall_ci": _bootstrap(lambda idx: hits[idx].mean(), len(hits)),
        "per_type": {t: _prf(per_type_tp.get(t, 0), pred_counts.get(t, 0), gold_counts.get(t, 0))
                     for t in sorted(set(gold_counts) | set(pred_counts))},
    }


def edges_with_text(nodes, edges):
    n = nodes[["case_id", "node_id", "text", "type"]]
    out = edges.merge(n.rename(columns={"node_id": "source_id", "text": "e1_text", "type": "e1_type"}),
                      on=["case_id", "source_id"], how="left")
    return out.merge(n.rename(columns={"node_id": "target_id", "text": "e2_text", "type": "e2_type"}),
                     on=["case_id", "target_id"], how="left")


def eval_edges(gold, nodes, edges, thr=data.MATCH_THRESHOLD):
    pred = edges_with_text(nodes, edges)
    pred = pred[pred["case_id"].isin(set(gold["case_id"]))]
    found = np.zeros(len(gold), dtype=int)
    any_edge = np.zeros(len(gold), dtype=int)
    by_case = {c: g for c, g in pred.groupby("case_id")}
    used = set()
    for k, row in enumerate(gold.itertuples(index=False)):
        cand = by_case.get(row.case_id)
        if cand is None:
            continue
        best, best_s = None, -1.0
        for e in cand.itertuples():
            for a, b in ((e.e1_text, e.e2_text), (e.e2_text, e.e1_text)):
                s = min(overlap(row.e1_text, a), overlap(row.e2_text, b))
                if s >= thr:
                    any_edge[k] = 1
                    if e.relation == row.relation_label and e.Index not in used and s > best_s:
                        best, best_s = e.Index, s
        if best is not None:
            used.add(best)
            found[k] = 1
    res = _prf(int(found.sum()), len(pred), len(gold))
    res["recall_ci"] = _bootstrap(lambda idx: found[idx].mean(), len(gold))
    res["recall_unlabeled"] = float(any_edge.mean()) if len(gold) else 0.0
    res["per_class_recall"] = {lab: float(found[(gold["relation_label"] == lab).to_numpy()].mean())
                               if (gold["relation_label"] == lab).any() else float("nan")
                               for lab in schema.RELATION_TYPES}
    return res

# --- relatório


def _fmt(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def _ci(ci):
    return "—" if ci is None or np.isnan(ci[0]) else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def _bar(names, values, cis, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(max(4, 1.4 * len(names) + 2), 3.6))
    vals = np.array(values, dtype=float)
    err = None
    if cis is not None:
        lo = np.array([c[0] for c in cis], dtype=float)
        hi = np.array([c[1] for c in cis], dtype=float)
        err = np.nan_to_num(np.vstack([np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)]))
    ax.bar(names, vals, yerr=err, capsize=4, color="#4C72B0")
    for k, v in enumerate(vals):
        ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(data.OUT_FIGS / filename, dpi=150)
    plt.close(fig)
    return [f"![](../../../assets/images/evaluation/{filename})", ""]


def _row(name, cells):
    return f"| {name} | " + " | ".join(cells) + " |"


def write_report(results, info):
    data.OUT_EVAL.mkdir(parents=True, exist_ok=True)
    data.OUT_FIGS.mkdir(parents=True, exist_ok=True)
    rel_cols = schema.RELATION_TYPES
    lines = ["# Relatório de Avaliação — Projeto 3", "",
             f"- Gold v2: {info['gold_cases']} casos, {info['gold_entities']} entidades, "
             f"{info['gold_relations']} relações ({info['gold_pairs']} pares com NO_RELATION).",
             f"- Determinismo por tipos = {info['determinism']:.2f}. Limiar de casamento = {data.MATCH_THRESHOLD}. "
             "IC = intervalo de 95% por bootstrap.",
             f"- MACCROBAT: {info['maccrobat_docs']} documentos." if info.get("maccrobat_docs")
             else "- MACCROBAT: não avaliado nesta execução.", ""]

    rel = {n: r["relations"] for n, r in results.items() if r.get("relations")}
    if rel:
        sup = next(iter(rel.values()))
        n_none = sup["n"] - sum(sup["per_class"][c]["support"] for c in rel_cols)
        lines += ["## 1. Só relações (pares de entidades do gold, com NO_RELATION)", "",
                  "| Pipeline | Macro-F1 | IC 95% | Precisão | Recall | Acurácia |", "|---|---:|---|---:|---:|---:|"]
        lines += [_row(n, [_fmt(r["macro_f1"]), _ci(r["macro_f1_ci"]), _fmt(r["macro_precision"]),
                           _fmt(r["macro_recall"]), _fmt(r["accuracy"])]) for n, r in rel.items()]
        lines += ["", "F1 por classe:", "", _row("Pipeline", rel_cols), "|---|" + "---:|" * len(rel_cols)]
        lines += [_row(n, [_fmt(r["per_class"][c]["f1"]) for c in rel_cols]) for n, r in rel.items()]
        lines += ["", "Suporte: " + ", ".join(f"{c}={sup['per_class'][c]['support']}" for c in rel_cols)
                  + f", NO_RELATION={n_none}", ""]
        lines += _bar(list(rel), [r["macro_f1"] for r in rel.values()], [r["macro_f1_ci"] for r in rel.values()],
                      "Só relações — Macro-F1", "Macro-F1", "relations_macro_f1.png")

    e2e = {n: r["end2end"] for n, r in results.items() if r.get("end2end")}
    if e2e:
        lines += ["## 2. Ponta a ponta (só o texto dos casos do gold)", "",
                  "| Pipeline | Entidades: recall | IC 95% | Entidades: precisão | Entidades: recall (só detecção) "
                  "| Arestas: recall | IC 95% | Arestas: precisão | Arestas: recall sem rótulo | Arestas preditas |",
                  "|---|---:|---|---:|---:|---:|---|---:|---:|---:|"]
        for n, r in e2e.items():
            ent, edg = r["entities"], r["edges"]
            lines.append(_row(n, [_fmt(ent["typed"]["recall"]), _ci(ent["typed_recall_ci"]),
                                  _fmt(ent["typed"]["precision"]), _fmt(ent["detection"]["recall"]),
                                  _fmt(edg["recall"]), _ci(edg["recall_ci"]), _fmt(edg["precision"]),
                                  _fmt(edg["recall_unlabeled"]), str(edg["n_pred"])]))
        lines += ["", "Recall de arestas por classe:", "", _row("Pipeline", rel_cols), "|---|" + "---:|" * len(rel_cols)]
        lines += [_row(n, [_fmt(r["edges"]["per_class_recall"][c]) for c in rel_cols]) for n, r in e2e.items()]
        lines.append("")
        lines += _bar(list(e2e), [r["edges"]["recall"] for r in e2e.values()],
                      [r["edges"]["recall_ci"] for r in e2e.values()],
                      "Ponta a ponta — recall de arestas", "Recall", "end2end_edge_recall.png")

    mac = {n: r["maccrobat"] for n, r in results.items() if r.get("maccrobat")}
    if mac:
        types = sorted({t for r in mac.values() for t in r["per_type"]})
        lines += ["## 3. Entidades no MACCROBAT (anotação humana)", "",
                  "| Pipeline | F1 | Precisão | Recall | IC 95% recall | F1 (só detecção) |", "|---|---:|---:|---:|---|---:|"]
        lines += [_row(n, [_fmt(r["typed"]["f1"]), _fmt(r["typed"]["precision"]), _fmt(r["typed"]["recall"]),
                           _ci(r["typed_recall_ci"]), _fmt(r["detection"]["f1"])]) for n, r in mac.items()]
        lines += ["", "F1 por tipo:", "", _row("Pipeline", types), "|---|" + "---:|" * len(types)]
        lines += [_row(n, [_fmt(r["per_type"].get(t, {}).get("f1")) for t in types]) for n, r in mac.items()]
        lines.append("")
        lines += _bar(list(mac), [r["typed"]["f1"] for r in mac.values()], None,
                      "MACCROBAT — F1 de entidades", "F1", "maccrobat_entity_f1.png")

    stats = {n: r["graph_stats"] for n, r in results.items() if r.get("graph_stats")}
    if stats:
        lines += ["## 4. Grafos gerados", "", "| Pipeline | Casos | Nós | Arestas | Nós por tipo | Arestas por relação |",
                  "|---|---:|---:|---:|---|---|"]
        lines += [_row(n, [str(s["cases"]), str(s["nodes"]), str(s["edges"]), str(s["node_types"]),
                           str(s["relations"])]) for n, s in stats.items()]
        lines.append("")

    problems = {n: r["errors"] for n, r in results.items() if r.get("errors")}
    if problems:
        lines += ["## Problemas encontrados", ""]
        for n, errs in problems.items():
            lines += [f"**{n}**", ""] + [f"- {e}" for e in errs] + [""]

    path = data.OUT_EVAL / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (data.OUT_EVAL / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default, ensure_ascii=False), encoding="utf-8")
    return path


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.ndarray, pd.Series)):
        return o.tolist()
    return str(o)
