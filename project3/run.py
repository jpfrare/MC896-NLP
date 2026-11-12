import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from kg import data, evaluate, schema
from kg.pipeline import discover

EVALS = ["relations", "end2end", "maccrobat"]


def load_gold():
    cases, ents, rels = data.load_gold_v2("test")
    if not len(cases):
        sys.exit("Nenhum caso de teste em data/gold_v2/cases/.")
    pairs = data.to_pairs(cases, ents, rels)
    return {"cases": cases, "entities": ents[["case_id", "text", "type"]],
            "edges": data.relations_as_pairs(ents, rels), "pairs": pairs}


def report_errors(nodes, edges, errors):
    for e in schema.validate(nodes, edges):
        errors.append(f"contrato: {e}")
        print(f"   ! {e}")


def run_one(name, cls, gold, args):
    res = {"description": cls.description, "errors": []}
    print(f"\n=== {name} — {cls.description}")
    t0 = time.time()
    try:
        pipe = cls()
        pipe.setup()
    except Exception as exc:
        res["errors"].append(f"setup falhou: {exc!r}")
        print(f"   ! setup falhou: {exc!r}")
        return res

    def attempt(label, fn):
        try:
            fn()
        except Exception as exc:
            res["errors"].append(f"{label} falhou: {exc!r}")
            traceback.print_exc()

    if "relations" in args.eval and cls.supports_relations():
        def relations():
            preds = pipe.classify_relations(gold["pairs"].drop(columns=["relation_label"]))
            res["relations"] = evaluate.eval_relations(gold["pairs"]["relation_label"], preds)
            print(f"   relations: macro-F1 = {res['relations']['macro_f1']:.3f}")
        attempt("relations", relations)

    if "end2end" in args.eval and cls.supports_extract():
        def end2end():
            nodes, edges = pipe.run_corpus(gold["cases"])
            report_errors(nodes, edges, res["errors"])
            res["end2end"] = {"entities": evaluate.eval_entities(gold["entities"], nodes),
                              "edges": evaluate.eval_edges(gold["edges"], nodes, edges)}
            print(f"   end2end: recall entidades = {res['end2end']['entities']['typed']['recall']:.3f}, "
                  f"recall arestas = {res['end2end']['edges']['recall']:.3f}")
        attempt("end2end", end2end)

    if "maccrobat" in args.eval and cls.supports_extract():
        def maccrobat():
            docs, ents = data.load_maccrobat(max_docs=args.maccrobat_docs)
            nodes, _ = pipe.run_corpus(docs)
            res["maccrobat"] = evaluate.eval_entities(ents, nodes, types=sorted(set(ents["type"])))
            print(f"   maccrobat: F1 entidades = {res['maccrobat']['typed']['f1']:.3f}")
        attempt("maccrobat", maccrobat)

    if args.graph and cls.supports_extract():
        def graph():
            cases = data.load_cases()
            nodes, edges = pipe.run_corpus(cases.head(args.limit) if args.limit else cases)
            report_errors(nodes, edges, res["errors"])
            out = data.OUT_GRAPHS / name
            out.mkdir(parents=True, exist_ok=True)
            nodes.to_csv(out / "nodes.csv", index=False)
            edges.to_csv(out / "edges.csv", index=False)
            res["graph_stats"] = {"cases": int(nodes["case_id"].nunique()), "nodes": len(nodes),
                                  "edges": len(edges), "node_types": nodes["type"].value_counts().to_dict(),
                                  "relations": edges["relation"].value_counts().to_dict()}
            print(f"   grafo: {len(nodes)} nós, {len(edges)} arestas -> {out}")
        attempt("graph", graph)

    print(f"   ({time.time() - t0:.1f}s)")
    return res


def main():
    ap = argparse.ArgumentParser(description="Roda, avalia e compara os pipelines do Projeto 3.")
    ap.add_argument("--pipelines", nargs="*", help="nomes dos pipelines (padrão: todos)")
    ap.add_argument("--eval", nargs="*", default=["relations", "end2end"], choices=EVALS)
    ap.add_argument("--graph", action="store_true", help="gera o grafo dos 56 casos")
    ap.add_argument("--limit", type=int, help="com --graph: só os N primeiros casos")
    ap.add_argument("--maccrobat-docs", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    registry = discover()
    if args.list:
        for name, cls in registry.items():
            caps = [c for c, ok in (("extract", cls.supports_extract()), ("relations", cls.supports_relations())) if ok]
            print(f"{name:28s} {cls.description}  [{', '.join(caps)}]")
        return

    names = args.pipelines or list(registry)
    if unknown := [n for n in names if n not in registry]:
        sys.exit(f"Pipelines desconhecidos: {unknown}. Disponíveis: {list(registry)}")

    gold = load_gold()
    if leak := set(gold["cases"]["case_id"]) & set(data.load_train_pairs()["case_id"]):
        print(f"ATENÇÃO: casos de teste presentes no treino: {sorted(leak)}")
    info = {"gold_cases": len(gold["cases"]), "gold_entities": len(gold["entities"]),
            "gold_relations": len(gold["edges"]), "gold_pairs": len(gold["pairs"]),
            "determinism": data.type_determinism(gold["pairs"]),
            "maccrobat_docs": (args.maccrobat_docs or 200) if "maccrobat" in args.eval else None}
    print(f"Gold v2: {info['gold_cases']} casos, {info['gold_relations']} relações, {info['gold_pairs']} pares")

    results = {n: run_one(n, registry[n], gold, args) for n in names}
    print(f"\nRelatório: {evaluate.write_report(results, info)}")


if __name__ == "__main__":
    main()
