import importlib
import pkgutil

import pandas as pd

from . import schema


class Pipeline:
    name = "base"
    description = ""

    def setup(self):
        pass

    def extract(self, case_id, text):
        raise NotImplementedError

    def classify_relations(self, pairs):
        raise NotImplementedError

    @classmethod
    def supports_extract(cls):
        return cls.extract is not Pipeline.extract

    @classmethod
    def supports_relations(cls):
        return cls.classify_relations is not Pipeline.classify_relations

    def run_corpus(self, cases):
        all_nodes, all_edges = [], []
        for row in cases.itertuples(index=False):
            nodes, edges = schema.conform(*self.extract(row.case_id, row.case_text))
            nodes["case_id"] = row.case_id
            edges["case_id"] = row.case_id
            all_nodes.append(nodes)
            all_edges.append(edges)
        if not all_nodes:
            return schema.empty_nodes(), schema.empty_edges()
        return pd.concat(all_nodes, ignore_index=True), pd.concat(all_edges, ignore_index=True)


REGISTRY = {}


def register(cls):
    if cls.name in REGISTRY and REGISTRY[cls.name] is not cls:
        raise ValueError(f"Já existe um pipeline com name='{cls.name}'")
    REGISTRY[cls.name] = cls
    return cls


def discover():
    import pipelines as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"pipelines.{mod.name}")
    return dict(sorted(REGISTRY.items()))
