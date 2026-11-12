import pandas as pd

from kg import data, schema
from kg.pipeline import Pipeline, register


@register
class MeuPipeline(Pipeline):
    name = "meu_pipeline"
    description = "Descreva em uma linha"

    def setup(self):
        pass

    def extract(self, case_id, text):
        nodes = pd.DataFrame([
            {"node_id": "n1", "type": "PATIENT", "text": "44-year-old woman"},
            {"node_id": "n2", "type": "SYMPTOM", "text": "abdominal pain"},
        ])
        edges = pd.DataFrame([
            {"source_id": "n1", "target_id": "n2", "relation": "HAS_SYMPTOM"},
        ])
        return nodes, edges

    def classify_relations(self, pairs):
        return pd.Series([schema.NO_RELATION] * len(pairs), index=pairs.index)
