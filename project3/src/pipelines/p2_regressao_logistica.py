import importlib
import sys

from kg import data
from kg.pipeline import Pipeline, register

P2_CODE = data.ROOT.parent / "project2" / "pipelines" / "pipeline2" / "useful"


@register
class P2RegressaoLogistica(Pipeline):
    name = "p2_regressao_logistica"
    description = "P2: TF-IDF 1–5-gramas + tipos (one-hot) + regressão logística"

    def setup(self):
        if str(P2_CODE) not in sys.path:
            sys.path.insert(0, str(P2_CODE))
        train = importlib.import_module("train")
        pairs = data.load_train_pairs()
        self.model = train.RelationClassifier()
        self.model.fit(pairs["e1_type"], pairs["e2_type"], pairs["intermediate_text"], pairs["relation_label"])

    def classify_relations(self, pairs):
        return self.model.predict(pairs["e1_type"], pairs["e2_type"], pairs["intermediate_text"])
