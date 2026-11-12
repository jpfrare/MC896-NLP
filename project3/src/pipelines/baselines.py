import re

import pandas as pd

from kg import data, schema
from kg.pipeline import Pipeline, register

UNITS = (r"(?:mg/kg|mg/dl|mg/l|g/dl|ng/ml|pg/ml|iu/ml|u/l|iu/l|mmol/l|µmol/l|umol/l|mmhg|mm\s?hg|"
         r"/mm3|/mm³|/μl|/ul|/min|/m|bpm|mm/h|g%|%|°c|ºc|c|cm|mm|ml|mg|mcg|µg|g|kg|units?|iu)")
NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
VALUE_RE = re.compile(
    rf"(?P<value>(?:{NUMBER})(?:\s*(?:x|×|/)\s*(?:{NUMBER}))*)\s*(?P<unit>{UNITS})(?![a-z])"
    rf"(?:\s+(?P<freq>OD|BID|TID|QID|daily|once daily|twice daily))?", re.IGNORECASE)
PATIENT_RE = re.compile(
    r"\b(?:\d+[- ](?:year|month|week|day)s?[- ]old\s+)?(?:woman|man|female|male|boy|girl|patient|infant|child)\b",
    re.IGNORECASE)
HEAD_RE = re.compile(r"([A-Za-z][A-Za-z0-9\-\(\) ]{1,50}?)\s*(?:level\s+)?(?:of|was|were|is|at|=|:)?\s*$")
STOP_HEAD = {"a", "an", "the", "and", "with", "of", "was", "is", "to", "in", "measuring", "by"}
DRUG_HINT = re.compile(r"(?:in|ol|ide|ine|mab|cin|zole|pril|sartan|azine|xime|amide|one|ate)$", re.IGNORECASE)
DOSE_UNITS = {"mg", "mcg", "µg", "g", "mg/kg", "iu", "units", "unit"}
TRIGGERS = [
    (r"\b(present|complain|report|develop|experienc|suffer|history of|with)\w*", "HAS_SYMPTOM"),
    (r"\b(underw|undergo|perform|submitted|received|referred for)\w*", "UNDERWENT_PROCEDURE"),
    (r"\b(reveal|show|demonstrat|confirm|consistent with|suggest|indicat|found)\w*", "SUPPORTS"),
    (r"\b(treat|manag|administer|start|given|prescrib|therapy)\w*", "TREATED_BY"),
    (r"\b(of|was|were|at|measur|level)\b", "HAS_VALUE"),
]


def _head_before(text, start):
    window = re.split(r"[.;,\n]", text[max(0, start - 60):start])[-1]
    m = HEAD_RE.search(window)
    if not m:
        return None
    words = [w for w in m.group(1).strip(" ()-").split() if w.lower() not in STOP_HEAD]
    if not words:
        return None
    head = " ".join(words[-4:])
    return head, start - len(window) + window.rfind(head)


@register
class BaselineRegras(Pipeline):
    name = "baseline_regras"
    description = "Regex + léxico, sem modelo (piso de comparação)"

    def extract(self, case_id, text):
        nodes, edges = [], []

        def add(**kw):
            kw["node_id"] = f"n{len(nodes) + 1}"
            nodes.append(kw)
            return kw["node_id"]

        patient = None
        if m := PATIENT_RE.search(text):
            patient = add(type="PATIENT", text=m.group(0), start=m.start(), end=m.end())
        for m in VALUE_RE.finditer(text):
            unit = m.group("unit")
            if unit.lower() == "c" and not re.search(r"temperature|°", text[max(0, m.start() - 30):m.start()], re.I):
                continue
            vid = add(type="VALUE", text=m.group(0), start=m.start(), end=m.end(),
                      value=m.group("value"), unit=unit, frequency=m.group("freq"))
            if head := _head_before(text, m.start()):
                htext, hstart = head
                is_drug = DRUG_HINT.search(htext.split()[-1]) and unit.lower() in DOSE_UNITS
                htype = "MEDICATION" if is_drug else "PROCEDURE"
                hid = add(type=htype, text=htext, start=hstart, end=hstart + len(htext))
                edges.append({"source_id": hid, "target_id": vid, "relation": "HAS_VALUE",
                              "evidence": text[hstart:m.end()]})
                if patient and htype == "MEDICATION":
                    edges.append({"source_id": patient, "target_id": hid, "relation": "TREATED_BY"})
        return (pd.DataFrame(nodes) if nodes else schema.empty_nodes(),
                pd.DataFrame(edges) if edges else schema.empty_edges())

    def classify_relations(self, pairs):
        out = []
        for row in pairs.itertuples(index=False):
            if "VALUE" in (row.e1_type, row.e2_type):
                out.append("HAS_VALUE")
                continue
            ctx = str(row.intermediate_text).lower()
            out.append(next((rel for pat, rel in TRIGGERS if re.search(pat, ctx)), schema.NO_RELATION))
        return pd.Series(out, index=pairs.index)


@register
class BaselineTipos(Pipeline):
    name = "baseline_tipos"
    description = "Só os tipos das entidades, sem ler o texto (referência)"

    def setup(self):
        t = data.load_train_pairs()
        self.rule = t.groupby(["e1_type", "e2_type"])["relation_label"].agg(lambda s: s.value_counts().index[0])

    def classify_relations(self, pairs):
        return pd.Series([self.rule.get((a, b), schema.NO_RELATION)
                          for a, b in zip(pairs["e1_type"], pairs["e2_type"])], index=pairs.index)
