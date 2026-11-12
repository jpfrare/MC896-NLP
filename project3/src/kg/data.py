import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import schema

# --- caminhos e constantes

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
TRAIN = DATA / "train"
GOLD_V2 = DATA / "gold_v2"
CASES_DIR = GOLD_V2 / "cases"
SPLITS = GOLD_V2 / "splits.csv"
MACCROBAT_DIR = DATA / "external" / "maccrobat"
OUT_GRAPHS = DATA / "processed" / "graphs"
OUT_EVAL = DATA / "processed" / "evaluation"
OUT_FIGS = ROOT / "assets" / "images" / "evaluation"

SEED = 42
MATCH_THRESHOLD = 0.5
BOOTSTRAP_SAMPLES = 1000
PAIR_COLS = ["case_id", "e1_text", "e1_type", "e2_text", "e2_type", "intermediate_text", "relation_label"]

# --- MultiCaRe e anotações de treino do P2


def load_cases():
    return pd.read_csv(RAW / "cases.csv", dtype={"case_id": str, "case_text": str})


def load_train_pairs():
    frames = []
    for p in sorted(TRAIN.glob("text*.csv")):
        df = pd.read_csv(p, dtype=str, keep_default_na=False).rename(columns={"doc_id": "case_id"})
        frames.append(df[PAIR_COLS])
    return pd.concat(frames, ignore_index=True)


def load_splits():
    return pd.read_csv(SPLITS, dtype=str)

# --- MACCROBAT (Caufield 2019, CC BY 4.0, doi:10.6084/m9.figshare.9764942.v2)


MACCROBAT_URL = "https://ndownloader.figshare.com/files/17493650"
MACCROBAT_MD5 = "453c144879c303d248d74f56b6b40914"
MACCROBAT_TYPE_MAP = {
    "Sign_symptom": "SYMPTOM",
    "Disease_disorder": "DIAGNOSIS",
    "Diagnostic_procedure": "PROCEDURE",
    "Therapeutic_procedure": "PROCEDURE",
    "Medication": "MEDICATION",
    "Lab_value": "VALUE",
}


def download_maccrobat(folder=MACCROBAT_DIR):
    folder = Path(folder)
    if len(list(folder.glob("*.ann"))) >= 200:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = folder / "MACCROBAT2018.zip"
    if not zip_path.exists():
        print(f"Baixando MACCROBAT2018 para {folder} ...")
        urllib.request.urlretrieve(MACCROBAT_URL, zip_path)
    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    if md5 != MACCROBAT_MD5:
        zip_path.unlink()
        raise RuntimeError(f"Checksum do MACCROBAT2018.zip não confere ({md5}); arquivo apagado, tente de novo.")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name.endswith((".txt", ".ann")):
                (folder / name).write_bytes(zf.read(member))
    return folder


def load_maccrobat(max_docs=None, folder=MACCROBAT_DIR):
    folder = download_maccrobat(folder)
    docs, ents = [], []
    for txt in sorted(folder.glob("*.txt"))[:max_docs]:
        case_id = f"MACCROBAT_{txt.stem}"
        docs.append({"case_id": case_id, "case_text": txt.read_text(encoding="utf-8")})
        ann = txt.with_suffix(".ann")
        if not ann.exists():
            continue
        for line in ann.read_text(encoding="utf-8").splitlines():
            if not line.startswith("T"):
                continue
            _, meta, mention = line.split("\t", 2)
            label, offsets = meta.split(" ", 1)
            if ";" in offsets or label not in MACCROBAT_TYPE_MAP:
                continue
            start, end = map(int, offsets.split())
            ents.append({"case_id": case_id, "text": mention, "type": MACCROBAT_TYPE_MAP[label],
                         "start": start, "end": end})
    return pd.DataFrame(docs), pd.DataFrame(ents)

# --- gold v2: um JSON por caso em data/gold_v2/cases/


_SENT_END = re.compile(r"(?<!\bFig)(?<!\bFigs)(?<!\bDr)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bNo)[.!?]\s+(?=[A-Z0-9(])")


def sentence_spans(text):
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        spans.append((start, m.start() + 1))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def sentence_index(text, pos, spans=None):
    spans = spans or sentence_spans(text)
    for k, (a, b) in enumerate(spans):
        if a <= pos < b:
            return k
    return len(spans) - 1


def find_occurrence(text, mention, occ=1):
    pos = -1
    for _ in range(max(1, int(occ))):
        pos = text.find(mention, pos + 1)
        if pos < 0:
            return None
    return pos


def load_gold_v2(split="test"):
    cases, ents, rels = [], [], []
    for path in sorted(CASES_DIR.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        if case.get("split") != split:
            continue
        cid = case["case_id"]
        cases.append({"case_id": cid, "case_text": case["text"]})
        for e in case["entities"]:
            start = find_occurrence(case["text"], e["text"], e.get("occ", 1))
            if start is None:
                raise ValueError(f"{path.name}: entidade {e['id']} '{e['text']}' não encontrada no texto")
            ents.append({"case_id": cid, "id": e["id"], "type": e["type"], "text": e["text"],
                         "start": start, "end": start + len(e["text"])})
        for r in case["relations"]:
            rels.append({"case_id": cid, "source": r["source"], "target": r["target"], "relation": r["type"]})
    return (pd.DataFrame(cases, columns=["case_id", "case_text"]),
            pd.DataFrame(ents, columns=["case_id", "id", "type", "text", "start", "end"]),
            pd.DataFrame(rels, columns=["case_id", "source", "target", "relation"]))


def to_pairs(cases, ents, rels):
    out = []
    texts = dict(zip(cases["case_id"], cases["case_text"]))
    for cid, g in ents.groupby("case_id"):
        text = texts[cid]
        spans = sentence_spans(text)
        e = {r.id: r for r in g.itertuples(index=False)}
        sent = {i: sentence_index(text, int(r.start), spans) for i, r in e.items()}
        labeled = {(r.source, r.target): r.relation for r in rels[rels["case_id"] == cid].itertuples(index=False)}

        def between(a, b):
            lo, hi = sorted([a, b], key=lambda x: x.start)
            return text[int(lo.end):int(hi.start)].strip()

        for (s, t), lab in labeled.items():
            a, b = e[s], e[t]
            out.append((cid, a.text, a.type, b.text, b.type, between(a, b), lab))
        ids = sorted(e, key=lambda i: e[i].start)
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                if sent[i] != sent[j] or (i, j) in labeled or (j, i) in labeled:
                    continue
                if e[i].start < e[j].end and e[j].start < e[i].end:
                    continue
                a, b = e[i], e[j]
                out.append((cid, a.text, a.type, b.text, b.type, between(a, b), schema.NO_RELATION))
    return pd.DataFrame(out, columns=PAIR_COLS)


def relations_as_pairs(ents, rels):
    n = ents[["case_id", "id", "text", "type"]]
    out = rels.merge(n.rename(columns={"id": "source", "text": "e1_text", "type": "e1_type"}),
                     on=["case_id", "source"]).merge(
        n.rename(columns={"id": "target", "text": "e2_text", "type": "e2_type"}), on=["case_id", "target"])
    return out.rename(columns={"relation": "relation_label"})[
        ["case_id", "e1_text", "e1_type", "e2_text", "e2_type", "relation_label"]]


def type_determinism(pairs):
    if pairs.empty:
        return float("nan")
    hits = pairs.groupby(["e1_type", "e2_type"])["relation_label"].agg(lambda s: s.value_counts().iloc[0]).sum()
    return float(hits / len(pairs))
