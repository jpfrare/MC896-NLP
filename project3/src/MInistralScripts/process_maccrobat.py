import json
from pathlib import Path
import os

def parse_brat_to_json(txt_path: Path, ann_path: Path) -> dict:
    text = txt_path.read_text(encoding="utf-8")
    lines = ann_path.read_text(encoding="utf-8").splitlines()

    t_entities = {}     # T_id -> dict
    e_to_t = {}         # E_id -> T_id
    attributes = {}     # target_id (E_id ou T_id) -> dict de atributos
    relations = []      # lista de R
    overlaps = []       # lista de * OVERLAP

    # 1ª passada: ler T, E, A, R e *
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        tag_id = parts[0]

        if tag_id.startswith("T"):
            # Ex: T1 \t Age 2 13 \t 34-year-old
            meta = parts[1].split(" ")
            ent_type = meta[0]
            # Lida com spans contínuos ou descontínuos (ex: "10 15;20 25")
            start = int(meta[1])
            end = int(meta[-1])
            span_text = parts[2]
            t_entities[tag_id] = {
                "id": tag_id,
                "text": span_text,
                "type": ent_type,
                "start": start,
                "end": end,
                "polarity": "POS",  # padrão no MACCROBAT quando não há atributo A
                "trend": None
            }

        elif tag_id.startswith("E"):
            # Ex: E1 \t Clinical_event:T5 (pode ter argumentos extras em outros datasets, no MACCROBAT é 1:1)
            main_arg = parts[1].split(" ")[0]
            _, t_id = main_arg.split(":")
            e_to_t[tag_id] = t_id

        elif tag_id.startswith("A"):
            # Ex: A2 \t POLARITY E12 NEG
            attr_parts = parts[1].split(" ")
            attr_name = attr_parts[0].lower()   # polarity ou trend
            target_id = attr_parts[1]           # geralmente E_id
            attr_val = attr_parts[2]
            attributes.setdefault(target_id, {})[attr_name] = attr_val

        elif tag_id.startswith("R"):
            # Ex: R1 \t MODIFY Arg1:T9 Arg2:T8
            rel_parts = parts[1].split(" ")
            rel_type = rel_parts[0]
            arg1 = rel_parts[1].split(":")[1]
            arg2 = rel_parts[2].split(":")[1]
            relations.append({"type": rel_type, "source": arg1, "target": arg2})

        elif tag_id.startswith("*"):
            # Ex: * \t OVERLAP E1 E2 E3
            rel_parts = parts[1].split(" ")
            rel_type = rel_parts[0]
            targets = rel_parts[1:]
            overlaps.append({"type": rel_type, "entities": targets})

    # Função auxiliar para resolver E_id -> T_id unificado
    def resolve_id(raw_id: str) -> str:
        return e_to_t.get(raw_id, raw_id)

    # 2ª passada: aplicar atributos (POLARITY / TREND) nas entidades T
    for target_id, attrs in attributes.items():
        t_id = resolve_id(target_id)
        if t_id in t_entities:
            t_entities[t_id].update(attrs)

    # Ordenar entidades pela posição em que aparecem no texto (ajuda muito o SLM)
    sorted_entities = sorted(t_entities.values(), key=lambda x: (x["start"], x["end"]))

    # Renomear IDs sequencialmente (N1, N2, N3...) na ordem de leitura do texto
    old_to_new_id = {}
    clean_entities = []
    for idx, ent in enumerate(sorted_entities, start=1):
        new_id = f"N{idx}"
        old_to_new_id[ent["id"]] = new_id
        clean_ent = {
            "id": new_id,
            "text": ent["text"],
            "type": ent["type"],
        }
        # Só inclui polarity/trend se fugirem do padrão para economizar tokens
        if ent["polarity"] != "POS":
            clean_ent["polarity"] = ent["polarity"]
        if ent["trend"] is not None:
            clean_ent["trend"] = ent["trend"]
        clean_entities.append(clean_ent)

    # Atualizar IDs nas relações R
    clean_relations = []
    for rel in relations:
        src = old_to_new_id.get(resolve_id(rel["source"]))
        tgt = old_to_new_id.get(resolve_id(rel["target"]))
        if src and tgt:
            clean_relations.append({
                "type": rel["type"],
                "source": src,
                "target": tgt
            })

    # Atualizar IDs nos grupos * OVERLAP
    clean_overlaps = []
    for ov in overlaps:
        resolved_group = [
            old_to_new_id[resolve_id(eid)]
            for eid in ov["entities"]
            if resolve_id(eid) in old_to_new_id
        ]
        if len(resolved_group) > 1:
            clean_overlaps.append(resolved_group)

    return {
        "text": text,
        "output": {
            "entities": clean_entities,
            "relations": clean_relations,
            "overlap_groups": clean_overlaps
        }
    }

def build_dataset(maccrobat_dir: str, out_jsonl: str):
    base = Path(maccrobat_dir)
    records = []
    for txt_file in sorted(base.glob("*.txt")):
        ann_file = txt_file.with_suffix(".ann")
        if ann_file.exists():
            sample = parse_brat_to_json(txt_file, ann_file)
            records.append(sample)

    system_prompt = (
        "Extract clinical entities, attributes, relations, and temporal overlap groups "
        "from the text as valid JSON."
    )

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            # Template do Mistral/BioMistral exige apenas user -> assistant alternados
            chat_row = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"{system_prompt}\n\n{r['text']}"
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(r["output"], ensure_ascii=False)
                    }
                ]
            }
            f.write(json.dumps(chat_row, ensure_ascii=False) + "\n")

    print(f"Convertidos {len(records)} documentos para {out_jsonl}")


if __name__ == '__main__':
    maccrobat_path = Path('/petrobr/parceirosbr/home/joao.frare/workspace/nlp/data/raw/MACCROBAT/2020')
    processed_path = Path('/petrobr/parceirosbr/home/joao.frare/workspace/nlp/data/processed/MACCROBAT/2020')

    os.makedirs(processed_path, exist_ok=True)
    build_dataset(maccrobat_path, processed_path / '2020processed.json')

