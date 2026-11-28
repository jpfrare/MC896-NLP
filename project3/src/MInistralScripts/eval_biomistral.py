import argparse
import json
import os
import re
import torch
import transformers.modeling_utils
import transformers.utils.import_utils

# Bypass do bloqueio de .bin para PyTorch < 2.6
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from collections import Counter
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from json_repair import repair_json
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False


def parse_args():
    parser = argparse.ArgumentParser(description="Avaliação F1 do BioMistral-7B LoRA no MACCROBAT")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument(
        "--repair_truncated",
        action="store_true",
        help="Tenta fechar JSONs truncados usando json_repair caso atinja max_new_tokens",
    )
    parser.add_argument(
        "--out_report",
        type=str,
        default="/petrobr/parceirosbr/home/joao.frare/workspace/nlp/outputs/eval_val_report.json",
    )
    return parser.parse_args()


def sanitize_json_syntax(text: str) -> str:
    """Corrige valores de 'type' sem aspas (ex: \"type\": BEFORE -> \"type\": \"BEFORE\") e vírgulas sobrando."""
    text = re.sub(r'("type"\s*:\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*[,}])', r'\1"\2"\3', text)
    text = re.sub(r',\s*([\]}])', r'\1', text)
    return text


def extract_json_block(text: str, repair_truncated: bool = False):
    """Remove lixo inicial (ex: ']'), saneia sintaxe leve e extrai o objeto JSON válido."""
    empty = {"entities": [], "relations": [], "overlap_groups": []}
    text = text.strip()

    first_brace = text.find("{")
    if first_brace != -1:
        text = text[first_brace:]

    text = sanitize_json_syntax(text)

    # 1. Tentativa direta
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, True
    except json.JSONDecodeError:
        pass

    # 2. Tentativa via regex caso haja texto sobrando após o '}' final
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidate = sanitize_json_syntax(match.group(0))
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, True
        except json.JSONDecodeError:
            pass

    # 3. Recuperação opcional de JSON truncado no limite de tokens
    if repair_truncated and HAS_JSON_REPAIR and first_brace != -1:
        try:
            repaired = repair_json(text, return_objects=True)
            if isinstance(repaired, dict) and repaired:
                return repaired, True
        except Exception:
            pass

    return empty, False


def normalize_str(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def canonicalize_prediction(pred_dict: dict):
    """Converte entidades, atributos, relações e overlaps em conjuntos canônicos independentes de ID."""
    entities = pred_dict.get("entities") or []
    relations = pred_dict.get("relations") or []
    overlaps = pred_dict.get("overlap_groups") or []

    id_to_key = {}
    ent_counter = Counter()
    attr_counter = Counter()

    for ent in entities:
        if not isinstance(ent, dict):
            continue
        ent_id = ent.get("id")
        ent_text = normalize_str(ent.get("text", ""))
        ent_type = str(ent.get("type", "")).strip()
        if not ent_text or not ent_type:
            continue

        key = (ent_text, ent_type)
        if ent_id:
            id_to_key[ent_id] = key
        ent_counter[key] += 1

        polarity = str(ent.get("polarity", "POS")).strip().upper()
        trend = ent.get("trend")
        trend_norm = str(trend).strip().upper() if trend is not None else "NONE"
        attr_counter[(ent_text, ent_type, polarity, trend_norm)] += 1

    rel_counter = Counter()
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        rtype = str(rel.get("type", "")).strip()
        src_key = id_to_key.get(rel.get("source"))
        tgt_key = id_to_key.get(rel.get("target"))
        if rtype and src_key and tgt_key:
            rel_counter[(rtype, src_key, tgt_key)] += 1

    ov_counter = Counter()
    for group in overlaps:
        if not isinstance(group, list):
            continue
        resolved = sorted({id_to_key[eid] for eid in group if eid in id_to_key})
        if len(resolved) > 1:
            ov_counter[tuple(resolved)] += 1

    return ent_counter, attr_counter, rel_counter, ov_counter


def compute_prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main():
    args = parse_args()

    if args.repair_truncated and not HAS_JSON_REPAIR:
        print("AVISO: --repair_truncated ativado, mas 'json_repair' não está instalado.", flush=True)

    # 1. Tokenizer com left-padding alinhado ao treino (<unk> como pad_token)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    if tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()

    # 2. Split de validação idêntico ao treino
    raw_dataset = load_dataset("json", data_files=args.data_file, split="train")
    val_dataset = raw_dataset.train_test_split(test_size=args.val_ratio, seed=args.seed)["test"]

    prompts = []
    golds = []
    for row in val_dataset:
        msgs = row["messages"]
        if len(msgs) == 3:
            user_content = f"{msgs[0]['content']}\n\n{msgs[1]['content']}"
            gold_str = msgs[2]["content"]
        else:
            user_content = msgs[0]["content"]
            gold_str = msgs[1]["content"]

        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt_text)
        golds.append(gold_str)

    counts = {
        "entities": [0, 0, 0],
        "entities_attrs": [0, 0, 0],
        "relations": [0, 0, 0],
        "overlaps": [0, 0, 0],
    }
    valid_json_docs = 0
    detailed_samples = []

    total = len(prompts)
    for start in range(0, total, args.batch_size):
        end = min(start + args.batch_size, total)
        batch_prompts = prompts[start:end]
        batch_golds = golds[start:end]

        model_inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        ).to(model.device)

        input_len = model_inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **model_inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for offset, (out_seq, gold_str) in enumerate(zip(output_ids, batch_golds)):
            doc_idx = start + offset
            generated_tokens = out_seq[input_len:]
            pred_raw = tokenizer.decode(generated_tokens, skip_special_tokens=True)

            pred_json, is_valid = extract_json_block(pred_raw, repair_truncated=args.repair_truncated)
            gold_json = json.loads(gold_str)
            if is_valid:
                valid_json_docs += 1

            p_ent, p_attr, p_rel, p_ov = canonicalize_prediction(pred_json)
            g_ent, g_attr, g_rel, g_ov = canonicalize_prediction(gold_json)

            for key, p_cnt, g_cnt in [
                ("entities", p_ent, g_ent),
                ("entities_attrs", p_attr, g_attr),
                ("relations", p_rel, g_rel),
                ("overlaps", p_ov, g_ov),
            ]:
                tp = sum((p_cnt & g_cnt).values())
                fp = sum((p_cnt - g_cnt).values())
                fn = sum((g_cnt - p_cnt).values())
                counts[key][0] += tp
                counts[key][1] += fp
                counts[key][2] += fn

            detailed_samples.append({
                "doc_idx": doc_idx,
                "valid_json": is_valid,
                "gold": gold_json,
                "pred": pred_json,
                "raw_output": pred_raw if not is_valid else None,
            })

        print(f"Processados {end}/{total} documentos...", flush=True)

    summary = {
        "num_val_docs": total,
        "valid_json_rate_pct": round(100.0 * valid_json_docs / total, 2),
        "metrics": {k: compute_prf(*v) for k, v in counts.items()},
    }

    print("\n" + "=" * 60, flush=True)
    print(f"RESULTADOS DE VALIDAÇÃO ({summary['num_val_docs']} documentos)")
    print(f"Taxa de JSON válido: {summary['valid_json_rate_pct']}% ({valid_json_docs}/{total})")
    print("=" * 60)
    for task_name, m in summary["metrics"].items():
        print(
            f"{task_name:<16} | P: {m['precision']:6.2f}% | R: {m['recall']:6.2f}% | "
            f"F1: {m['f1']:6.2f}%  (TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
        )
    print("=" * 60, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
    with open(args.out_report, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": detailed_samples}, f, ensure_ascii=False, indent=2)
    print(f"Relatório detalhado salvo em: {args.out_report}", flush=True)


if __name__ == "__main__":
    main()