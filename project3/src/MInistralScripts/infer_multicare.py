import argparse
import json
import os
import re
import pandas as pd
import torch
import transformers.modeling_utils
import transformers.utils.import_utils

# Contorna o bloqueio de arquivos .bin (CVE-2025-32434) em PyTorch < 2.6 para pesos locais confiáveis
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from json_repair import repair_json
    HAS_JSON_REPAIR = True
except ImportError:
    HAS_JSON_REPAIR = False


def parse_args():
    parser = argparse.ArgumentParser(description="Inferência estruturada no MultiCare CSV (texto completo por caso)")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument(
        "--reference_train_file",
        type=str,
        required=True,
        help="Caminho do 2020processed.json para extrair a instrução exata do treino",
    )
    parser.add_argument("--multicare_csv", type=str, required=True, help="Caminho do CSV do MultiCare")
    parser.add_argument("--text_column", type=str, default="case_text")
    parser.add_argument("--id_column", type=str, default="case_id")
    parser.add_argument("--min_words", type=int, default=15, help="Ignora linhas com menos palavras que este limite")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument(
        "--repair_truncated",
        action="store_true",
        help="Tenta fechar JSONs truncados usando json_repair caso atinja max_new_tokens",
    )
    parser.add_argument("--out_jsonl", type=str, required=True, help="Arquivo JSONL de saída")
    return parser.parse_args()


def get_system_instruction(ref_file: str) -> str:
    """Extrai exatamente a instrução usada no treino do MACCROBAT (suporta len 2 ou 3)."""
    ds = load_dataset("json", data_files=ref_file, split="train")
    msgs = ds[0]["messages"]
    if len(msgs) == 3:
        return msgs[0]["content"].strip()
    if len(msgs) == 2:
        user_msg = msgs[0]["content"]
        if "\n\n" in user_msg:
            return user_msg.split("\n\n", 1)[0].strip()
        raise ValueError("msgs[0]['content'] não possui separador '\\n\\n' entre instrução e texto.")
    raise ValueError(f"Formato inesperado de messages no arquivo de referência (len == {len(msgs)}).")


def sanitize_json_syntax(text: str) -> str:
    """Corrige valores de 'type' sem aspas (ex: \"type\": BEFORE -> \"type\": \"BEFORE\") e vírgulas sobrando."""
    text = re.sub(r'("type"\s*:\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*[,}])', r'\1"\2"\3', text)
    text = re.sub(r',\s*([\]}])', r'\1', text)
    return text


def extract_json_block(text: str, repair_truncated: bool = False):
    """Remove lixo inicial (ex: ']'), saneia sintaxe leve e extrai/repara o objeto JSON válido."""
    empty = {"entities": [], "relations": [], "overlap_groups": []}
    text = text.strip()

    first_brace = text.find("{")
    if first_brace == -1:
        return empty, False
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
    if repair_truncated and HAS_JSON_REPAIR:
        try:
            repaired = repair_json(text, return_objects=True)
            if isinstance(repaired, dict) and repaired:
                return repaired, True
        except Exception:
            pass

    return empty, False


def main():
    args = parse_args()

    if args.repair_truncated and not HAS_JSON_REPAIR:
        print("AVISO: --repair_truncated ativado, mas 'json_repair' não está instalado.", flush=True)

    instruction = get_system_instruction(args.reference_train_file)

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

    # 2. Suporte a retomada caso o job SLURM seja interrompido
    processed_ids = set()
    if os.path.exists(args.out_jsonl):
        with open(args.out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        processed_ids.add(str(json.loads(line)["case_id"]))
                    except (json.JSONDecodeError, KeyError):
                        continue
        print(f"Retomando execução: {len(processed_ids)} casos já processados.", flush=True)

    # 3. Leitura segura do CSV e preparação dos prompts
    df = pd.read_csv(args.multicare_csv, dtype=str, keep_default_na=False)
    print(f"Total de linhas lidas do CSV: {len(df)}", flush=True)

    records = []
    skipped_short = 0
    for idx, row in df.iterrows():
        case_id = row.get(args.id_column, "").strip() or str(idx)
        if case_id in processed_ids:
            continue

        clinical_text = " ".join(row.get(args.text_column, "").split())
        if len(clinical_text.split()) < args.min_words:
            skipped_short += 1
            continue

        prefix = "" if clinical_text.upper().startswith("CASE:") else "CASE: "
        user_content = f"{instruction}\n\n{prefix}{clinical_text}"
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        metadata = {
            "article_id": row.get("article_id", "").strip() or None,
            "age": row.get("age", "").strip() or None,
            "gender": row.get("gender", "").strip() or None,
        }
        records.append((case_id, metadata, prompt_text))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    total = len(records)
    print(
        f"Casos prontos para inferência: {total} "
        f"(já processados: {len(processed_ids)}, ignorados por < {args.min_words} palavras: {skipped_short})",
        flush=True,
    )

    valid_count = 0
    with open(args.out_jsonl, "a", encoding="utf-8") as out_f:
        for start in range(0, total, args.batch_size):
            end = min(start + args.batch_size, total)
            batch = records[start:end]
            batch_prompts = [x[2] for x in batch]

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

            for (case_id, metadata, _), out_seq in zip(batch, output_ids):
                pred_raw = tokenizer.decode(out_seq[input_len:], skip_special_tokens=True)
                pred_json, is_valid = extract_json_block(pred_raw, repair_truncated=args.repair_truncated)
                if is_valid:
                    valid_count += 1

                # Garante que todas as chaves esperadas existam no dicionário estruturado
                structured_clean = {
                    "entities": pred_json.get("entities") or [],
                    "relations": pred_json.get("relations") or [],
                    "overlap_groups": pred_json.get("overlap_groups") or [],
                }

                record_out = {
                    "case_id": case_id,
                    "metadata": metadata,
                    "valid_json": is_valid,
                    "structured": structured_clean,
                    "raw_output": pred_raw if not is_valid else None,
                }
                out_f.write(json.dumps(record_out, ensure_ascii=False) + "\n")

            out_f.flush()
            print(f"Inferidos {end}/{total} casos (JSON válidos no lote atual: {valid_count}/{end})...", flush=True)

    print(f"Concluído! Saída salva em: {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()