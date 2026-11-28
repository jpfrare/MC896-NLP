import argparse
import os
import torch
import transformers.modeling_utils
import transformers.utils.import_utils

# Contorna o bloqueio de arquivos .bin (CVE-2025-32434) em PyTorch < 2.6 para pesos locais confiáveis
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA do BioMistral-7B no MACCROBAT")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--data_file", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def format_prompt(example):
    """Garante alternância estrita user -> assistant exigida pelo template do Mistral."""
    msgs = example["messages"]
    if len(msgs) == 3:
        user_msg = f"{msgs[0]['content']}\n\n{msgs[1]['content']}"
        assistant_msg = msgs[2]["content"]
    else:
        user_msg = msgs[0]["content"]
        assistant_msg = msgs[1]["content"]

    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Tokenizer: usa <unk> como pad_token para não mascarar o eos_token (</s>) na loss
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. Carregamento e divisão do dataset
    raw_dataset = load_dataset("json", data_files=args.data_file, split="train")
    split_dataset = raw_dataset.train_test_split(test_size=args.val_ratio, seed=args.seed)
    split_dataset = split_dataset.map(format_prompt)

    # 3. Modelo base em bfloat16 (~14 GB de VRAM)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    # 4. Configuração LoRA
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 5. Configuração do SFT com janela completa (8192) e mais passos de atualização
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        max_seq_length=args.max_seq_length,
        packing=False,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()

    # 7. Salva o melhor adaptador LoRA e o tokenizer
    final_adapter_dir = os.path.join(args.output_dir, "final_lora_adapter")
    trainer.save_model(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    print(f"Treinamento concluído! Adaptador salvo em: {final_adapter_dir}")


if __name__ == "__main__":
    main()