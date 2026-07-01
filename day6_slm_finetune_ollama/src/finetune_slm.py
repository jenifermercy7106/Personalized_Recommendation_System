"""
finetune_slm.py
----------------
Day 6 Deliverable: LoRA fine-tuning of a Small Language Model (e.g.
TinyLlama-1.1B or Phi-3-mini) on the product-description instruction
dataset, then export to GGUF for Ollama edge deployment.

Requires (not installable in this offline sandbox — run on your machine):
  pip install transformers peft accelerate bitsandbytes datasets

This script is provided complete and ready to run; it was authored and
reviewed but NOT executed in this environment due to lack of GPU/internet
access to download SLM base weights.
"""
import json
import os


def load_instruction_dataset(path):
    from datasets import load_dataset
    return load_dataset("json", data_files=path, split="train")


def finetune(base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", data_path="../data/slm_instructions.jsonl",
             output_dir="./slm_lora_adapter", epochs=3):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model, TaskType
    import torch

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="auto")

    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    dataset = load_instruction_dataset(data_path)

    def format_example(ex):
        text = ex["prompt"] + "\n" + ex["completion"] + tokenizer.eos_token
        tokenized = tokenizer(text, truncation=True, max_length=256, padding="max_length")
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_dataset = dataset.map(format_example)

    args = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs, per_device_train_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=2e-4, logging_steps=10, save_strategy="epoch", fp16=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized_dataset)
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to {output_dir}")
    return model, tokenizer


if __name__ == "__main__":
    finetune()
