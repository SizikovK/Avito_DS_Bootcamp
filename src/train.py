import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from src.prompt import get_prompt


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA для Qwen3-4B-Instruct")
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--output", type=Path, default=Path("artifacts/qwen3-price"))
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-limit", type=int, default=256, help="0 — вся внутренняя проверка")
    parser.add_argument("--seed", type=int, default=322)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.max_length < 1 or args.eval_limit < 0 or args.epochs <= 0:
        parser.error("max-length и epochs должны быть положительными, eval-limit >= 0")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Папка output не пуста: выберите другое имя")
    return args


def load_tokenizer(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_example(row, tokenizer, prompt, max_length):
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Обработай диалог: {row['payload']}"},
    ]
    prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    messages.append({"role": "assistant", "content": row["target"]})
    tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=False)

    if tokens[:len(prefix)] != prefix or len(tokens) <= len(prefix):
        raise ValueError("Не удалось определить границы ответа assistant")
    if len(tokens) > max_length:
        return None

    return {
        "input_ids": tokens,
        "attention_mask": [1] * len(tokens),
        "labels": [-100] * len(prefix) + tokens[len(prefix):],
    }


def prepare_examples(frame, tokenizer, max_length, name):
    prompt = get_prompt()
    examples = []
    for row in frame.to_dict("records"):
        example = encode_example(row, tokenizer, prompt, max_length)
        if example is not None:
            examples.append(example)

    print(f"{name}: {len(examples)} примеров, слишком длинных: {len(frame) - len(examples)}")
    if not examples:
        raise ValueError("Нет примеров для обучения или проверки: увеличьте max-length")
    return examples


def prepare_data(args, tokenizer):
    data = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    data = data.drop_duplicates()
    data = data.drop_duplicates(subset="chat_id", keep=False)
    if not data["chat_id"].is_unique or data["target"].str.strip().eq("").any():
        raise ValueError("Повторяющиеся chat_id или пустые target")
    train, evaluation = train_test_split(data, test_size=0.3, random_state=args.seed)
    if args.eval_limit:
        evaluation = evaluation.sample(min(args.eval_limit, len(evaluation)), random_state=args.seed)
    if set(train["payload"]) & set(evaluation["payload"]):
        print("Внимание: между частями есть одинаковые диалоги")
    return (
        prepare_examples(train, tokenizer, args.max_length, "train"),
        prepare_examples(evaluation, tokenizer, args.max_length, "eval"),
    )


class AnswerCollator:
    def __init__(self, pad_token_id):
        self.padding = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100}

    def __call__(self, examples):
        length = max(len(example["input_ids"]) for example in examples)
        return {
            key: torch.tensor([
                example[key] + [pad] * (length - len(example[key]))
                for example in examples
            ], dtype=torch.long)
            for key, pad in self.padding.items()
        }


def load_model(model_id, dtype):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map={"": 0}, dtype=dtype,
        attn_implementation="sdpa", quantization_config=quantization,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none",
    )
    model = get_peft_model(model, adapter)
    model.print_trainable_parameters()
    return model


def training_arguments(args, bf16):
    short_run = args.max_steps > 0
    return TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        learning_rate=1e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=bf16,
        fp16=not bf16,
        optim="paged_adamw_8bit",
        logging_steps=1 if short_run else 10,
        eval_strategy="no" if short_run else "epoch",
        save_strategy="no" if short_run else "epoch",
        save_total_limit=2,
        load_best_model_at_end=not short_run,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        report_to="none",
        seed=args.seed,
    )


def main():
    args = parse_args()
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError("Для обучения нужна NVIDIA GPU и CUDA-сборка PyTorch")
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.model)
    train, evaluation = prepare_data(args, tokenizer)
    if args.prepare_only:
        return

    bf16 = torch.cuda.is_bf16_supported()
    model = load_model(args.model, torch.bfloat16 if bf16 else torch.float16)
    trainer = Trainer(
        model=model,
        args=training_arguments(args, bf16),
        train_dataset=train,
        eval_dataset=evaluation,
        data_collator=AnswerCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Адаптер сохранён: {adapter_path}")


if __name__ == "__main__":
    main()
