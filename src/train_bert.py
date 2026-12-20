import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.decoding import DOC_STRIDE, MAX_LENGTH, QUESTION

MODEL_ID = "deepset/xlm-roberta-base-squad2"


def prepare_examples(data, tokenizer, question=QUESTION):
    examples = []
    skipped = 0

    for row in data.itertuples(index=False):
        context = ""
        spans = []

        for message in json.loads(row.payload):
            role = "Продавец" if message["side"] else "Покупатель"
            context += f"{role}: "
            text = message["text"]

            if not message["side"] and row.target != "NONE":
                position = text.find(row.target)
                while position != -1:
                    start = len(context) + position
                    spans.append((start, start + len(row.target)))
                    position = text.find(row.target, position + 1)

            context += text + "\n"

        if row.target != "NONE" and not spans:
            skipped += 1
            continue

        encoded = tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=MAX_LENGTH,
            stride=DOC_STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )

        row_examples = []
        has_answer = False
        for index, input_ids in enumerate(encoded["input_ids"]):
            offsets = encoded["offset_mapping"][index]
            context_tokens = [
                i for i, sequence in enumerate(encoded.sequence_ids(index))
                if sequence == 1
            ]
            start_position = end_position = input_ids.index(tokenizer.cls_token_id)

            for start, end in spans:
                start_tokens = [
                    i for i in context_tokens if offsets[i][0] <= start < offsets[i][1]
                ]
                end_tokens = [
                    i for i in context_tokens if offsets[i][0] < end <= offsets[i][1]
                ]
                if start_tokens and end_tokens:
                    start_position = start_tokens[0]
                    end_position = end_tokens[-1]
                    has_answer = True
                    break

            row_examples.append({
                "input_ids": input_ids,
                "attention_mask": encoded["attention_mask"][index],
                "start_positions": start_position,
                "end_positions": end_position,
            })

        if row.target == "NONE" or has_answer:
            examples.extend(row_examples)
        else:
            skipped += 1

    print(f"Диалогов: {len(data)}, пропущено: {skipped}, примеров: {len(examples)}")
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--output", type=Path, default=Path("artifacts/xlm-roberta-qa"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--full-train", action="store_true", help="Обучение на всём train без внутреннего разбиения")
    parser.add_argument("--eval-data", default="data/val.csv", help="Внешняя оценка для --full-train")
    args = parser.parse_args()
    if not args.prepare_only and args.output.exists() and any(args.output.iterdir()):
        parser.error("Папка output не пуста: выберите другое имя")

    set_seed(322)
    data = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    data = data.drop_duplicates()
    data = data.drop_duplicates(subset="chat_id", keep=False)
    data = data[data["target"].str.strip().ne("")]

    if args.full_train:
        train_data = data
        eval_data = pd.read_csv(args.eval_data, dtype=str, keep_default_na=False)
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=322)
        train_indices, eval_indices = next(splitter.split(data, groups=data["payload"]))
        train_data = data.iloc[train_indices]
        eval_data = data.iloc[eval_indices]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print("Train:")
    train = prepare_examples(train_data, tokenizer, args.question)
    print("Eval:")
    evaluation = prepare_examples(eval_data, tokenizer, args.question)

    if args.prepare_only:
        return

    model = AutoModelForQuestionAnswering.from_pretrained(args.model)
    short_run = args.max_steps > 0
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="no" if short_run else "epoch",
        save_strategy="no" if short_run else "epoch",
        save_total_limit=None if args.full_train else 2,
        load_best_model_at_end=not short_run and not args.full_train,
        metric_for_best_model="eval_loss" if not args.full_train else None,
        prediction_loss_only=True,
        report_to="none",
        seed=322,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=evaluation,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    trainer.save_model(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")


if __name__ == "__main__":
    main()
