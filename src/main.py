import argparse
import csv
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

MODEL_URL = "https://github.com/SizikovK/Avito_DS_Bootcamp/releases/download/bert-v1.0/xlm-roberta-qa-4epochs.tar.gz"
MODEL_PATH = Path("artifacts/xlm-roberta-qa-extra-2/model")
QUESTION = "Какую максимальную цену покупатель предложил или назвал приемлемой?"


def parse_dialogue(text):
    messages = json.loads(text)
    if not isinstance(messages, list) or not messages:
        raise ValueError("Диалог должен быть непустым JSON-массивом")
    for message in messages:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("text"), str)
            or type(message.get("side")) is not bool
        ):
            raise ValueError("Каждое сообщение должно содержать text (строка) и side (true/false)")
    return messages


def load_dialogues(args):
    if args.text is not None:
        return [{"chat_id": "input", "messages": parse_dialogue(args.text)}]

    with args.file.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"chat_id", "payload"}.issubset(reader.fieldnames or []):
            raise ValueError("В CSV нужны колонки chat_id и payload")
        dialogues = []
        seen = set()
        for row in reader:
            chat_id = row["chat_id"]
            if not chat_id or chat_id in seen:
                raise ValueError(f"Пустой или повторяющийся chat_id: {chat_id!r}")
            try:
                messages = parse_dialogue(row["payload"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"Чат {chat_id}: {error}") from error
            dialogues.append({"chat_id": chat_id, "messages": messages})
            seen.add(chat_id)
    if not dialogues:
        raise ValueError("В CSV нет диалогов")
    return dialogues


def ensure_model(path):
    if (path / "config.json").is_file():
        return path
    if path != MODEL_PATH:
        raise ValueError(f"Модель не найдена: {path}")
    if path.exists():
        raise ValueError(f"Папка {path} существует, но не содержит config.json")

    path.parent.mkdir(parents=True, exist_ok=True)
    print("Скачивание модели из GitHub Releases...", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        temporary = Path(temporary)
        archive_path = temporary / "model.tar.gz"
        urlretrieve(MODEL_URL, archive_path)
        unpacked = temporary / "unpacked"
        unpacked.mkdir()
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(unpacked, filter="data")
        configs = list(unpacked.rglob("config.json"))
        if len(configs) != 1:
            raise ValueError("В архиве должна быть одна папка модели с config.json")
        shutil.move(str(configs[0].parent), str(path))
    return path


class PricePredictor:
    def __init__(self, model_path, batch_size=None):
        import torch
        from transformers import pipeline

        gpu = torch.cuda.is_available()
        self.batch_size = batch_size or (16 if gpu else 1)
        self.model = pipeline(
            "question-answering",
            model=str(model_path),
            tokenizer=str(model_path),
            device=0 if gpu else -1,
        )

    def predict(self, dialogues):
        inputs = [
            {
                "question": QUESTION,
                "context": "\n".join(
                    f"{'Продавец' if message['side'] else 'Покупатель'}: {message['text']}"
                    for message in dialogue["messages"]
                ),
            }
            for dialogue in dialogues
        ]
        answers = self.model(
            inputs,
            batch_size=self.batch_size,
            handle_impossible_answer=True,
            max_seq_len=384,
            doc_stride=128,
            max_answer_len=32,
        )
        if isinstance(answers, dict):
            answers = [answers]
        if len(answers) != len(dialogues):
            raise ValueError("Число ответов модели не совпало с числом диалогов")
        return [answer["answer"].strip().rstrip("? \n\r\t") or "NONE" for answer in answers]


def save_predictions(path, dialogues, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(
            (dialogue["chat_id"], prediction)
            for dialogue, prediction in zip(dialogues, predictions)
        )


def main():
    parser = argparse.ArgumentParser(description="Максимальная цена покупателя из диалога")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", "--input", dest="file", type=Path, help="CSV с chat_id и payload")
    source.add_argument("--text", help="JSON-массив сообщений одного диалога")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size должен быть положительным")
    if args.file is not None and args.file.resolve() == args.output.resolve():
        parser.error("Входной и выходной файлы должны различаться")
    try:
        dialogues = load_dialogues(args)
        model_path = ensure_model(args.model)
        predictor = PricePredictor(model_path, args.batch_size)
        predictions = predictor.predict(dialogues)
        if args.text is not None:
            print(predictions[0])
        else:
            save_predictions(args.output, dialogues, predictions)
            print(f"Сохранено {len(predictions)} предсказаний: {args.output}")
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
