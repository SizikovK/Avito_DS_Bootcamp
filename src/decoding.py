from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.postprocess import clean_prediction


QUESTION = "Какую максимальную цену покупатель предложил или назвал приемлемой?"
NONE_THRESHOLD = 3.2
MAX_LENGTH = 384
DOC_STRIDE = 128
MAX_ANSWER_LENGTH = 32
TOP_K = 32


def format_context(messages):
    parts = []
    buyer_spans = []
    cursor = 0

    for message in messages:
        prefix = "Продавец: " if message["side"] else "Покупатель: "
        text = message["text"]
        if not message["side"]:
            start = cursor + len(prefix)
            buyer_spans.append((start, start + len(text)))
        parts.append(prefix + text)
        cursor += len(prefix) + len(text) + 1

    return "\n".join(parts), buyer_spans


def token_buyer_ids(offsets, sequence_ids, context, buyer_spans):
    ids = np.full(len(offsets), -1, dtype=np.int32)
    for index, ((start, end), sequence) in enumerate(zip(offsets, sequence_ids)):
        if sequence != 1 or start >= end:
            continue
        while start < end and context[start].isspace():
            start += 1
        while end > start and context[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        for buyer_id, (left, right) in enumerate(buyer_spans):
            if left <= start and end <= right:
                ids[index] = buyer_id
                break
    return ids


def top_spans(start_logits, end_logits, buyer_ids):
    length = len(start_logits)
    starts = np.arange(length)[:, None]
    ends = starts + np.arange(MAX_ANSWER_LENGTH)[None, :]
    safe_ends = np.minimum(ends, length - 1)

    valid = (ends < length) & (buyer_ids[starts] >= 0)
    valid &= buyer_ids[starts] == buyer_ids[safe_ends]
    scores = start_logits[starts] + end_logits[safe_ends]
    scores = np.where(valid, scores, -np.inf).ravel()

    count = int(np.isfinite(scores).sum())
    if count == 0:
        return []

    count = min(TOP_K, count)
    indices = np.argpartition(scores, -count)[-count:]
    indices = indices[np.argsort(-scores[indices], kind="stable")]
    return [
        (int(index // MAX_ANSWER_LENGTH),
         int(index // MAX_ANSWER_LENGTH + index % MAX_ANSWER_LENGTH),
         float(scores[index]))
        for index in indices
    ]


def decode_window(context, messages, buyer_spans, offsets, sequence_ids,
                  input_ids, start_logits, end_logits, cls_token_id):
    cls_index = input_ids.index(cls_token_id)
    none_score = float(start_logits[cls_index] + end_logits[cls_index])
    buyer_ids = token_buyer_ids(offsets, sequence_ids, context, buyer_spans)

    for start, end, score in top_spans(start_logits, end_logits, buyer_ids):
        left, right = offsets[start][0], offsets[end][1]
        if left >= right:
            continue
        answer = clean_prediction(context[left:right], messages)
        if answer != "NONE":
            return answer, score - none_score

    return "NONE", -np.inf


class PricePredictor:
    def __init__(self, model_path: Path, batch_size: int | None = None,
                 question: str = QUESTION, threshold: float = NONE_THRESHOLD):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path).to(self.device).eval()
        self.batch_size = batch_size or (16 if self.device.type == "cuda" else 1)
        self.question = question
        self.threshold = threshold

    @torch.inference_mode()
    def predict(self, dialogues: list[dict]) -> list[str]:
        predictions = []
        for start in range(0, len(dialogues), 128):
            batch = dialogues[start:start + 128]
            messages = [row["messages"] for row in batch]
            formatted = [format_context(dialogue) for dialogue in messages]
            contexts = [item[0] for item in formatted]
            encoded = self.tokenizer(
                [self.question] * len(batch),
                contexts,
                truncation="only_second",
                max_length=MAX_LENGTH,
                stride=DOC_STRIDE,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=True,
                return_tensors="pt",
            )
            mapping = encoded["overflow_to_sample_mapping"].tolist()
            best_answers = ["NONE"] * len(batch)
            best_scores = [-np.inf] * len(batch)

            for first in range(0, len(mapping), self.batch_size):
                last = min(first + self.batch_size, len(mapping))
                inputs = {
                    key: encoded[key][first:last].to(self.device)
                    for key in ("input_ids", "attention_mask")
                    if key in encoded
                }
                output = self.model(**inputs)
                starts = output.start_logits.detach().float().cpu().numpy()
                ends = output.end_logits.detach().float().cpu().numpy()

                for local, window_index in enumerate(range(first, last)):
                    sample = mapping[window_index]
                    answer, score = decode_window(
                        contexts[sample],
                        messages[sample],
                        formatted[sample][1],
                        encoded["offset_mapping"][window_index].tolist(),
                        encoded.sequence_ids(window_index),
                        encoded["input_ids"][window_index].tolist(),
                        starts[local],
                        ends[local],
                        self.tokenizer.cls_token_id,
                    )
                    if score > best_scores[sample]:
                        best_answers[sample] = answer
                        best_scores[sample] = score

            predictions.extend(
                answer if score > self.threshold else "NONE"
                for answer, score in zip(best_answers, best_scores)
            )
        return predictions
