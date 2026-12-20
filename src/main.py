import argparse
from pathlib import Path
from pandas import DataFrame


class PricePredictor:
    def __init__(self):
        pass

    def predict(self, payload: str | DataFrame):
        pass


def main():
    parser = argparse.ArgumentParser(
        prog="price_predictor",
        description="Предсказатель максимальной цены на основе диалогов"
    )
    parser.add_argument("--input", default="")
    parser.add_argument("--text", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = Path(args.output)
    payload = args.text

