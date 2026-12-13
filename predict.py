"""Проверка качества и создание CSV для исходных данных задания."""

import argparse
from pathlib import Path

from src.io import save_answer
from src.metrics import evaluate
from src.paths import ARTIFACTS, ROOT
from src.pipeline import Split, predict
from src.ranking import Ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "answer.csv", help="Куда записать результат test"
    )
    parser.add_argument("--split", choices=["val", "test", "both"], default="both")
    args = parser.parse_args()
    ranker = Ranker.load(ARTIFACTS / "ranker.json")
    if args.split != "test":
        val = Split.load("val")
        evaluate(val.rows, predict(val, ranker))
    if args.split != "val":
        test = Split.load("test")
        save_answer(test.rows, predict(test, ranker), args.output)
        print("Ответ проверен", args.output.resolve())


if __name__ == "__main__":
    main()
