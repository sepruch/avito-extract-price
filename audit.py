"""Сверка разбиений, метрик, файла ответа и прогнозов."""

import argparse
from pathlib import Path

from src import validation
from src.io import load_arrays, read_rows, train_digest
from src.metrics import evaluate
from src.paths import ARTIFACTS, ROOT
from src.pipeline import Split, get_scores, predict
from src.ranking import Ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=ROOT / "answer.csv")
    args = parser.parse_args()
    train = read_rows("train")
    val, test = Split.load("val"), Split.load("test")
    seen, clean = validation.overlaps([train, val.rows, test.rows])
    scores = load_arrays(ARTIFACTS / "oof.npz", train_digest())["scores"]
    expert = load_arrays(ARTIFACTS / "services_oof.npz", train_digest())["scores"]
    validation.control(train, val.rows, scores, expert, get_scores(val)["base"])
    ranker = Ranker.load(ARTIFACTS / "ranker.json")
    pred = predict(val, ranker)
    evaluate(val.rows, pred)
    for title, check in (
        ("Точные", lambda r: r["payload"] in seen),
        ("После нормализации", lambda r: validation.normalized(r) in clean),
    ):
        rest = [r for r in val.rows if not check(r)]
        output = {r["chat_id"]: pred[r["chat_id"]] for r in rest}
        print(
            f"{title}. Исключено {len(val.rows) - len(rest)}, Macro-F1 = {evaluate(rest, output, False):.6f}"
        )
    validation.spread(val.rows, pred)
    validation.check_csv(args.file, test.rows, predict(test, ranker))
    print("Все строки совпадают с пересчитанными прогнозами.")


if __name__ == "__main__":
    main()
