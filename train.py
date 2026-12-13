"""Обучение отдельных компонентов извлечения цен."""

import argparse

from src.io import read_rows
from src.paths import ARTIFACTS
from src.training import fit_ranker, refresh_classical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["ranker", "classical", "tiny", "conversation"],
        default="ranker",
        help="По умолчанию обучается ранжирование по сохранённым прогнозам train",
    )
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=8)
    parser.add_argument("--check", action="store_true", help="Проверка нейросети на 64 кандидатах")
    args = parser.parse_args()
    if args.stage in ("tiny", "conversation"):
        try:
            from src.neural.training import run

            run(args.stage, args.batch, args.check)
        except ModuleNotFoundError as e:
            raise SystemExit(
                f"Нет модуля {e.name}. Для дообучения нужны зависимости из requirements-gpu.txt."
            ) from e
        return
    if args.check:
        parser.error("--check применяется только с --stage tiny или --stage conversation")
    rows = read_rows("train")
    if args.stage == "classical":
        refresh_classical(rows)
    ranker = fit_ranker(rows)
    path = ARTIFACTS / "ranker.json"
    ranker.save(path)
    print("Сохранены веса ранжирования", path)


if __name__ == "__main__":
    main()
