"""Чтение исходных данных, безопасная запись ответа и загрузка оценок."""

import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .paths import DATA
from .validation import check_csv


def read_rows(split):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    path = DATA / f"{split}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def train_digest():
    return hashlib.sha256((DATA / "train.csv").read_bytes()).hexdigest()


def load_arrays(path, signature):
    with np.load(path, allow_pickle=False) as saved:
        if saved["digest"].item() != signature:
            raise ValueError(
                f"{path.name}: изменились данные или порядок кандидатов. "
                "Нужны исходные CSV и соответствующие оценки."
            )
        return {key: saved[key] for key in saved.files if key != "digest"}


def save_arrays(path, signature, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        np.savez_compressed(fp, digest=signature, **arrays)
    os.replace(tmp, path)


def save_answer(rows, answers, path):
    path = Path(path).resolve()
    # Существующий ответ только сверяем. Для другого результата нужен новый путь.
    if path.exists():
        check_csv(path, rows, answers)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False
    ) as fp:
        tmp = Path(fp.name)
        writer = csv.writer(fp)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], answers[r["chat_id"]]) for r in rows)
    try:
        check_csv(tmp, rows, answers)
        # Не перезаписываем файл, появившийся во время проверки.
        with path.open("xb") as dest:
            dest.write(tmp.read_bytes())
    finally:
        tmp.unlink(missing_ok=True)
