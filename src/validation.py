"""Проверки разбиений, метрик и формата ответа."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .metrics import NONE, VERTICALS, evaluate, score_vertical

NAMES = ("train", "val", "test")


def normalized(row):
    # Сохраняем роли, порядок сообщений и числа. Игнорируем регистр и пробельные различия.
    return tuple(
        (m["side"], " ".join(m["text"].casefold().split())) for m in json.loads(row["payload"])
    )


def overlaps(splits):
    ids = [set(r["chat_id"] for r in rows) for rows in splits]
    raw = [set(r["payload"] for r in rows) for rows in splits]
    normal = [set(map(normalized, rows)) for rows in splits]
    groups = defaultdict(list)
    for r in splits[0]:
        groups[r["chat_id"]].append(r)
    repeat = [g for g in groups.values() if len(g) > 1]
    conflict = [g for g in repeat if len({r["target"] for r in g}) > 1]
    print("Повторяющихся ID в train", len(repeat), "с разной разметкой", len(conflict))
    for i, j in combinations(range(3), 2):
        print(
            f"{NAMES[i]} / {NAMES[j]}  общие ID {len(ids[i] & ids[j])}, "
            f"точные диалоги {len(raw[i] & raw[j])}, после нормализации {len(normal[i] & normal[j])}"
        )
    for rows, keys in zip(splits[1:], ids[1:]):
        if len(rows) != len(keys):
            raise ValueError("Повтор ID в val или test")
    return raw[0], normal[0]


def check_csv(path, rows, expected=None):
    """Проверка независимо от функции сохранения. Порядок строк произвольный."""
    by_id = {r["chat_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Повтор ID в test")
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter=",", strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Неверный заголовок")
        for record in reader:
            if len(record) != 2:
                raise ValueError(f"Строка {reader.line_num}. Число столбцов")
            key, text = record
            if key not in by_id or key in result:
                raise ValueError(f"Строка {reader.line_num}. Неизвестный или повторный ID")
            if not text.strip() or text != text.strip():
                raise ValueError(f"Строка {reader.line_num}. Пустой ответ или лишние пробелы")
            if text != NONE and not any(
                not m["side"] and text in m["text"] for m in json.loads(by_id[key]["payload"])
            ):
                raise ValueError(
                    f"Строка {reader.line_num}. Нет точной подстроки в репликах покупателя"
                )
            result[key] = text
    if set(result) != set(by_id):
        raise ValueError("Пропущены диалоги")
    if expected is not None and result != expected:
        raise ValueError("Содержимое CSV отличается от пересчитанных прогнозов v11")
    empty = sum(x == NONE for x in result.values())
    print(
        "CSV проверен. Строк",
        len(result),
        "цен",
        len(result) - empty,
        "NONE",
        empty,
        "с запятой в цене",
        sum("," in x for x in result.values()),
    )
    print("SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def spread(rows, predictions, draws=10000):
    """Стратифицированные повторные выборки с возвращением внутри каждой вертикали."""
    rng = np.random.default_rng(42)
    parts = []
    print("\nV11 на val. Центральные 95% результатов повторных выборок")
    for cat in VERTICALS:
        pairs = [(r["target"], predictions[r["chat_id"]]) for r in rows if r["vertical"] == cat]
        observed = score_vertical(pairs)
        counts = Counter(
            (int(t != NONE) + int(p != NONE), 2 * int(p != NONE and p == t)) for t, p in pairs
        )
        values = np.asarray(list(counts))
        probs = np.asarray(list(counts.values())) / len(pairs)
        denominator, numerator = (rng.multinomial(len(pairs), probs, size=draws) @ values).T
        simulated = numerator / np.maximum(denominator, 1)
        parts.append(simulated)
        low, high = np.quantile(simulated, [0.025, 0.975])
        print(f"{cat:10s} {observed['f1']:.6f}    [{low:.6f}, {high:.6f}]")
    low, high = np.quantile(np.mean(parts, axis=0), [0.025, 0.975])
    print(f"Macro-F1   {evaluate(rows, predictions, False):.6f}    [{low:.6f}, {high:.6f}]")
    print("Диапазон описывает разброс на val. Он не учитывает подбор правил по val.")


def control(rows, val, scores, expert, baseline):
    """Контроль только первого уровня. По одному прогнозу на каждую исходную строку."""
    from sklearn.model_selection import StratifiedGroupKFold

    from . import features, models, spans

    examples = features.build_dataset(rows)
    service = np.array([e["facts"]["vertical"] == "Services" for e in examples])
    scores[service] = expert
    if len(scores) != len(examples) or not np.isfinite(scores).all():
        raise ValueError("Проверь сохранённые оценки")

    def labels(dataset, ex, values):
        by_row = spans.indices(ex)
        out = []
        for i, row in enumerate(dataset):
            ids = by_row[i]
            leader = max(ids, key=lambda j: values[j]) if ids else None
            if leader is not None and values[leader] >= models.THRESHOLDS[row["vertical"]]:
                out.append(ex[leader]["text"])
            else:
                out.append(NONE)
        return out

    predictions = labels(rows, examples, scores)
    print("\nКонтроль классических моделей. Это не оценка всей v11")
    print("Выборка       Goods  Transport   Realty  Services   Macro-F1")

    def report(name, dataset, answers, indices):
        parts = defaultdict(list)
        for i in indices:
            parts[dataset[i]["vertical"]].append((dataset[i]["target"], answers[i]))
        fs = [score_vertical(parts[c])["f1"] for c in VERTICALS]
        print(f"{name:10s} {fs[0]:8.4f} {fs[1]:9.4f} {fs[2]:8.4f} {fs[3]:9.4f} {np.mean(fs):10.6f}")

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    strata = [r["vertical"] + str(r["target"] != NONE) for r in rows]
    groups = [r["chat_id"] for r in rows]
    for k, (fit, check) in enumerate(splitter.split(rows, strata, groups), 1):
        if {groups[i] for i in fit} & {groups[i] for i in check}:
            raise ValueError("Один чат в обучении и проверке")
        report(f"Часть {k}", rows, predictions, check)
    report("Все части", rows, predictions, range(len(rows)))
    freq = Counter(groups)
    report("Без дублей", rows, predictions, [i for i, k in enumerate(groups) if freq[k] == 1])
    val_pred = labels(val, features.build_dataset(val), baseline)
    report("val", val, val_pred, range(len(val)))
