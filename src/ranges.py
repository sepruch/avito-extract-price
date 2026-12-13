"""Уточнение пропусков для диапазонов и числительных."""

import json
import re
from collections import defaultdict

import numpy as np

from . import models, spans
from .candidates import extract_spans
from .features import amount, labels
from .metrics import NONE

SMALL = dict(
    zip(
        (
            "ноль один два три четыре пять шесть семь восемь девять десять "
            "одиннадцать двенадцать тринадцать четырнадцать пятнадцать "
            "шестнадцать семнадцать восемнадцать девятнадцать"
        ).split(),
        range(20),
    )
)
SMALL.update({"одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полторы": 1.5})
SMALL.update(
    zip(
        "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
        range(20, 100, 10),
    )
)
SMALL.update(
    zip(
        "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
        range(100, 1000, 100),
    )
)
SCALES = dict.fromkeys("тысяч тысяча тысячи тысячу тыщ тыщи тыс".split(), 1000)
SCALES.update(dict.fromkeys("миллион миллиона миллионов лям ляма лямов млн".split(), 1000000))
UNIT = re.compile(
    r"^\s*[- ]?\s*(?:час\w*|мин\w*|сек\w*|утра|вечера|дн\w*|день|сут\w*|недел\w*|"
    r"мес\w*|лет|год\w*|года|раз\w*|чел\w*|штук\w*|шт|кг|км|мм|см|кв\w*|метр\w*|"
    r"соток|сотк\w*|эт\w*|комнат\w*|числ\w*|дек\w*|янв\w*|фев\w*|марта|апр\w*|"
    r"мая|июн\w*|июл\w*|авг\w*|сент\w*|окт\w*|нояб\w*|процент\w*)\b|^\s*[%:х×/]",
    re.I,
)


def as_digits(raw, category):
    """Нормализация только для признаков. Неоднозначные сочетания пропускаем."""
    words = raw.lower().split()
    if len(words) < 2:
        return None
    if words[-1] in ("рублей", "рубля", "рубль", "руб", "р"):
        words.pop()
    total, group, last_scale, last_part = 0, 0, 10**9, 1000
    for word in words:
        if word in SCALES:
            scale = SCALES[word]
            if scale >= last_scale:
                return None
            total += (group or 1) * scale
            group, last_part, last_scale = 0, 1000, scale
        elif word in SMALL:
            n = SMALL[word]
            if n >= last_part:
                if len(words) == 2 and 1 <= group <= 9 and n >= 100:
                    # «три пятьсот» в контексте жилья может означать 3,5 миллиона.
                    return str(int(group * 1000 + n) * (1000 if category == "Realty" else 1))
                return None
            group += n
            last_part = 100 if n >= 100 else 10 if n >= 20 else 0
        else:
            return None
    if last_scale == 1000000 and group >= 100:
        group *= 1000
    elif last_scale == 1000000 and group:
        return None
    return str(int(total + group)) if total + group >= 10 and (total + group) % 1 == 0 else None


def alternatives(text, category):
    spans = extract_spans(text)
    for k, s in enumerate(spans):
        raw, start, end = s["text"], s["start"], s["end"]
        if UNIT.search(text[end:]) or raw.endswith(".") or re.match(r"\d", text[end:]):
            continue
        if raw[0].isalpha():
            digits = as_digits(raw, category)
            if digits:
                yield "words", start, end, raw, digits
            continue
        if not k or not raw[0].isdigit():
            continue
        prev = spans[k - 1]
        if not re.fullmatch(r"\s*(?:[-–—‑]|до)\s*", text[prev["end"] : start], re.I):
            continue
        a, b = amount(prev["text"]), amount(raw)
        if not a or not b or raw.lower().endswith("м") and not raw.lower().endswith("лям"):
            continue
        if b >= 1000 * a and not re.search("[а-яa-z]", prev["text"], re.I):
            for factor in (1000000, 1000):
                if a * factor < b <= a * factor * 4:
                    a *= factor
                    break
        if not a < b <= a * 4 or raw.startswith("0"):
            continue
        left = prev["start"]
        if re.search(r"[\d:х×/]\s*$", text[:left], re.I):
            continue
        yield "range", left, end, raw, raw


# Единицы бывают и перед числом. Отделяем количество, размер, время и пробег.
BEFORE_UNIT = re.compile(
    r"\b(?:штук[аи]?|шт|количество|кв|квадрат(?:ов|а)?|метр(?:ов|а)?|минут[ыа]?|час(?:ов|а)?|"
    r"размер(?:ы|ом)?|человек[а]?|возраст|килограмм(?:ов|а)?|дней|тонн[ыа]?|километр(?:ов|а)?|"
    r"соток|пробег(?:ом)?|вес(?:ом)?|рост(?:ом)?|длин[аеы]|длиной)\s*[.:]?\s*(?:от\s+)?$",
    re.I,
)


def variants(rows, blocked=None):
    """Убираем нижнюю границу или заменяем числительное только в копии сообщения."""
    copies, records = [], []
    for i, row in enumerate(rows):
        msgs = json.loads(row["payload"])
        offset = 0
        for j, msg in enumerate(msgs):
            if msg["side"]:
                continue
            text = msg["text"]
            for kind, left, end, raw, numeric in alternatives(text, row["vertical"]):
                changed = text[:left] + numeric + text[end:]
                pos = next(
                    (
                        k
                        for k, s in enumerate(extract_spans(changed))
                        if s["start"] == left and s["text"] == numeric
                    ),
                    None,
                )
                if pos is None:
                    continue
                turns = msgs.copy()
                turns[j] = dict(msg, text=changed)
                if blocked is not None and BEFORE_UNIT.search(text[:left]):
                    blocked.add(len(records))
                copies.append(
                    dict(vertical=row["vertical"], payload=json.dumps(turns, ensure_ascii=False))
                )
                records.append((i, kind, raw, offset + pos, numeric))
            offset += len(extract_spans(text))
    return copies, records


def predict_aux(train_rows, excluded, copies, records):
    # Даже для контрольной проверки на train исключаем все изменённые диалоги из обучения.
    learn = [r for i, r in enumerate(train_rows) if i not in excluded]
    print("Обучаем дополнительную модель на", len(learn), "диалогах...", flush=True)
    train = models.prepare(learn)
    y = np.asarray(labels(learn, train[0]))
    other = models.prepare(copies)
    preds = models.fit_models(train, y, other)
    indices = spans.indices(other[0])
    result = []
    for j, (_, _, _, index, raw) in enumerate(records):
        k = indices[j][index]
        if other[0][k]["text"] != raw:
            raise ValueError("Нарушена привязка к кандидату")
        result.append(preds[k])
    return np.array(result)


THRESHOLD = {"range": 0.35, "words": 0.40}


def refine(rows, original, candidates, kinds=("range", "words")):
    """Заполняем только пропуски. Принятые на основном проходе цены оставляем без изменений."""
    out = original.copy()
    options = defaultdict(list)
    for i, kind, raw, score in candidates:
        if kind in kinds and score >= THRESHOLD[kind]:
            options[i].append((score, raw))
    for i, values in options.items():
        key = rows[i]["chat_id"]
        if original[key] == NONE:
            out[key] = max(values, key=lambda x: x[0])[1]
    return out
