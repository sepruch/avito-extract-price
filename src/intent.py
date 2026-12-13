"""Определение намерения в услугах."""

import re

from . import spans
from .metrics import NONE

SERVICE = "Services"
MINIMUM = 0.10

WISH = re.compile(
    r"\b(?:думал[аи]?|рассчитыва[лую]\w*|расс?чит\w*|надеял\w*|планир\w*|"
    r"хотелось бы|хотел[аи]?|ориентир(?:уюсь|овочно|овочная|овался|овалась|уемся)|могу потратить|могу заплатить|"
    r"готов[ыа]? (?:отдать|заплатить|платить)|выделить|уложиться)\b.{0,20}$"
)
SELL = re.compile(
    r"(?:^|[.!?,]\s*|\bя\s+)(?:отдам|сдам|продам|продаю|сдаю|могу отдать|готов продать|хочу продать)\s+за$"
)
INTENT = re.compile(
    r"\b(?:беру|куплю|давайте|готов\w*|можете|можно|сможете|устроит|заберу|хочу|сделаете|соглас\w*|взял бы|оплачу|дам)\b"
)


def signal(e):
    ctx = e["context"]
    left_context, _, right_context = ctx.partition("price")
    left = left_context[-55:].strip()
    right = right_context[:50].strip()
    if SELL.search(left) and not INTENT.search(right):
        return "sell"
    if re.search(
        r"\b(?:не готов\w*|не могу|продать|скидк\w*|доплат\w*|сбросить|скинуть|доставк\w*)\b.{0,23}$",
        left,
    ):
        return ""
    if re.match(
        r"^(?::\s*\d|(?:час\w*|минут\w*|дн\w*|день|штук\w*|месяц\w*|лет|год\w*|кг|км|шт)\b)", right
    ):
        return ""
    if WISH.search(left) or re.match(r"^(?:смогу |могу |хотел\w* )?уложи", right):
        return "wish"
    return ""


def revise(current, candidates):
    """Проверяем только намерение, связанное с конкретным числом."""
    if not candidates:
        return current, ""
    if current != NONE:
        same = [e for e, _ in candidates if e["text"] == current]
        if same and all(signal(e) == "sell" for e in same):
            return NONE, "sell"
        return current, ""
    e, confidence = max(candidates, key=lambda pair: pair[1])
    blocked = any(e["facts"][name] for name in ("measures", "discount", "is_year"))
    if confidence >= MINIMUM and signal(e) == "wish" and not blocked:
        return e["text"], "wish"
    return current, ""


def update(rows, current, examples, scores):
    groups = spans.indices(examples)
    result = current.copy()
    for i, row in enumerate(rows):
        if row["vertical"] != SERVICE:
            continue
        key = row["chat_id"]
        options = [(examples[j], scores[j]) for j in groups[i]]
        result[key], _ = revise(current[key], options)
    return result
