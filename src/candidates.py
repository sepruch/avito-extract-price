"""Базовые варианты цены и их позиции в исходной реплике."""

import re

# Сохраняем исходные индексы даже при обработке неразрывных пробелов.
SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"\d+(?:(?:{SPACE}\d{{3}}(?!\d))|(?:[.,]\d+))*"

# Закрытый словарь числительных можно расширять по ошибкам train.
WORD = (
    r"один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|"
    r"десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|"
    r"сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
    r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|"
    r"полтор[аы]|тысяч[ауи]|тыщу|мил{1,2}ион(?:а|ов)?|мильон|полмиллиона|"
    r"лям|лимон|сотку|полтинник|десятку|пят[её]рку|двестиписят|лямон"
)
# От одного до пяти слов, например «двадцать пять» или «миллион двести».
WORD_NUMBER = rf"\b(?:{WORD})\b(?:{SPACE}+(?:{WORD})\b){{0,4}}"

THOUSAND = r"(?:тысяч(?:а|и|у|е)?|тысч|тыс|тыщ[ауи]?|тыр|тис|тыч|кк|к|k|т)"
MILLION = r"(?:мил{1,2}ион(?:а|ов)?|мильон|млн|мил|мл|лям(?:а|ов)?|лимон(?:а|ов)?|м)"
CURRENCY = r"(?:рублей|рубля|рубль|руб|рэ|р|доллар(?:а|ов)?|евро|дирхам)"
SEP = rf"{SPACE}*\.?{SPACE}*"
# Буква сразу после цифр допустима: «2000заберу» содержит цену 2000.
# Проверяем границу только у суффикса: «200км» не должно дать «200к».
MONEY = rf"(?:[₽$€]|{CURRENCY}(?![а-яёa-z]))"
END_SCALE = rf"(?:(?![а-яёa-z])|(?={MONEY}))"
SCALE = rf"(?:{MILLION}|{THOUSAND}){END_SCALE}"
PRICE_PATTERN = re.compile(
    rf"(?:{NUMBER}|{WORD_NUMBER})"
    rf"(?:{SEP}{SCALE})?"
    rf"(?:{SEP}{MONEY})?",
    re.IGNORECASE,
)

# Для записи «1 млн 200 тысяч» добавляем составной вариант.
# Оба исходных фрагмента остаются в списке на случай неоднозначности.
COMPOUND = re.compile(
    rf"(?:{NUMBER}{SPACE}*{MILLION}|\b(?:мил{{1,2}}ион|лям))"
    rf"{SPACE}*\d{{1,3}}(?!\d)(?:{SPACE}*{THOUSAND}{END_SCALE})?"
    rf"(?:{SEP}{MONEY})?",
    re.IGNORECASE,
)

# В train текст иногда содержит буквальные последовательности \uD83C\uDF38.
# Вставляем столько же символов #: позиции совпадений остаются правильными.
SERVICE = re.compile(r"<[A-Z_0-9]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
ABBREVIATION = re.compile(r"(?:т\.\s*р|млн|тыс|руб|т|р)$", re.I)


def extract_spans(text):
    """Каждый результат — словарь с исходным текстом и границами [start, end)."""
    masked = SERVICE.sub(lambda m: "#" * len(m.group()), text)
    spans = []
    matches = list(PRICE_PATTERN.finditer(masked)) + list(COMPOUND.finditer(masked))
    for match in sorted(matches, key=lambda m: m.start()):
        start, end = match.span()
        spans.append({"text": text[start:end], "start": start, "end": end})
        # Точка может быть частью сокращения или завершать предложение.
        if text[end : end + 1] == "." and ABBREVIATION.search(match.group()):
            spans.append({"text": text[start : end + 1], "start": start, "end": end + 1})
    return spans


def extract_candidates(text):
    """Сохраняем старый интерфейс для check_candidates.py."""
    return [span["text"] for span in extract_spans(text)]


def mark_candidate(text, span):
    """Размечаем конкретное вхождение для будущих N-грамм."""
    left = text[: span["start"]].rstrip()
    right = text[span["end"] :].lstrip()
    return f"{left} PRICE {right}".strip()
