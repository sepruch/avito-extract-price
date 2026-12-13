"""Контекст, числовые признаки и разметка кандидатов."""

import json
import re

from .candidates import SERVICE, extract_spans, mark_candidate


def clean(text):
    """Чистим только контекст. Сама цена остаётся в исходном написании."""
    text = SERVICE.sub(" ", text).lower().replace("ё", "е")
    return " ".join(text.split())


def amount(raw):
    """Грубая оценка величины для сравнения чисел. Не меняет текст ответа."""
    s = "".join(raw.lower().split())
    number = re.match(r"\d+(?:[.,]\d+)*", s)
    if not number:
        return None  # Число словами не переводим в цифры.
    parts = re.split("[.,]", number.group())
    if len(parts) == 2 and len(parts[1]) <= 2:
        value = float(".".join(parts))
    else:
        value = float("".join(parts))
    unit = s[number.end() :].lstrip(".")
    if unit.startswith(("млн", "мил", "лям", "кк", "мл")):
        return value * 1_000_000
    if unit.startswith(("к", "k", "т")):
        return value * 1000
    return value


def make_candidates(messages, vertical):
    """Один диалог → список кандидатов. У функции нет доступа к target."""
    buyer = []
    seller = []
    for i, message in enumerate(messages):
        for span in extract_spans(message["text"]):
            if message["side"]:
                seller.append((i, span["text"]))
            else:
                buyer.append((i, span))

    values = [amount(span["text"]) for i, span in buyer]
    result = []
    for j, (i, span) in enumerate(buyer):
        text = messages[i]["text"]
        raw = span["text"]
        left = clean(text[: span["start"]])
        right = clean(text[span["end"] :])
        # Берём до 80 символов с каждой стороны. PRICE указывает нужное вхождение.
        window = mark_candidate(text, span)
        center = len(text[: span["start"]].rstrip())
        context = clean(window[max(0, center - 80) : center + 87])

        previous = ""
        for msg in reversed(messages[:i]):
            if msg["side"]:
                previous = clean(msg["text"])[-120:]
                break
        reply = ""
        for msg in messages[i + 1 :]:
            if msg["side"]:
                reply = clean(msg["text"])[:120]
                break

        # Словарь станет частью строки X. True кодируется единицей, False — нулём.
        digits = re.sub(r"\D", "", raw)
        currency = bool(re.search(r"руб|р\.?$|₽|€|\$", raw.lower()))
        unit = re.sub(r"[\d,.\s]", "", raw.lower())
        value = values[j]
        others = [x for x in values if x is not None and x != value]
        left_words = re.findall(r"[а-яa-z]+|\d+", left)
        right_words = re.findall(r"[а-яa-z]+|\d+", right)
        facts = {
            "vertical": vertical,
            "after_za": bool(re.search(r"\bза$", left)),
            "seller_said_before": any(k < i and s == raw for k, s in seller),
            "seller_repeats": any(k > i and s == raw for k, s in seller),
            "only_candidate": len(buyer) == 1,
            "first_candidate": j == 0,
            "last_candidate": j == len(buyer) - 1,
            "first_message": i == 0,
            "whole_message": not left_words and not right_words,
            "starts_message": not left_words,
            "ends_message": not right_words,
            "short_message": len(text) <= 35,
            "many_numbers": len(buyer) >= 5,
            "has_currency": currency,
            "ends_period": raw.endswith("."),
            "ends_tr": bool(re.search(r"т\. *р\.$", raw.lower())),
            "letters_touch_left": bool(re.search(r"[а-яa-z]$", text[: span["start"]].lower())),
            "numeric_tail": len(digits) > 8,
            "short_reply": len(reply) < 35,
            "limit": bool(
                re.search(r"бюджет|не более|не больше|максимум|потолок|на руках|рассчитыв", context)
            ),
            "reply_refusal": bool(
                re.search(
                    r"\bнет\b|не готов|не продам|мало|ниже|не отдам|без торга|не могу|не получится|не интерес",
                    reply,
                )
            ),
            "seller_questions": bool(
                re.search(r"бюджет|сколько|рассчитыв|предлаг|за какую|какая цена", previous)
            ),
            "sale": bool(
                re.search(r"продаю|продам|продать|отдам|отдаю|за сколько возьм|хочу за", context)
            ),
            "unit": unit or "bare",
            "word_number": not digits,
            "digits": str(min(8, len(digits))),
            "digits_by_vertical": vertical + str(min(8, len(digits))),
            "round_10": digits.endswith("0"),
            "round_100": digits.endswith("00"),
            "round_1000": digits.endswith("000"),
            "is_year": value is not None and 1950 <= value <= 2035 and value != 2000,
            "has_decimal": bool(re.search(r"\d[.,]\d", raw)),
            "bigger": value is not None and bool(others) and value > max(others),
            "similar_higher": value is not None and any(value < x <= value * 2 for x in others),
            "similar_lower": value is not None and any(value / 2 <= x < value for x in others),
            "range_end": bool(re.search(r"\d\s*(?:[-–—]|до)$", left)),
            "range_start": bool(re.match(r"[-–—]\s*\d|до\s*\d", right)),
            "budget": bool(re.search(r"бюджет.{0,25}$|максимум$|пределах$", left)),
            "offer": bool(
                re.search(r"заб[еи]р|отдад|возьм|продад|куплю|договор|предлож|готов|сдад", context)
            ),
            "discount": bool(re.search(r"доплат|скидк|скин|залог|предоплат", context)),
            "measures": bool(
                re.match(
                    r"(?:см|мм|м²|км|шт|час|дн|лет|год|метр|суток|чел|кг|кв|%|[:хx×]\s*\d)", right
                )
            ),
            "question": "?" in right[:12],
            "prev_word": left_words[-1][:5] if left_words else "^",
            "next_word": right_words[0][:5] if right_words else "$",
        }
        # Короткие начала слов устойчивы к разным окончаниям.
        for side, words in [("left", left_words[::-1]), ("right", right_words)]:
            for word in words[:5]:
                if not word.isdigit():
                    facts[side + "_" + word[:4]] = 0.6
        result.append(
            {"text": raw, "context": context, "previous": previous, "reply": reply, "facts": facts}
        )
    return result


def build_dataset(rows):
    """Позиция строки связывает кандидата с диалогом даже при повторе chat_id в train."""
    examples = []
    for index, row in enumerate(rows):
        messages = json.loads(row["payload"])
        for candidate in make_candidates(messages, row["vertical"]):
            candidate["row"] = index
            examples.append(candidate)
    return examples


def labels(rows, examples):
    """Слабая разметка по совпадению текста. Если цена повторилась, совпадут все вхождения."""
    return [int(c["text"] == rows[c["row"]]["target"]) for c in examples]
