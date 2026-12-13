"""Альтернативные границы суммы и выбор исходной подстроки."""

import json
import re
from collections import defaultdict

from .candidates import SERVICE
from .candidates import extract_spans as original_spans
from .features import amount
from .metrics import NONE

GAP = r"[ \t\u00a0\u202f]"
SUFFIX = rf"(?:{GAP}*(?:тысяч[аи]?|тыс|тыщ|тр|т\.(?:руб|р)|[ткkм]|млн|миллион(?:а|ов)?)\b)?(?:{GAP}*(?:рублей|рубля|руб|р|₽|\$|€)(?![а-яёa-z]))?"
NUM = rf"\d+(?:[.,]\d+|{GAP}\d{{3}}(?!\d))*"
ORDINARY = rf"{NUM}{SUFFIX}"
RULES = {
    # Разделитель тысяч, необычная десятичная запись, пробелы рядом с точкой.
    "apostrophe": rf"\d{{1,4}}(?:['’‘ʼ]\d{{1,3}})+(?!\d){SUFFIX}",
    "groups": rf"\d{{1,4}}(?:{GAP}*[.,:/]{GAP}*\d{{3}})+(?!\d)(?:{GAP}*\.(?={GAP}*тыс))?{SUFFIX}",
    "decimal": rf"\d{{1,2}}(?:{GAP}+[.,]{GAP}*|[.,]{GAP}+)\d{{1,2}}(?!\d){SUFFIX}",
    "spaces": rf"\d{{1,3}}(?:{GAP}{{2,}}\d{{3}})+(?!\d){SUFFIX}",
    "zero": rf"\d{{1,5}}{GAP}*[оo]{{1,3}}\b{SUFFIX}",
    "short_group": rf"\d{{2,4}}{GAP}00[₽$€]",
    # В «тысяч 10» единица идёт первой.
    "prefix": rf"\b(?:тысяч[аи]?|тыс\.?|тыщ[аи]?|мил|млн|лям|рубля){GAP}+\d{{1,4}}(?:[.,]\d{{1,2}})?(?!\d)",
    "slang": rf"\b(?:единичку|пятнашку|сотню|тыс|тыщ|пару{GAP}+(?:т|тысяч|тыщ))\b",
    "colloquial": rf"{NUM}(?:-?ку|[-‑]?(?:ть|ка|ки)|ток)\b",
    "misspelling": rf"{NUM}{GAP}*(?:т[ыи]с[яиа]ч[аеи]?|т[ыи]ш|т[ыи]м|тсч|тч|тщ|тыш[аи]|тсяч|тысч|рубле|рубл|рб|рт|лур|ҳазор)\b",
    "mixed": rf"{NUM}{GAP}*\.?{GAP}*(?:миль|мил|млн|м|лям)[. \u00a0]*\d{{3}}(?:[.,]000)?(?!\d){SUFFIX}",
    "unit": rf"{NUM}{GAP}*(?:м\.л\.?н?|м{GAP}+л\.н\.?|десятка|штук)\b",
    "abbr": rf"{NUM},{GAP}*т\.{GAP}*(?:р|руб|₽)",
    "rate": rf"{ORDINARY}{GAP}*/{GAP}*(?:мес(?:яц)?|час|сутки|день|кг|м[²2]|кв\.?{GAP}*м)\b",
    "utilities": rf"{ORDINARY}(?:\+{GAP}*|\.?{GAP}*с{GAP}+)(?:к\.?{GAP}*у|коммуналк[ауи])\b",
}
PATTERNS = [(name, re.compile(r"(?<!\d)" + expr, re.I)) for name, expr in RULES.items()]


def additions(text, old):
    """Добавляем альтернативные границы. Все позиции отсчитываются в исходной строке."""
    masked = SERVICE.sub(lambda m: "#" * len(m.group()), text)
    seen = {(s["start"], s["end"]) for s in old}
    if not old and not re.search(r"\d|тыс|тыщ|пару|единичку|пятнашку|сотню", masked, re.I):
        return
    for rule, pattern in PATTERNS:
        for match in pattern.finditer(masked):
            start, end = match.span()
            if (start, end) in seen:
                continue
            raw = text[start:end]
            if rule == "prefix" and re.match(r"\s*[-–—]\s*\d", text[end:]):
                continue
            # Убираем неоднозначные записи времени, размеров и перечней.
            if rule == "groups" and ":" in raw and ":000" not in raw:
                continue
            if rule == "groups" and re.search(r"\d\s*[.,]\s{2,}[1-9]", raw):
                continue
            if rule == "groups" and re.match(r"\d{4}\s*[.,]\s*[1-9]", raw):
                continue
            if rule == "spaces" and not re.search(r"\s000", raw):
                continue
            if rule == "apostrophe" and re.search(r"['’‘ʼ]\d{1,2}['’‘ʼ]", raw):
                continue
            if rule == "decimal" and not re.search(r"\s[.,]|[ткм₽]|руб", raw, re.I):
                continue
            if rule == "groups" and re.search(r"\d{3}[/,]\s*[1-9]", raw):
                continue
            if rule in {"slang", "prefix"} and re.search(r"\d\s*\.?\s*$", masked[:start]):
                continue
            if any(s["start"] <= start and s["end"] >= end for s in old):
                continue
            seen.add((start, end))
            yield {"start": start, "end": end, "text": text[start:end], "rule": rule}


def extract_spans(text):
    old = original_spans(text)
    return sorted(old + list(additions(text, old)), key=lambda s: (s["start"], s["end"]))


def extract_candidates(text):
    return [s["text"] for s in extract_spans(text)]


def proxy(span):
    """Как похожая сумма выглядела бы в привычной для модели записи."""
    raw, rule = span["text"].lower(), span["rule"]
    first = re.search(NUM, raw)
    if rule == "prefix":
        size = (
            " млн"
            if raw.startswith(("мил", "млн", "лям"))
            else " руб"
            if raw.startswith("руб")
            else " тысяч"
        )
        return first.group() + size
    if rule == "misspelling":
        return first.group() + (" руб" if re.search(r"руб|рб|рт", raw) else " тыс")
    if rule == "mixed":
        parts = re.findall(r"\d+", raw)
        return parts[0] + " млн " + parts[1]
    if rule == "zero":
        return re.sub("[оo]", "0", raw)
    if rule in {"apostrophe", "groups", "decimal", "spaces", "short_group"}:
        joined = re.sub(r"\s+", "", raw)
        return re.sub("['’‘ʼ:/]", ".", joined)
    if rule == "colloquial":
        return first.group()
    if rule == "abbr":
        return first.group() + " тыс руб"
    if rule == "slang":
        if raw.startswith("пару"):
            return "две тысячи"
        return {
            "тыс": "тысячу",
            "тыщ": "тысячу",
            "пятнашку": "пятнадцать",
            "единичку": "одну",
            "сотню": "сто",
        }.get(raw)
    return None


def collect(rows):
    """Для редких форм готовим дополнительный контекст с привычным написанием."""
    variants, records = [], []
    for i, row in enumerate(rows):
        messages = json.loads(row["payload"])
        original_index = 0
        for j, msg in enumerate(messages):
            if msg["side"]:
                continue
            text = msg["text"]
            old = original_spans(text)
            for span in additions(text, old):
                left, right = span["start"], span["end"]
                anchors = [
                    original_index + k
                    for k, s in enumerate(old)
                    if left <= s["start"] and s["end"] <= right
                ]
                alt = proxy(span)
                view = None
                if alt:
                    changed = text[:left] + alt + text[right:]
                    k = next(
                        (
                            k
                            for k, s in enumerate(original_spans(changed))
                            if s["start"] == left and s["text"] == alt
                        ),
                        None,
                    )
                    if k is not None:
                        copied = messages.copy()
                        copied[j] = dict(msg, text=changed)
                        view = (len(variants), original_index + k)
                        variants.append(
                            {
                                "vertical": row["vertical"],
                                "payload": json.dumps(copied, ensure_ascii=False),
                            }
                        )
                records.append((i, span, anchors, view))
            original_index += len(old)
    return variants, records


def indices(examples):
    result = defaultdict(list)
    for k, ex in enumerate(examples):
        result[ex["row"]].append(k)
    return result


def fuller_form(best, accepted, examples, scores):
    """Если покупатель повторил сумму, предпочитаем более полное написание."""
    raw = examples[best]["text"]
    value = amount(raw)
    if not value:
        return best
    for j in accepted:  # По убыванию уверенности модели.
        other = examples[j]["text"]
        if len(other.rstrip(".")) <= len(raw.rstrip(".")):
            continue
        value2 = amount(other)
        if not value2:
            continue
        # 500 и 500 тысяч могут означать одно предложение. 500 и 550 — разные.
        if scores[best] - scores[j] > 0.30:
            continue
        if re.search(r"[а-яa-z₽$€]", raw, re.I) and not re.search(r"[а-яa-z₽$€]", other, re.I):
            continue
        if value2 == value:
            return j
        if value2 == value * 1000 and re.fullmatch(r"\d+", raw):
            return j
    return best


def choose(rows, examples, scores, records, views, view_scores, thresholds):
    by_row = indices(examples)
    by_view = indices(views)
    extra = defaultdict(list)
    for i, span, anchors, view in records:
        extra[i].append((span, anchors, view))
    answers = {}
    for i, row in enumerate(rows):
        threshold = thresholds[row["vertical"]]
        ids = by_row[i]
        accepted = sorted((j for j in ids if scores[j] >= threshold), key=lambda j: -scores[j])
        best = fuller_form(accepted[0], accepted, examples, scores) if accepted else None
        answer = examples[best]["text"] if best is not None else NONE
        fallback = []
        for span, anchors, view in extra[i]:
            raw = span["text"]
            # Для уже выбранной цены уточняем границы только у того же вхождения.
            if best is not None:
                if any(ids[k] == best for k in anchors):
                    answer = raw
                    break
            elif view is not None:
                # На дополнительном проходе оцениваем только изменённый фрагмент.
                key, pos = view
                score = view_scores[by_view[key][pos]]
                if score >= threshold:
                    fallback.append((score, raw))
        if fallback:
            answer = max(fallback, key=lambda x: x[0])[1]
        answers[row["chat_id"]] = answer
    return answers
