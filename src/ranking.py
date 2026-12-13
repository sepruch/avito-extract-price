"""Попарное сравнение сумм и выбор написания."""

import json
import re

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import spans
from .candidates import extract_spans
from .features import amount
from .metrics import NONE
from .models import relative


def attrs(e):
    f = e["facts"]
    ctx = e["context"]
    left, _, right = ctx.partition("price")
    return dict(
        score=e["score"] * 5,
        priority=e["score"] >= 0.5,
        offer=f["offer"],
        limit=f["limit"],
        has_unit=f["unit"] != "bare",
        seller_price=f["seller_said_before"],
        repeated=f["seller_repeats"],
        seller_refusal=f["reply_refusal"],
        request=f["seller_questions"],
        discount=f["discount"],
        measure=f["measures"],
        after_za=f["after_za"],
        short=f["whole_message"],
        question=f["question"],
        sale=f["sale"],
        buying=bool(
            re.search(
                r"готов|забер|предло[жг]|купл|покуп|приед|возьм|отда[шд]|договорим|уступ", ctx
            )
        ),
        reference=bool(
            re.search(
                r"стоит|написан|висит|объявлен|дорог|говорил|озвуч|вы же|изначаль|у вас|вчера|продавал",
                ctx,
            )
        ),
        refused=bool(
            re.search(r"дорог|много|не смогу|не потяну|не готов|не могу|нету|не дам", right[:30])
        ),
        refused_left=bool(
            re.search(r"нет за|отказ|не могу|не готов|дорог|было бы|если бы", left[-30:])
        ),
        compare=bool(
            re.search(r"уже|край|максим|последн|больше|наскреб|добав|подним|лучше|предел", ctx)
        ),
        quote=bool(
            re.search(
                r"рын[ок]|наш[её]л|ушл[оа]|запчаст|ремонт|купил|продал|обмен|доплат|без |предлагали",
                ctx,
            )
        ),
        willingness=bool(
            re.search(
                r"заберу|хоть сегодня|стать|могу предложить|налич|приеду|выйдет|подъеду|могу дать",
                ctx,
            )
        ),
        accepted=bool(
            re.search(
                r"\b(?:да|ок|хорошо|договорились|при[её]зжайте|согласен|устроит|забирай\w*)\b",
                e["reply"],
            )
        ),
        new_amount=bool(re.search(r"\d", e["reply"])),
        first=f["first_candidate"],
        last=f["last_candidate"],
        initial=f["first_message"],
        range_end=f["range_end"],
        digits=len(re.sub(r"\D", "", e["text"])) / 4,
    )


def comparison(low, high):
    a, b = attrs(low), attrs(high)
    f = {"diff_" + k: float(b[k]) - float(a[k]) for k in a}
    later = int(np.sign(high["turn"] - low["turn"]))
    f.update(
        later=later,
        same_turn=later == 0,
        near=abs(high["turn"] - low["turn"]) <= 2,
        vertical=low["facts"]["vertical"],
        both_offer=a["buying"] and b["buying"],
        both_short=a["short"] and b["short"],
        min_score=min(low["score"], high["score"]),
        high_score=high["score"],
        high_seller=b["seller_price"],
        low_seller=a["seller_price"],
    )
    return f


def pairs(examples):
    # В каждом диалоге сравниваем разные суммы. Повторы представляем сильнейшим вхождением.
    seen = set()
    ranked = []
    for e in sorted(examples, key=lambda x: -x["score"]):
        if e["text"] in seen or e["score"] < 0.10 or not amount(e["text"]):
            continue
        seen.add(e["text"])
        ranked.append(e)
    for i, a in enumerate(ranked):
        for b in ranked[i + 1 :]:
            rel = relative(amount(a["text"]), amount(b["text"]))
            if rel in (-1, 1):
                yield (a, b) if rel == 1 else (b, a)


def dataset(data):
    features, labels, groups = [], [], []
    for r, examples in data:
        if r["target"] == NONE:
            continue
        for low, high in pairs(examples):
            if r["target"] in (low["text"], high["text"]):
                features.append(comparison(low, high))
                labels.append(int(r["target"] == high["text"]))
                groups.append(r["chat_id"])
    return features, np.array(labels), np.array(groups)


PAST = re.compile(
    r"\b(?:купил[аи]?|покупал[аи]?|продал[аи]?|брал[аи]?|взял[аи]?|обошл[ао]сь|заплатил[аи]?)"
    r"\s+(?:\w+\s+){0,3}(?:за\s+)?price\b|"
    r"\bprice\s+(?:я\s+)?(?:купил[аи]?|покупал[аи]?|продал[аи]?|брал[аи]?|взял[аи]?|заплатил[аи]?)\b(?!\s+бы\b)"
)


def can_replace(e):
    if e["facts"]["discount"] or e["facts"]["measures"]:
        return False
    if PAST.search(e["context"]):
        return False
    left, _, right = e["context"].partition("price")
    if re.search(r"\b(?:доплат\w*|скидк\w*|сбросите|скинете|снизите на|дороже на)\W*$", left):
        return False
    if re.match(r"\s*(?:дорого|не могу|не потяну|много|не готов)\b", right):
        return False
    return True


def wording(chosen, examples):
    # При явном повторе одной и той же суммы проверяем более полную запись.
    raw = chosen["text"]
    value = amount(raw)
    if not value:
        return raw
    for other in examples:
        full = other["text"]
        if (
            other["turn"] != chosen["turn"]
            and amount(full) == value
            and len(full.rstrip(".")) > len(raw.rstrip("."))
            and other["score"] >= 0.10
            and other["facts"]["has_currency"]
            and not chosen["facts"]["has_currency"]
            and can_replace(other)
            and (other["facts"]["offer"] or other["facts"]["after_za"])
        ):
            return full
    return raw


def alternatives(current, examples):
    for low, high in pairs(examples):
        if current == low["text"] or current == high["text"]:
            yield low, high


def decisions(data, initial, ranker):
    records, items = [], []
    for i, ((row, examples), current) in enumerate(zip(data, initial, strict=True)):
        if current == NONE:
            continue
        for low, high in alternatives(current, examples):
            items.append(comparison(low, high))
            records.append((i, low, high))
    if not items:
        return []
    p = ranker.probability(items)
    result = []
    for (i, low, high), prob in zip(records, p):
        alt, value = (high, prob) if low["text"] == initial[i] else (low, 1 - prob)
        if can_replace(alt):
            result.append((i, wording(alt, data[i][1]), float(value)))
    return result


def revise(initial, options, threshold):
    result = list(initial)
    for i, text, value in sorted(options, key=lambda x: x[2]):
        if value > threshold:
            result[i] = text
    return result


def abbreviation(raw, examples):
    """Проверяем, встречается ли полное составное сокращение в исходном сообщении."""
    if raw == NONE or not re.search(r"[а-яё]\.\s*[а-яё]+$", raw, re.I):
        return raw
    whole = raw + "."
    if any(e["text"] == whole for e in examples):
        return whole
    return raw


RANK_CATEGORIES = {"Transport", "Realty"}
CUTOFF = 0.55


def annotate(row, ex, scores):
    """Добавляем номера реплик. Порядок совпадает с исходным извлечением кандидатов."""
    turns = json.loads(row["payload"])
    src = [j for j, t in enumerate(turns) if not t["side"] for _ in extract_spans(t["text"])]
    for e, turn, score in zip(ex, src, scores, strict=True):
        e["turn"] = turn
        e["score"] = float(score)


class Ranker:
    """Сохраняем веса и словарь модели как JSON без сериализации объектов Python."""

    def __init__(self, names, coefficients, intercept):
        self.names = list(names)
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.intercept = float(intercept)
        if self.coefficients.shape != (len(names),) or not np.isfinite(self.coefficients).all():
            raise ValueError("Повреждены веса ранжирования")
        self.encoder = DictVectorizer()
        self.encoder.vocabulary_ = {name: i for i, name in enumerate(names)}
        self.encoder.feature_names_ = self.names

    @classmethod
    def fit(cls, items, labels):
        encoder = DictVectorizer()
        X = encoder.fit_transform(items)
        clf = LogisticRegression(C=0.3, solver="liblinear", random_state=42, max_iter=500).fit(
            X, labels
        )
        ranker = cls(encoder.get_feature_names_out().tolist(), clf.coef_[0], clf.intercept_[0])
        np.testing.assert_allclose(
            ranker.probability(items), clf.predict_proba(X)[:, 1], atol=1e-12
        )
        return ranker

    def probability(self, items):
        return expit(self.encoder.transform(items) @ self.coefficients + self.intercept)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text("utf-8")))

    def save(self, path):
        payload = dict(
            names=self.names, coefficients=self.coefficients.tolist(), intercept=self.intercept
        )
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        tmp.replace(path)


def apply(rows, current, examples, scores, ranker):
    ids_by_row = spans.indices(examples)
    data, initial = [], []
    for i, ids in ids_by_row.items():
        row = rows[i]
        cat = row["vertical"]
        key = row["chat_id"]
        if len(ids) < 2 or cat not in RANK_CATEGORIES or current[key] == NONE:
            continue
        group = [examples[j] for j in ids]
        annotate(row, group, scores[ids])
        data.append((row, group))
        initial.append(current[key])
    ranked = current.copy()
    opts = decisions(data, initial, ranker)
    for (row, _), text in zip(data, revise(initial, opts, CUTOFF), strict=True):
        ranked[row["chat_id"]] = text
    final = ranked.copy()
    for i, ids in ids_by_row.items():
        key = rows[i]["chat_id"]
        final[key] = abbreviation(ranked[key], [examples[j] for j in ids])
    if any((final[k] == NONE) != (current[k] == NONE) for k in current):
        raise ValueError("Изменилось решение о наличии цены")
    return ranked, final
