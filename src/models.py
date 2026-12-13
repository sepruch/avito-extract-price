"""TF-IDF, признаки торга и ансамбль классических моделей."""

import json
import math
import re
from collections import defaultdict

from scipy.sparse import hstack
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from .candidates import extract_spans
from .features import amount, build_dataset, clean


def vectorize(train, other):
    """Учимся на train. К проверочным примерам применяем уже готовый словарь."""
    encoder = DictVectorizer()
    a = encoder.fit_transform([c["facts"] for c in train])
    b = encoder.transform([c["facts"] for c in other])
    train_parts = [a]
    other_parts = [b]

    # У каждого блока свой словарь. Разделяем речь покупателя и продавца.
    # Число справа задаёт относительный вес блока в логистической регрессии.
    blocks = [
        ("context", "word", (1, 3), 2.5),
        ("context", "char", (2, 5), 3.0),
        ("previous", "char", (3, 5), 1.5),
        ("reply", "char", (3, 5), 2.0),
    ]
    for field, analyzer, ngrams, weight in blocks:
        tfidf = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngrams, min_df=3, sublinear_tf=True, max_features=65000
        )
        a = tfidf.fit_transform([c[field] for c in train])
        b = tfidf.transform([c[field] for c in other])
        train_parts.append(a * weight)
        other_parts.append(b * weight)

    # Горизонтально соединяем столбцы, нули не храним.
    return hstack(train_parts, format="csr"), hstack(other_parts, format="csr")


def has(pattern, text):
    return re.search(pattern, text) is not None


def relative(price, other):
    """В торге 80 и 85 тысяч могут быть близкими суммами. Сравнение только для признаков."""
    if not price or not other:
        return 0
    ratio = other / price
    for factor in (1, 1000, 0.001, 1e6, 1e-6):
        x = ratio * factor
        if 0.5 <= x <= 2:
            return 1 if x > 1.00001 else -1 if x < 0.99999 else 2
    return 0


def dialog_features(messages, examples):
    """Добавляет информацию о месте числа в переписке и соседних репликах."""
    turns = [clean(m["text"]) for m in messages]
    spans = [(i, s) for i, m in enumerate(messages) for s in extract_spans(m["text"])]
    buyer = [(i, s) for i, s in spans if not messages[i]["side"]]
    seller = [(i, amount(s["text"])) for i, s in spans if messages[i]["side"]]
    values = [amount(s["text"]) for i, s in buyer]
    for j, ((i, s), e) in enumerate(zip(buyer, examples, strict=True)):
        raw = e["text"]
        assert raw == s["text"]
        text = messages[i]["text"]
        left, right = clean(text[: s["start"]]), clean(text[s["end"] :])
        left_context, right_context = left[-32:], right[:32]
        prev, reply = e["previous"], e["reply"]
        before = turns[i - 1] if i and not messages[i - 1]["side"] else ""
        after = turns[i + 1] if i + 1 < len(messages) and not messages[i + 1]["side"] else ""
        around = before[-70:] + " " + after[:70]
        near = left_context + " price " + right_context
        v = values[j]
        others = [(k, relative(v, x)) for k, x in enumerate(values) if k != j]
        sellers = [(k, relative(v, x)) for k, x in seller]
        digits = re.sub(r"\D", "", raw)
        f = e["facts"]
        f.update(
            {
                "higher_later": any(k > j and d == 1 for k, d in others),
                "lower_earlier": any(k < j and d == -1 for k, d in others),
                "higher_earlier": any(k < j and d == 1 for k, d in others),
                "lower_later": any(k > j and d == -1 for k, d in others),
                "repeat_price": any(d == 2 for k, d in others),
                "same_text": sum(x["text"] == raw for x in examples) > 1,
                "seller_up": any(d == 1 for k, d in sellers),
                "seller_down": any(d == -1 for k, d in sellers),
                "seller_same_prev": any(d == 2 and k < i for k, d in sellers),
                "seller_up_reply": any(d == 1 and k > i for k, d in sellers),
                "seller_up_prev": any(d == 1 and k < i for k, d in sellers),
                "last_turn": i == len(turns) - 1,
                "second_turn": i == 1,
                "short_chat": len(turns) <= 3,
                "long_chat": len(turns) > 9,
                "other_after": any(k > i for k, _ in buyer),
                "other_before": any(k < i for k, _ in buyer),
                "same_turn": any(k == i and s["start"] != t["start"] for k, t in buyer),
                "overlap": any(
                    k == i and s["start"] >= t["start"] and s["end"] < t["end"] for k, t in buyer
                ),
                "dot_variant": any(
                    k == i and s["start"] == t["start"] and s["end"] + 1 == t["end"]
                    for k, t in buyer
                ),
                "multi": has(r"\d\s*(?:мл|мил|лям)\w*\s*\d", raw.lower()),
                "small": v is not None and v <= 5,
                "under_25": v is not None and v < 25,
                "fraction": v is not None and v != int(v),
                "leading_zero": digits.startswith("0"),
                "ends_5": digits.endswith("5"),
                "unit_left": has(r"(?:руб\w*|тыс\w*|млн|₽)\.?$", left_context),
                "dot_sep": has(r"\d\.\d", raw),
                "space_sep": has(r"\d\s\d", raw),
                "to": has(
                    r"\b(?:до|за|по|на|в пределах|районе|около|в районе|порядка|больше|"
                    r"выше|макс|край|предложу|предложить|дам|даю|есть|возьму|заберу|куплю|"
                    r"хотелось бы)\W*$",
                    left_context,
                ),
                "preposition": has(
                    r"\b(?:с|от|из|на|в|через|после|к|уже|мне|модель|примерно|плюс|было|стоит)\W*$",
                    left_context,
                ),
                "past": has(
                    r"наш[её]л|нашла|нашли|предлагали|купил|брал|продал|обошл|покупал|предложили|"
                    r"раньше|уже|вчера|продают|у других|на озон|в магазин|стоит|написано|"
                    r"на авито|в объявлен|оцени[лт]",
                    near,
                ),
                "price_ask": has(
                    r"цена|стоим|сколько|почем|ценник|какая|стоит|указан|верно|правильно", near
                ),
                "offer_near": has(
                    r"отда(дите|шь|й|ете)|готов|предл(агаю|ожу|ожить)|заб(еру|рал|рать|"
                    r"ерем)|возьм|продад|куп(лю|ить|ил бы)|покупку|уступите|дам\b|даю\b|"
                    r"запла|сойдем|согла|давай|сделаете|рассмотр|устроит|можно за",
                    near,
                ),
                "after_offer": has(
                    r"^(?:за|отда|прода|готов|возьм|куп|уступ|заб|предл|дам|сдела|мож|пойдет|"
                    r"давай|устро|реаль|плачу|хочу|ок|норм|потян|край|макс)",
                    right_context,
                ),
                "cash": has(
                    r"налич|на руках|нал\b|бюдж|рассчит|располаг|денег|деньг|предел|потолок|"
                    r"макс|больше нет|только|не более|улож|край|выше не|потян|готов платить|"
                    r"хватит|расчет",
                    near,
                ),
                "adj_offer": has(
                    r"забер|возьму|отда|готов|купл|бюджет|предлаг|предлож|максим|приед|"
                    r"забрат|на руках|соглас|уступ|дорого",
                    around,
                ),
                "adj_other": has(
                    r"модел|объем|размер|площад|длин|ширин|год|метр|высот|обмен|выкуп|продать|"
                    r"сколько дадите",
                    around,
                ),
                "negative": has(
                    r"не за|дорого|дороговато|слишком|не готов|не буду|не могу|не стоит|"
                    r"много|не устраи|не интерес|не вариант|смысл|смешно",
                    near,
                ),
                "swap": has(r"обмен|доплат|скидк|сбро|скин|уступк|сниз|подвин|сдач|минус", near),
                "measure": has(
                    r"^[., ]*(?:кг|км|мм|см|грам|л|метр|мин|час|дн|ден|года?|лет|возраст|"
                    r"кв|комн|сек|шт|месяц|сот|эт|век|сезон|чел|тонн|част|раз|гб|гиг|мес|"
                    r"г|м2|гв|пар|ед|х|штук|недел)\w*\b|^[хx*/:%+–-]\s*\d",
                    right_context,
                ),
                "calendar": has(
                    r"^(?:янв|фев|мар|апр|мая|июн|июл|авг|сент|окт|ноя|дек|числа|утра|вечера|го\b)",
                    right_context,
                ),
                "code": has(r"[a-z]{2}|[a-z]\s*$", left_context) or has(r"^[a-z]", right_context),
                "time": has(r"\d[:хx/*+]\s*$", left_context)
                or has(r"^[:хx/*+]\s*\d", right_context),
                "range_l": has(r"\d\w*\s*(?:-|–|—|до|или)\s*$", left_context),
                "range_r": has(r"^(?:-|–|—|до|или)\s*\d", right_context),
                "seller_offers": has(
                    r"предлож|за сколько|сколько (?:да|готов|хот)|цен[ау]|рассчит|бюдж|"
                    r"ваш вариант|вам по|денег|устроит|сумм|оценива|скок|торг",
                    prev,
                ),
                "seller_other": has(
                    r"год|марка|модель|вес|размер|пробег|возраст|площад|длина|ширина|высот|"
                    r"какой|куда|когда|сколько лет|номер|какая машина",
                    prev,
                ),
                "reply_no": has(
                    r"мал[оа]|дешев|за так|смешно|не интерес|не готов|не (?:по|от|пр|смог|"
                    r"могу)|неа\b|извин|нет\b|откаж|низк|никак|конечно нет|мимо|дороже|"
                    r"удач|не устро|нереал|невыгод|слишком|отказ|увы|не буде",
                    reply,
                ),
                "reply_money": has(
                    r"цен|торг|отдам|прода|дорог|дешев|миним|край|скин|уступ|больше|меньше|"
                    r"руб|тыс|сумм|стои|бюдж",
                    reply,
                ),
                "reply_num": has(r"\d", reply),
                "prev_num": has(r"\d", prev),
                "short_num_reply": has(r"^\D{0,6}\d", reply) and len(reply) < 25,
                "no_reply": not reply,
                "no_prev": not prev,
            }
        )
        for key, words in (("prev_s", prev), ("next_s", reply), ("adj", around)):
            for word in re.findall("[а-яa-z]{3,}", words)[:10]:
                f[key + word[:4]] = 0.45


def enrich(rows, examples):
    groups = defaultdict(list)
    for e in examples:
        groups[e["row"]].append(e)
    for i, group in groups.items():
        dialog_features(json.loads(rows[i]["payload"]), group)


def stems(txt):
    return [w[:4] for w in re.findall(r"[а-яa-z]+|#|[?!%]", re.sub(r"\d[\d.,]*", "#", txt))]


def words(e, chat):
    left, _, right = e["context"].partition("price")
    left_context, right_context = stems(left)[::-1], stems(right)
    prev, reply = stems(e["previous"]), stems(e["reply"])
    feats = {}
    for flag, seq in [
        ("l", left_context),
        ("r", right_context),
        ("p", prev),
        ("s", reply),
        ("chat", chat),
    ]:
        for i, w in enumerate(seq):
            feats[flag + w] = 1 / (1 + i * 0.09) if flag != "chat" else 0.45
            if i + 1 < len(seq):
                feats[flag + w + "_" + seq[i + 1]] = 0.6 if flag != "chat" else 0.25
            if flag in "lr" and i < 3:
                feats[flag + str(i) + w] = 1 / (1 + i)
            if flag in "lr":
                feats["local" + w] = 0.8
    return feats


def extra(rows, examples):
    """Для SVM добавляем основы слов и сочетания признаков с категорией."""
    dialog_stems = {}
    result = []
    for e in examples:
        i = e["row"]
        if i not in dialog_stems:
            messages = json.loads(rows[i]["payload"])
            dialog_stems[i] = stems(" ".join(clean(m["text"]) for m in messages if not m["side"]))
        f = e["facts"]
        v = f["vertical"]
        w = words(e, dialog_stems[i])
        value = amount(e["text"]) or 0
        extra_f = {
            "size" + str(int(math.log10(max(1, value)) * 3)): 1,
            "pattern" + re.sub(r"\d", "D", e["text"].lower()): 0.55,
            "reply_length" + str(min(len(e["reply"]) // 12, 6)): 0.4,
            "length" + str(len(e["context"]) // 12): 0.5,
            "pre_length" + str(min(len(e["previous"]) // 12, 6)): 0.4,
        }
        for k, t in f.items():
            if isinstance(t, str):
                extra_f[k + "=" + t] = 1.0
            elif t:
                extra_f[k] = float(t)
        extra_f.update({v + ":" + k: t * 0.65 for k, t in extra_f.items()})
        result.append((extra_f, w))
    return result


def fit_extra(train, y, other):
    """Обучаем словари только на обучающей части. Редкие признаки отбрасываем."""
    X, Z = [], []
    for j in [0, 1]:
        enc = DictVectorizer()
        A = enc.fit_transform([e[j] for e in train])
        B = enc.transform([e[j] for e in other])
        keep = A.getnnz(axis=0) >= 2
        A, B = A[:, keep], B[:, keep]
        if j == 1:
            A, B = normalize(A) * 4, normalize(B) * 4
        X.append(A)
        Z.append(B)
    model = LinearSVC(C=0.012, dual=True, max_iter=1500, random_state=42)
    model.fit(hstack(X), y)
    return expit(3.5 * model.decision_function(hstack(Z)))


def distance(x, y):
    """Близость сумм на логарифмической шкале с учётом пропущенного «тыс.»."""
    if not x or not y:
        return 2.0
    return (math.log10(y / x) + 1.5) % 3 - 1.5


def continuous(rows, examples):
    """Для деревьев добавляем непрерывные значения и признаки всего диалога."""
    group = defaultdict(list)
    for e in examples:
        group[e["row"]].append(e)
    result = []
    for i, items in group.items():
        dialog = json.loads(rows[i]["payload"])
        texts = [clean(m["text"]) for m in dialog]
        chat = " ".join(s for s, m in zip(texts, dialog) if not m["side"])
        spans = [(k, s) for k, m in enumerate(dialog) for s in extract_spans(m["text"])]
        buyers = [(k, s) for k, s in spans if not dialog[k]["side"]]
        seller = [(k, amount(s["text"])) for k, s in spans if dialog[k]["side"]]
        for j, (e, (k, s)) in enumerate(zip(items, buyers, strict=True)):
            x = amount(e["text"])
            f = dict(e["facts"])
            context = e["context"]
            left_context, _, right_context = context.partition("price")
            digit = re.sub(r"\D", "", e["text"])
            prev, reply = e["previous"], e["reply"]
            others = [
                (h, distance(x, amount(other["text"])))
                for h, other in enumerate(items)
                if h != j and other["text"] != e["text"]
            ]
            sd = [(h, distance(x, t)) for h, t in seller if t]

            def near(seq):
                return min(seq, key=abs, default=2.0)

            f.update(
                {
                    "val": x or 0,
                    "digits_raw": len(digit),
                    "significant": len(digit.rstrip("0")),
                    "tail": len(digit) - len(digit.rstrip("0")),
                    "leading": int((digit[:3] + "000")[:3]),
                    "length": len(e["text"]),
                    "prices": len(items),
                    "position": j,
                    "remaining": len(items) - j - 1,
                    "turns": len(dialog),
                    "turn": k,
                    "until_end": len(dialog) - k - 1,
                    "chars": len(texts[k]),
                    "chars_buyer": len(chat),
                    "left": len(left_context),
                    "right": len(right_context),
                    "prev_len": len(prev),
                    "reply_len": len(reply),
                    "seller_prices": len(seller),
                    "closest_seller": near(d for h, d in sd),
                    "closest_before": near(d for h, d in sd if h < k),
                    "closest_after": near(d for h, d in sd if h > k),
                    "closest_other": near(d for h, d in others),
                    "closest_earlier": near(d for h, d in others if h < j),
                    "closest_later": near(d for h, d in others if h > j),
                    "buy_chat": has(
                        r"забер|возьм|бюджет|рассчитыва|предложить|куплю|отдад|уступите|на руках|купить|готов|сойдем|предлагаю|забрат",
                        chat,
                    ),
                    "sell_chat": has(
                        r"выкуп|скуп|за сколько (куп|возьм|забер)|сколько дадите|прода[юм]|продать|сдать|оцените|заберете|покупаете|возьмете|интересует вас",
                        chat,
                    ),
                    "wish": has(
                        r"хоч|хотел|планир|рассчит|в район|ориентир|думал|миним|рассмотр|можно ли|получится|улож|устроит|пойдет|давайте|надеял|хотя бы|договор|предл|возможно|выйдет|готов",
                        context,
                    ),
                    "expensive": has(
                        r"дорог|дороговато|не потян|не готов|не могу|спасибо|дороже|больше|меньше|ладно",
                        prev + " " + reply,
                    ),
                    "money_words": has(
                        r"цен|бюдж|плачу|оплат|ден[ье]|дешев|дорог|стоим|торг|налич|предл|купить|сумм|рубл|тыс|деньг",
                        chat,
                    ),
                    "other_price": has(
                        r"предлагали|предложили|наш[её]л|нашла|нашли|делали|раньше|было|покупал|в другом|другие|мне за|в прайсе|в объяв|у вас|в описан|указан|написан|стоит|смотрел",
                        context,
                    ),
                    "hours": has(
                        r"час|минут|километр|дней|сантим|размер|процент|квадрат|высот|вес|метров|штук|ширин|длин|год[ау]|человек",
                        context,
                    ),
                    "price_unit": has(
                        r"руб|тыс|₽|млн|миллион|бюдж|цен[ау]|денег|стоим|налич", context
                    ),
                    "ask": has(
                        r"сколько|какая|какой|стоим|почем|действительно|верно|правильно", context
                    ),
                    "nbr": has(
                        r"прие|сегодн|завтра|вечером|сразу|забер|выех|оплач|купл|выез|возьм|могу|приед",
                        chat,
                    ),
                }
            )
            result.append(f)
    return result


def numeric_train(A, y, B):
    """Отбрасываем редкие колонки перед переводом в плотную матрицу."""
    enc = DictVectorizer()
    X = enc.fit_transform(A)
    keep = X.getnnz(axis=0) >= 65
    X = X[:, keep].toarray()
    Z = enc.transform(B)[:, keep].toarray()
    model = HistGradientBoostingClassifier(
        max_iter=220,
        max_leaf_nodes=15,
        learning_rate=0.055,
        l2_regularization=2,
        early_stopping=False,
        random_state=42,
    )
    model.fit(X, y)
    return model.predict_proba(Z)[:, 1]


# Порядок категорий совпадает с VERTICALS из metrics.py.
THRESHOLDS = {"Goods": 0.50, "Transport": 0.40, "Realty": 0.40, "Services": 0.30}


def prepare(rows):
    examples = build_dataset(rows)
    enrich(rows, examples)
    return examples, extra(rows, examples), continuous(rows, examples)


def fit_models(train, y, other):
    examples, words_train, facts_train = train
    holdout, words_other, facts_other = other
    X, Z = vectorize(examples, holdout)
    model = LogisticRegression(C=0.25, solver="liblinear", max_iter=500, random_state=42)
    model.fit(X, y)
    lr = model.predict_proba(Z)[:, 1]
    trees = numeric_train(facts_train, y, facts_other)
    svc = fit_extra(words_train, y, words_other)
    # Оценка SVM переведена на шкалу 0..1. Она не является калиброванной вероятностью.
    return 0.375 * lr + 0.375 * trees + 0.25 * svc
