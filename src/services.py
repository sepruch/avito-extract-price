"""Дополнительная оценка чисел для услуг."""

import numpy as np

from . import models, spans
from .features import amount

SERVICE = "Services"
BASE_CUT = models.THRESHOLDS[SERVICE]  # 0.30
SINGLE_CUT = 0.40


def specialist(train, y, other):
    """Модель видит только услуги, использует те же признаки, что и общий бустинг."""
    fit = [i for i, e in enumerate(train[0]) if e["facts"]["vertical"] == SERVICE]
    test = [i for i, e in enumerate(other[0]) if e["facts"]["vertical"] == SERVICE]
    scores = np.zeros(len(other[0]))
    if test:
        scores[test] = models.numeric_train(
            [train[2][i] for i in fit], y[fit], [other[2][i] for i in test]
        )
    return scores


def refine(examples, general, special):
    """Пересмотр только основных кандидатов Services. Оценки служат для выбора цены."""
    scores = general.copy()
    for ids in spans.indices(examples).values():
        if examples[ids[0]]["facts"]["vertical"] != SERVICE:
            continue
        if len(ids) == 1:
            j = ids[0]
            combined = 0.25 * general[j] + 0.75 * special[j]
            scores[j] = combined if combined >= SINGLE_CUT else 0.0
            continue

        # В диалоге с несколькими числами сначала отсекаем маловероятные суммы.
        accepted = [j for j in ids if general[j] >= BASE_CUT]
        if len(accepted) < 2:
            continue
        best = max(accepted, key=lambda j: general[j])
        values = {j: amount(examples[j]["text"]) for j in accepted}
        # Сравниваем только близкие, но различающиеся суммы.
        # relative учитывает возможное опущенное слово «тысяч».
        peers = [j for j in accepted if models.relative(values[best], values[j]) in (1, -1)]
        if not peers:
            continue

        def priority(j):
            # В ходе торга покупатель может повысить сумму. Несколько чисел
            # в одной реплике могут означать совсем разные условия или тарифы.
            higher = not examples[j]["facts"]["same_turn"] and any(
                models.relative(values[j], values[k]) == -1 for k in accepted
            )
            return 0.5 * (general[j] + special[j]) + (0.20 if higher else 0.0)

        winner = max([best] + peers, key=priority)
        if winner != best:
            # Передаём выбранного лидера в spans.choose без изменения набора допущенных цен.
            scores[winner] = general[best] + 1e-8
    return scores


def predict_scores(train, y, other):
    general = models.fit_models(train, y, other)
    print("Обучаем отдельный бустинг Services...", flush=True)
    special = specialist(train, y, other)
    return general, special
