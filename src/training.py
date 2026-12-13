"""Обучение ранжирования и пересчёт классических моделей на CPU."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import features, models, ranges, ranking, services, spans
from .io import load_arrays, save_arrays, train_digest
from .metrics import NONE
from .paths import ARTIFACTS
from .pipeline import Split


def fit_ranker(rows):
    scores = load_arrays(ARTIFACTS / "oof.npz", train_digest())["scores"]
    examples = features.build_dataset(rows)
    if len(examples) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Нарушена привязка оценок train к кандидатам")
    data = []
    for i, ids in spans.indices(examples).items():
        if len(ids) < 2 or sum(scores[ids] > 0.03) < 2:
            continue
        group = [examples[j] for j in ids]
        ranking.annotate(rows[i], group, scores[ids])
        data.append((rows[i], group))
    X, y, groups = ranking.dataset(data)
    print(
        f"Пар для обучения {len(y)}, диалогов {len(set(groups))}, старшая цена в эталоне {int(y.sum())}"
    )
    return ranking.Ranker.fit(X, y)


def out_of_fold(rows, train, y):
    """Каждый прогноз получен на части, не участвовавшей в обучении этой модели."""
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    strata = [r["vertical"] + str(r["target"] != NONE) for r in rows]
    groups = [r["chat_id"] for r in rows]
    examples = train[0]
    scores = np.full(len(examples), np.nan)
    service_scores = np.full(len(examples), np.nan)

    def subset(index):
        return tuple([part[j] for j in index] for part in train)

    for k, (fit, check) in enumerate(splitter.split(rows, strata, groups), 1):
        print(f"Перекрёстная проверка {k}/4", flush=True)
        held = set(check)
        texts = {rows[i]["payload"] for i in check}
        allowed = {i for i in fit if rows[i]["payload"] not in texts}
        a = [j for j, e in enumerate(examples) if e["row"] in allowed]
        b = [j for j, e in enumerate(examples) if e["row"] in held]
        other = subset(b)
        general, special = services.predict_scores(subset(a), y[a], other)
        scores[b] = general
        service_scores[b] = services.refine(other[0], general, special)
    if not np.isfinite(scores).all():
        raise ValueError("Не все кандидаты получили оценки")
    mask = [e["facts"]["vertical"] == "Services" for e in examples]
    save_arrays(ARTIFACTS / "oof.npz", train_digest(), scores=scores)
    save_arrays(ARTIFACTS / "services_oof.npz", train_digest(), scores=service_scores[mask])


def refresh_classical(rows):
    train = models.prepare(rows)
    y = np.asarray(features.labels(rows, train[0]))
    out_of_fold(rows, train, y)
    splits = [Split.load(name) for name in ("val", "test")]
    blocks = [(models.prepare(s.rows), models.prepare(s.views)) for s in splits]
    combined = tuple(
        [x for pair in blocks for data in pair for x in data[k]] for k in range(len(train))
    )
    general, special = services.predict_scores(train, y, combined)
    del combined, train
    # Для дополнительного прохода исключаем диалоги train с изменяемыми фрагментами.
    _, records = ranges.variants(rows)
    excluded = {x[0] for x in records}
    copies = [c for split in splits for c in split.copies]
    proposals = [rec for split in splits for rec in split.alternatives]
    aux = ranges.predict_aux(rows, excluded, copies, proposals)
    start = aux_start = 0
    for split, (original, views) in zip(splits, blocks, strict=True):
        mid = start + len(original[0])
        end = mid + len(views[0])
        aux_end = aux_start + len(split.alternatives)
        base = services.refine(original[0], general[start:mid], special[start:mid])
        save_arrays(
            ARTIFACTS / f"classical_{split.name}.npz",
            split.signature(),
            base=base,
            views=general[mid:end],
            ranges=aux[aux_start:aux_end],
        )
        start, aux_start = end, aux_end
