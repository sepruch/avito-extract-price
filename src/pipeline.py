"""Один путь от исходных сообщений до точной подстроки цены."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from . import features, intent, models, ranges, ranking, spans
from .io import load_arrays, read_rows
from .paths import ARTIFACTS


@dataclass
class Split:
    name: str
    rows: list
    examples: list
    views: list
    records: list
    view_examples: list
    copies: list
    alternatives: list
    blocked: set

    @classmethod
    def load(cls, name):
        rows = read_rows(name)
        views, records = spans.collect(rows)
        blocked = set()
        copies, alternatives = ranges.variants(rows, blocked)
        return cls(
            name,
            rows,
            features.build_dataset(rows),
            views,
            records,
            features.build_dataset(views),
            copies,
            alternatives,
            blocked,
        )

    def signature(self):
        # Оценки позиционные. Защищаем порядок диалогов, сообщений и всех вариантов цен.
        layout = (
            [(r["chat_id"], r["vertical"], r["payload"]) for r in self.rows],
            [(e["row"], e["text"]) for e in self.examples],
            [(e["row"], e["text"]) for e in self.view_examples],
            self.records,
            self.alternatives,
        )
        return hashlib.sha256(json.dumps(layout, ensure_ascii=False).encode()).hexdigest()

    def candidates(self, values):
        return [
            (i, kind, raw, float(p))
            for j, ((i, kind, raw, _, _), p) in enumerate(
                zip(self.alternatives, values, strict=True)
            )
            if j not in self.blocked
        ]


def get_scores(split):
    signature = split.signature()
    arrays = {}
    for family in ("classical", "tiny", "conversation"):
        saved = load_arrays(ARTIFACTS / f"{family}_{split.name}.npz", signature)
        arrays.update(saved)
    sizes = dict(
        base=len(split.examples),
        tiny=len(split.examples),
        conversation=len(split.examples),
        views=len(split.view_examples),
        ranges=len(split.alternatives),
    )
    for key, n in sizes.items():
        a = arrays[key]
        if a.shape != (n,) or not np.all(np.isfinite(a) & (a >= 0) & (a <= 1)):
            raise ValueError(f"Недопустимые оценки {key} для {split.name}.")
    return arrays


def mix(examples, scores):
    """Фиксированные веса для четырёх категорий, выбранные на этапе разработки."""
    category = np.array([e["facts"]["vertical"] for e in examples])
    base = scores["base"]
    small = np.where(np.isin(category, ["Transport", "Goods"]), 0.2, 0.0)
    combined = (1 - small) * base + small * scores["tiny"]
    return np.where(category == "Realty", base, 0.60 * combined + 0.40 * scores["conversation"])


def predict(split, ranker):
    """Не используем эталоны для расчёта прогнозов."""
    values = get_scores(split)
    scores = mix(split.examples, values)
    first = spans.choose(
        split.rows,
        split.examples,
        scores,
        split.records,
        split.view_examples,
        values["views"],
        models.THRESHOLDS,
    )
    filled = ranges.refine(split.rows, first, split.candidates(values["ranges"]))
    revised = intent.update(split.rows, filled, split.examples, scores)
    _, final = ranking.apply(split.rows, revised, split.examples, scores, ranker)
    return final
