"""Посимвольное сравнение и Macro-F1 по четырём категориям."""

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def score_vertical(pairs):
    """pairs содержит пары (эталон, предсказание) одной категории."""
    P = 0  # Сколько раз алгоритм предложил цену
    T = 0  # Сколько раз цена была в разметке
    C = 0  # Сколько раз текст цены совпал полностью

    for target, prediction in pairs:
        if prediction != NONE:
            P += 1
        if target != NONE:
            T += 1
        if prediction != NONE and prediction == target:
            C += 1

    # Если делить не на что, в локальном отчёте ставим 0.
    precision = C / P if P else 0.0
    recall = C / T if T else 0.0
    f1 = 2 * C / (P + T) if P + T else 0.0

    return {"P": P, "T": T, "C": C, "precision": precision, "recall": recall, "f1": f1}


def evaluate(rows, predictions, verbose=True):
    """rows — строки val.csv, predictions — словарь {chat_id: текст ответа}."""
    groups = {name: [] for name in VERTICALS}
    seen = set()
    for row in rows:
        chat_id = row["chat_id"]
        if chat_id in seen:
            raise ValueError(f"Повтор chat_id в проверочной выборке: {chat_id}")
        seen.add(chat_id)

        prediction = predictions.get(chat_id)
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError(f"Пропущен или пуст ответ для {chat_id}")
        # Сравниваем исходные строки. Даже регистр и пробелы влияют на балл.
        groups[row["vertical"]].append((row["target"], prediction))

    if set(predictions) != seen:
        raise ValueError("Есть лишние chat_id в предсказаниях")

    if verbose:
        print("Категория      P     T     C   Precision   Recall       F1")
    total_f1 = 0.0
    for name in VERTICALS:
        if not groups[name]:
            raise ValueError(f"В проверочной выборке отсутствует категория {name}")
        result = score_vertical(groups[name])
        total_f1 += result["f1"]
        if verbose:
            print(
                f"{name:10} {result['P']:5} {result['T']:5} {result['C']:5}"
                f" {result['precision']:11.4f} {result['recall']:8.4f} {result['f1']:8.4f}"
            )

    # У каждой из четырёх категорий одинаковый вес. Округляем только при выводе.
    macro_f1 = total_f1 / len(VERTICALS)
    if verbose:
        print(f"Macro-F1 = {macro_f1:.6f}")
    return macro_f1
