"""Контексты, токенизация и обучение RuBERT-tiny2."""

import json
import math
import os
import random
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from ..candidates import extract_spans
from ..features import clean

MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
CATEGORIES = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "недвижимость",
    "Services": "услуги",
}


def contexts(rows):
    """Порядок такой же, как в features.build_dataset. Сырой ответ хранится отдельно."""
    result = []
    for i, row in enumerate(rows):
        msgs = json.loads(row["payload"])
        turns = [clean(m["text"]) for m in msgs]
        for j, msg in enumerate(msgs):
            if msg["side"]:
                continue
            raw = msg["text"]
            for span in extract_spans(raw):
                price = span["text"]
                left = clean(raw[: span["start"]])[-140:]
                right = clean(raw[span["end"] :])[:140]
                prefix = " ".join(
                    ("продавец: " if msgs[h]["side"] else "покупатель: ") + turns[h]
                    for h in range(max(0, j - 3), j)
                    if turns[h]
                )[-190:]
                suffix = " ".join(
                    ("продавец: " if msgs[h]["side"] else "покупатель: ") + turns[h]
                    for h in range(j + 1, min(len(msgs), j + 4))
                    if turns[h]
                )[:190]
                current = f"покупатель: {left} [MASK] {price.lower()} [MASK] {right}"
                category = CATEGORIES[row["vertical"]]
                context = f"{category}. {prefix} {current} {suffix}"
                result.append({"row": i, "text": price, "input": context})
    return result


def pack(tokenizer, examples, limit):
    """Обрезаем вокруг отмеченной цены. Она остаётся внутри даже в длинном чате."""
    out = []
    for start in range(0, len(examples), 512):
        seqs = tokenizer(
            [e["input"] for e in examples[start : start + 512]],
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        for seq in seqs:
            center = seq.index(tokenizer.mask_token_id)
            # Первый токен категории также сохраняем.
            begin = max(0, min(center - (limit - 3) // 2, len(seq) - (limit - 3)))
            chunk = ([seq[0]] if begin else []) + seq[begin : begin + limit - 3]
            ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
            out.append((ids, ids.index(tokenizer.mask_token_id)))
    return out


def tensor_batch(data, indices, device):
    import torch

    size = max(len(data[i][0]) for i in indices)
    ids = [data[i][0] + [0] * (size - len(data[i][0])) for i in indices]
    positions = [data[i][1] for i in indices]
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(positions, dtype=torch.long, device=device),
    )


def network(source, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = {"revision": REVISION} if source == MODEL_ID else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **config)
    if tokenizer.pad_token_id != 0 or tokenizer.mask_token_id is None:
        raise ValueError("Ожидался токенизатор RuBERT-tiny2")

    class PriceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained(
                source, use_safetensors=True, add_pooling_layer=False, **config
            )
            # Словарь занимает заметную часть памяти. Обновляем слои контекста и классификатор.
            self.bert.embeddings.word_embeddings.requires_grad_(False)
            h = self.bert.config.hidden_size
            self.head = torch.nn.Sequential(
                torch.nn.LayerNorm(2 * h), torch.nn.Dropout(0.15), torch.nn.Linear(2 * h, 1)
            )

        def forward(self, ids, positions):
            hidden = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
            marked = hidden[torch.arange(ids.size(0), device=ids.device), positions]
            return self.head(torch.cat((hidden[:, 0], marked), dim=1)).squeeze(-1)

    return tokenizer, PriceModel().to(device)


def optimize(net, data, y, args, device, quick):
    import torch
    from transformers import get_linear_schedule_with_warmup

    rng = random.Random(42)
    encoder = [p for p in net.bert.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": encoder, "lr": 4e-5}, {"params": net.head.parameters(), "lr": 5e-4}],
        weight_decay=0.01,
        foreach=False,
    )
    steps = math.ceil(len(data) / 32) * (1 if quick else args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.08 * steps), num_training_steps=steps
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net.train()
    start = time.monotonic()
    count = 0
    for epoch in range(1 if quick else args.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for offset in range(0, len(order), 32):
            group = order[offset : offset + 32]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for j in range(0, len(group), args.batch):
                idx = group[j : j + args.batch]
                logits = net(*tensor_batch(data, idx, device))
                labels = torch.tensor([y[i] for i in idx], dtype=torch.float32, device=device)
                loss = loss_fn(logits, labels) / len(group)
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            count += 1
            if count == 1 or count % 100 == 0 or count == steps:
                print(
                    f"Эпоха {epoch + 1}, шаг {count}/{steps}, loss {total:.4f}, "
                    f"прошло {time.monotonic() - start:.1f} с",
                    flush=True,
                )
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        print(f"Пик памяти тензоров PyTorch {torch.cuda.max_memory_allocated() / 2**20:.0f} МиБ")
    net.eval()


def infer(net, data, batch, device):
    import torch

    output = np.empty(len(data), dtype=np.float64)
    order = sorted(range(len(data)), key=lambda j: len(data[j][0]))
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            ids = order[i : i + batch]
            output[ids] = torch.sigmoid(net(*tensor_batch(data, ids, device))).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Нечисловая оценка RuBERT")
    return output


def validate_base(rows, examples, nn_examples):
    if len(examples) != len(nn_examples) or any(
        x["row"] != y["row"] or x["text"] != y["text"] for x, y in zip(examples, nn_examples)
    ):
        raise ValueError("Разный порядок кандидатов в двух моделях")
    assert len(set(r["chat_id"] for r in rows)) == len(rows)
