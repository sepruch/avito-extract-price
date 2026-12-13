"""Частичное дообучение разговорного RuBERT с контрольными точками."""

import json
import math
import random
import time

import numpy as np
import torch
from transformers import AutoModel, get_linear_schedule_with_warmup

from ..candidates import SERVICE, extract_spans
from ..io import train_digest
from . import tiny
from .download import REV

LIMIT = 128
EPOCHS = 2
GROUP = 32
SEED = 42
SAVE_EVERY = 200
LAYERS = 4


def contexts(rows):
    """Сохраняем регистр и выделяем одну проверяемую сумму в диалоге."""

    def clean(s):
        return " ".join(SERVICE.sub(" ", s).replace("[MASK]", " ").split())

    examples = []
    for i, row in enumerate(rows):
        msgs = json.loads(row["payload"])
        turns = [("Продавец: " if m["side"] else "Покупатель: ") + clean(m["text"]) for m in msgs]
        for j, msg in enumerate(msgs):
            if msg["side"]:
                continue
            raw = msg["text"]
            for span in extract_spans(raw):
                price = span["text"]
                left = clean(raw[: span["start"]])[-140:]
                right = clean(raw[span["end"] :])[:140]
                prefix = " ".join(turns[max(0, j - 3) : j])[-190:]
                suffix = " ".join(turns[j + 1 : j + 4])[:190]
                current = f"Покупатель: {left} [MASK] {price} [MASK] {right}"
                category = tiny.CATEGORIES[row["vertical"]].capitalize()
                context = f"{category}. {prefix} {current} {suffix}"
                examples.append({"row": i, "text": price, "input": context})
    return examples


class PriceModel(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        from transformers.utils import logging

        previous = logging.get_verbosity()
        try:
            logging.set_verbosity_error()
            self.bert, info = AutoModel.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=False,
                weights_only=True,
                add_pooling_layer=False,
                output_loading_info=True,
            )
        finally:
            logging.set_verbosity(previous)
        # Не нужны исходные головы предобучения и pooler. Остальное проверяем.
        extra = [k for k in info["unexpected_keys"] if not k.startswith(("cls.", "pooler."))]
        if extra or info.get("error_msgs"):
            raise ValueError(f"Проверь веса RuBERT: {extra[:3]}, {info.get('error_msgs')}")
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Не все веса RuBERT загружены: {info['missing_keys'][:3]}")
        self.bert.requires_grad_(False)
        for layer in self.bert.encoder.layer[-LAYERS:]:
            layer.requires_grad_(True)
        size = 2 * self.bert.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(size), torch.nn.Dropout(0.15), torch.nn.Linear(size, 1)
        )

    def train(self, mode=True):
        super().train(mode)
        # Отключаем случайное зануление признаков в замороженной части.
        self.bert.embeddings.eval()
        for layer in self.bert.encoder.layer[:-LAYERS]:
            layer.eval()
        return self

    def forward(self, ids, positions):
        hidden = self.bert(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state
        marked = hidden[torch.arange(ids.size(0), device=ids.device), positions]
        return self.head(torch.cat((hidden[:, 0], marked), dim=1)).squeeze(-1)


def save_state(path, key, step, net, opt, schedule):
    layers = {k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad}
    state = dict(
        key=key,
        step=step,
        layers=layers,
        optimizer=opt.state_dict(),
        schedule=schedule.state_dict(),
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
    )
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    print(f"Сохранён шаг {step}", flush=True)


def restore(path, key, net, opt, schedule):
    if not path.exists():
        return 0
    state = torch.load(path, weights_only=True, map_location="cpu")
    layers = {k: v for k, v in net.named_parameters() if v.requires_grad}
    if state["key"] != key or set(layers) != set(state["layers"]):
        raise ValueError(
            "Настройки изменились. Сохрани старую папку результатов под другим именем."
        )
    with torch.no_grad():
        for name, param in layers.items():
            param.copy_(state["layers"][name])
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    print("Восстановлен шаг", state["step"], flush=True)
    return state["step"]


def train(net, data, y, splits, batch, root, quick):
    steps = math.ceil(len(data) / GROUP)
    total = steps if quick else steps * EPOCHS
    key = (REV, LAYERS, GROUP, LIMIT, SEED, total, train_digest(), "conversation-1")
    path = root / "checkpoint.pt"
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.bert.parameters() if p.requires_grad], "lr": 3e-5},
            {"params": net.head.parameters(), "lr": 4e-4},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    schedule = get_linear_schedule_with_warmup(opt, int(0.08 * total), total)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    step = restore(path, key, net, opt, schedule)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, 2 if quick else EPOCHS + 1):
        output = root / f"epoch{epoch}.npz"
        if step >= epoch * steps and output.exists():
            with np.load(output, allow_pickle=False) as scores:
                if scores["key"].item() != str(key):
                    raise ValueError("Оценки от другого эксперимента")
            continue
        if step > epoch * steps:
            raise ValueError("Утеряны оценки предыдущей эпохи. Нужен запуск в чистой папке.")
        order = list(range(len(data)))
        random.Random(SEED + epoch).shuffle(order)
        net.train()
        start = time.monotonic()
        initial = step
        while step < epoch * steps:
            offset = (step % steps) * GROUP
            group = order[offset : offset + GROUP]
            opt.zero_grad(set_to_none=True)
            loss_value = 0.0
            for j in range(0, len(group), batch):
                idx = group[j : j + batch]
                logits = net(*tiny.tensor_batch(data, idx, "cuda"))
                labels = torch.tensor([y[i] for i in idx], dtype=torch.float32, device="cuda")
                loss = loss_fn(logits, labels) / len(group)
                loss.backward()
                loss_value += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            step += 1
            if quick or step == initial + 1 or step % 50 == 0 or step == epoch * steps:
                print(
                    f"Эпоха {epoch}, шаг {step}/{total}, loss {loss_value:.4f}, "
                    f"прошло с начала отрезка {time.monotonic() - start:.1f} с",
                    flush=True,
                )
            if quick and step == 1:
                save_state(path, key, step, net, opt, schedule)
                expected = net.head[-1].weight.detach().clone()
                with torch.no_grad():
                    net.head[-1].weight.zero_()
                restored = restore(path, key, net, opt, schedule)
                if restored != step or not torch.equal(expected, net.head[-1].weight):
                    raise ValueError("Ошибка восстановления")
                start = time.monotonic()
            elif not quick and (step % SAVE_EVERY == 0 or step == epoch * steps):
                save_state(path, key, step, net, opt, schedule)
        net.eval()
        print("Получаем оценки кандидатов...", flush=True)
        scores = {name: tiny.infer(net, packed, batch, "cuda") for name, packed in splits.items()}
        tmp = output.with_suffix(".tmp.npz")
        np.savez(tmp, key=str(key), **scores)
        tmp.replace(output)
    print(f"Пик памяти тензоров PyTorch {torch.cuda.max_memory_allocated() / 2**20:.0f} МиБ")
