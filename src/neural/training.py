"""Обучение одной из двух нейросетей. Импортируется только через train.py."""

import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..io import read_rows, save_arrays
from ..paths import ARTIFACTS, WEIGHTS
from ..pipeline import Split
from . import tiny


def run(stage, batch, quick):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Для дообучения нужен PyTorch с CUDA.")
    device = torch.device("cuda")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    WEIGHTS.mkdir(exist_ok=True)
    family = tiny
    if stage == "conversation":
        from transformers import BertTokenizerFast

        from . import conversation as family
        from .download import ensure_model

        # Можно указать уже загруженный каталог, не копируя веса в проект.
        folder = os.environ.get("AVITO_CONVERSATION_DIR")
        if folder:
            from . import download

            download.FOLDER = Path(folder)
        path = ensure_model()
        tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=False)
        if tokenizer.pad_token_id != 0 or tokenizer.mask_token_id is None:
            raise ValueError("Проверь словарь токенизатора")
        net = family.PriceModel(path).to(device)
        limit = family.LIMIT
    else:
        folder = Path(os.environ.get("AVITO_TINY_DIR", WEIGHTS / "tiny"))
        tokenizer, net = tiny.network(folder if folder.is_dir() else tiny.MODEL_ID, device)
        limit = 160
    rows = read_rows("train")
    examples = family.contexts(rows[:512] if quick else rows)
    if quick:
        random.Random(42).shuffle(examples)
        examples = examples[:64]
    y = [int(rows[e["row"]]["target"] == e["text"]) for e in examples]
    packed = tiny.pack(tokenizer, examples, limit)
    print("Кандидатов", len(y), "с правильной ценой", sum(y))
    signatures = {}
    splits = {}
    if quick:
        splits["probe"] = packed
    else:
        for name in ("val", "test"):
            split = Split.load(name)
            items = family.contexts(split.rows)
            tiny.validate_base(split.rows, split.examples, items)
            signatures[name] = split.signature()
            splits[name] = tiny.pack(tokenizer, items, limit)
    if stage == "tiny":
        tiny.optimize(net, packed, y, SimpleNamespace(batch=batch, epochs=2), device, quick)
        values = {name: tiny.infer(net, seq, batch, device) for name, seq in splits.items()}
        if not quick:
            from safetensors.torch import save_file

            save_file(
                {
                    k: p.detach().cpu().contiguous()
                    for k, p in net.named_parameters()
                    if p.requires_grad
                },
                str(WEIGHTS / "tiny_trained.safetensors"),
            )
    elif quick:
        with tempfile.TemporaryDirectory(dir=WEIGHTS) as tmp:
            family.train(net, packed, y, splits, batch, Path(tmp), True)
    else:
        root = WEIGHTS / "checkpoints"
        root.mkdir(exist_ok=True)
        family.train(net, packed, y, splits, batch, root, False)
        with np.load(root / f"epoch{family.EPOCHS}.npz", allow_pickle=False) as data:
            values = {name: data[name] for name in splits}
    if quick:
        print("Проверка пройдена. Оценки моделей не изменены.")
        return
    for name in splits:
        save_arrays(ARTIFACTS / f"{stage}_{name}.npz", signatures[name], **{stage: values[name]})
