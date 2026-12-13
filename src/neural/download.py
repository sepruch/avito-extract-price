"""Загрузка проверенной ревизии Conversational RuBERT."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

FOLDER = Path(__file__).resolve().parents[2] / "weights" / "conversation"
REV = "645946ce91842a52eaacb2705c77e59194145ffa"
URL = f"https://huggingface.co/DeepPavlov/rubert-base-cased-conversational/resolve/{REV}/"
DIGEST = "a299b6726dbe7d7e082124e1260d1c7c94e8a2a3552712f66c141b25d4ba2fac"
SIZE = 714355318
STEP = 16 * 1024**2
FILES = {
    "config.json": "059b127faf4cce975eee0321b69253a56697cb79",
    "vocab.txt": "a95740b522bdec894c9038f8dfb4e405c9e7910d",
    "special_tokens_map.json": "e7b0375001f109a6b8873d756ad4f7bbb15fbaa5",
    "tokenizer_config.json": "57f1746bbcd1842e6a2a4d8c948d309e8d09ecde",
}


def get(name, bounds=None):
    for attempt in range(5):
        try:
            headers = {}
            if bounds:
                start, end = bounds
                headers["Range"] = f"bytes={start}-{end - 1}"
            with urlopen(Request(URL + name, headers=headers), timeout=80) as r:
                if bounds and (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}"
                ):
                    raise ValueError("Сервер не подтвердил нужную часть файла")
                data = r.read()
            if bounds and len(data) != end - start:
                raise ValueError("Неполная загрузка")
            return data
        except (OSError, ValueError) as err:
            if attempt == 4:
                raise
            print("Повтор загрузки", name, bounds, str(err)[:80], flush=True)
            time.sleep(2 + attempt)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8388608), b""):
            h.update(buf)
    return h.hexdigest()


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def ensure_model():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        dest = FOLDER / name
        if not dest.exists() or blob(dest.read_bytes()) != digest:
            data = get(name)
            if blob(data) != digest:
                raise ValueError(f"Контрольная сумма {name} не совпала")
            dest.write_bytes(data)
    weights = FOLDER / "pytorch_model.bin"
    if weights.exists() and sha(weights) == DIGEST:
        return FOLDER

    def load_part(start):
        end = min(start + STEP, SIZE)
        part = FOLDER / f"part-{start:09d}"
        if not part.exists() or part.stat().st_size != end - start:
            part.write_bytes(get(weights.name, (start, end)))
        return part

    offsets = range(0, SIZE, STEP)
    with ThreadPoolExecutor(4) as pool:
        parts = []
        for i, part in enumerate(pool.map(load_part, offsets), 1):
            parts.append(part)
            if i % 5 == 0 or i == len(offsets):
                print("Фрагментов получено", i, "/", len(offsets), flush=True)
    tmp = weights.with_suffix(".assembling")
    with tmp.open("wb") as file:
        for part in parts:
            file.write(part.read_bytes())
    if sha(tmp) != DIGEST:
        raise ValueError("Повреждение весов. Полная контрольная сумма не совпала.")
    tmp.replace(weights)
    for part in parts:
        part.unlink()
    return FOLDER
