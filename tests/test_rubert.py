"""Проверки подготовки текстов без загрузки PyTorch и RuBERT."""

import json
import unittest

from src.features import build_dataset
from src.neural import tiny as r


def row(*messages):
    return {
        "chat_id": "007",
        "vertical": "Transport",
        "payload": json.dumps(
            [{"side": side, "text": text} for side, text in messages], ensure_ascii=False
        ),
    }


class TestContexts(unittest.TestCase):
    def test_speakers(self):
        rows = [
            row((False, "Рассмотрите предложение на 413?"), (True, "469"), (False, "В карточке вижу сумму 469"))
        ]
        ex = r.contexts(rows)
        self.assertEqual(["413", "469"], [e["text"] for e in ex])
        self.assertIn("продавец: 469", ex[0]["input"])
        self.assertIn("[MASK] 469 [MASK]", ex[1]["input"])
        r.validate_base(rows, build_dataset(rows), ex)

    def test_original(self):
        rows = [row((True, "За 14 тысяч отдам"), (False, "За 12,5К заберу?"))]
        self.assertEqual(r.contexts(rows)[0]["text"], "12,5К")
        self.assertEqual(r.contexts([row((True, "За 14 тысяч отдам"), (False, "Дорого"))]), [])

    def test_long_context(self):
        class Tokenizer:
            mask_token_id = 4
            cls_token_id, sep_token_id = 2, 3

            def __call__(self, examples, **kwargs):
                return {"input_ids": [[6] * 500 + [4, 17, 4] + [7] * 380]}

        ids, idx = r.pack(Tokenizer(), [{"input": "a"}], 160)[0]
        self.assertLessEqual(len(ids), 160)
        self.assertEqual(ids[idx : idx + 3], [4, 17, 4])

    def test_order(self):
        rows = [row((False, "500 или 700"))]
        with self.assertRaises(ValueError):
            r.validate_base(rows, build_dataset(rows), r.contexts(rows)[::-1])


if __name__ == "__main__":
    unittest.main()
