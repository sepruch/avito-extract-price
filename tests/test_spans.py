"""Быстрые тесты без обучения. Запуск python -m unittest tests.test_spans."""

import json
import unittest

from src.spans import (
    choose,
    collect,
    extract_candidates,
    extract_spans,
    fuller_form,
    original_spans,
)


class TestPrices(unittest.TestCase):
    def test_examples(self):
        for text, expected in [
            ("Бюджет 1 500 000 рублей", "1 500 000 рублей"),
            ("Предлагаю миллион", "миллион"),
            ("За 12,5к заберу", "12,5к"),
            ("Ну максимум 13 тысяч.", "13 тысяч"),
            ("От 10 до 15 тысяч", "15 тысяч"),
            ("До 1’850?", "1’850"),
            ("За 1'5 рассмотрите?", "1'5"),
            ("Дам 50. 000₽!", "50. 000₽"),
            ("За 55  000₽ заберу", "55  000₽"),
            ("Бюджет до 1\u00a0500\u00a0000 рублей.", "1\u00a0500\u00a0000 рублей"),
            ("Ну тысяч 5", "тысяч 5"),
            ("За 300 тиш беру", "300 тиш"),
            ("За 5 О отдадите?", "5 О"),
            ("20-ку предлагаю", "20-ку"),
            ("Потяну 50.000₽/мес", "50.000₽/мес"),
            ("За 2миль500т", "2миль500т"),
        ]:
            with self.subTest(text=text):
                self.assertIn(expected, extract_candidates(text))
                spans = extract_spans(text)
                self.assertTrue(all(text[s["start"] : s["end"]] == s["text"] for s in spans))
                self.assertTrue(all(old in spans for old in original_spans(text)))

    def test_noise(self):
        self.assertEqual(extract_candidates("Разрешите обсудить скидку на заказ?"), [])
        self.assertEqual(extract_candidates(r"<PHONE-#3> \uD83C\uDF38"), [])
        for text in ["15:00", "50’30’30", "5:100", "300-350", "10 тысяч 5 дней"]:
            self.assertNotIn(text, extract_candidates(text))

    def test_repeated(self):
        ex = [{"text": x} for x in ["600", "600 т", "650 т"]]
        self.assertEqual(fuller_form(0, [0, 1, 2], ex, [0.9, 0.8, 0.7]), 1)
        self.assertEqual(fuller_form(0, [0, 2], ex, [0.9, 0.3, 0.7]), 0)

    def test_proxy_returns_original(self):
        msgs = [{"side": True, "text": "Я за 6 тысяч"}, {"side": False, "text": "За 1’850?"}]
        rows = [{"chat_id": "007", "vertical": "Goods", "payload": json.dumps(msgs)}]
        variants, records = collect(rows)
        self.assertEqual(len(variants), 1)
        ex = [{"row": 0, "text": x} for x in ["1", "850"]]
        view = [{"row": 0, "text": "1.850"}]
        for confidence, expected in [(0.2, "NONE"), (0.7, "1’850")]:
            result = choose(rows, ex, [0.1, 0.2], records, view, [confidence], {"Goods": 0.5})
            self.assertEqual(result["007"], expected)


if __name__ == "__main__":
    unittest.main()
