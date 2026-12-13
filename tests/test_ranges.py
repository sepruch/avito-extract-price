"""Проверка второго прохода без обучения моделей."""

import unittest

from src.ranges import BEFORE_UNIT, NONE, alternatives, as_digits, refine


class PriceTest(unittest.TestCase):
    def pairs(self, s):
        return [(raw, num) for _, _, _, raw, num in alternatives(s, "Realty")]

    def test_range(self):
        self.assertEqual(self.pairs("Готов за 10–15 тысяч"), [("15 тысяч", "15 тысяч")])
        self.assertEqual(self.pairs("От 100 до 150"), [("150", "150")])
        self.assertEqual(self.pairs("Предлагаю 1,2 - 1,5 млн"), [("1,5 млн", "1,5 млн")])
        self.assertEqual(self.pairs("за 100-120К"), [("120К", "120К")])

    def test_ignore(self):
        for s in (
            "Через 10-15 минут",
            "За 2-3 месяца",
            "на 5-7 дней",
            "размер 40-50 см",
            "Привезу в 12:00",
            "скидка 5-10%",
            "Ищу 50-60 кв. м",
            "Готов за 100–70",
            "от 2 до 3 часов",
        ):
            with self.subTest(s=s):
                self.assertEqual(self.pairs(s), [])

    def test_prefix(self):
        for left in ("Нужно штук ", "Квадратов ", "Пробег: ", "Размер от ", "Метров "):
            self.assertTrue(BEFORE_UNIT.search(left))
        for left in ("Потрачу ", "бюджет ", "Куплю за ", "10 штук за "):
            self.assertFalse(BEFORE_UNIT.search(left))

    def test_words(self):
        self.assertEqual(self.pairs("Потрачу Две тысячи рублей!"), [("Две тысячи рублей", "2000")])
        self.assertEqual(self.pairs("За четыре триста"), [("четыре триста", "4300000")])
        self.assertEqual(as_digits("двести пятьдесят тысяч", "Goods"), "250000")
        self.assertEqual(as_digits("семь восемь", "Goods"), None)
        self.assertEqual(as_digits("миллион пятьсот", "Realty"), "1500000")

    def test_safe(self):
        rows = [dict(chat_id="007", vertical="Goods")]
        candidates = [(0, "range", "15 тысяч", 0.99)]
        self.assertEqual(refine(rows, {"007": "20 тысяч"}, candidates)["007"], "20 тысяч")
        self.assertEqual(refine(rows, {"007": NONE}, candidates)["007"], "15 тысяч")
        self.assertEqual(
            refine(rows, {"007": NONE}, [(0, "range", "15 тысяч", 0.001)])["007"], NONE
        )


if __name__ == "__main__":
    unittest.main()
