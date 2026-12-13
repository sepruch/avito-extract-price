import unittest

from src.features import make_candidates
from src.intent import NONE, revise


def options(s, p=0.2):
    return [(e, p) for e in make_candidates([{"text": s, "side": False}], "Services")]


class IntentTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(revise(NONE, options("Я думал в 8 тысяч уложиться")), ("8 тысяч", "wish"))

    def test_preserve_spelling(self):
        self.assertEqual(revise(NONE, options("Готов заплатить 12,5К")), ("12,5К", "wish"))

    def test_buying(self):
        self.assertEqual(revise("500", options("Отдадите за 500?")), ("500", ""))

    def test_selling(self):
        self.assertEqual(revise("836", options("Отдам за 836")), (NONE, "sell"))

    def test_repeated(self):
        self.assertEqual(
            revise("500", options("Продам за 500") + options("Могу заплатить 500")), ("500", "")
        )

    def test_negative(self):
        for s in [
            "Я не готов заплатить 1500",
            "Я думал 2 часа",
            "Я хотел скидку 800",
            "Планировал на 17:00",
            "Я хотел продать за 800",
        ]:
            with self.subTest(s=s):
                self.assertEqual(revise(NONE, options(s)), (NONE, ""))

    def test_weak(self):
        self.assertEqual(revise(NONE, options("Рассчитывал на 1500", 0.03)), (NONE, ""))

    def test_no_candidates(self):
        self.assertEqual(revise(NONE, []), (NONE, ""))


if __name__ == "__main__":
    unittest.main()
