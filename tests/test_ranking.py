"""Минимальные тесты второго уровня."""

import json
import unittest

from src.features import make_candidates
from src.ranking import abbreviation, annotate, can_replace, pairs, revise, wording


def examples(*texts):
    msgs = [{"side": False, "text": text} for text in texts]
    ex = make_candidates(msgs, "Transport")
    annotate({"payload": json.dumps(msgs)}, ex, [0.7] * len(ex))
    return ex


class BargainTest(unittest.TestCase):
    def test_increase(self):
        a, b = list(pairs(examples("За 257 тысяч заберу", "Давайте 270")))[0]
        self.assertEqual((a["text"], b["text"]), ("257 тысяч", "270"))

    def test_equal(self):
        self.assertEqual(list(pairs(examples("За 500", "За 500 тысяч"))), [])

    def test_echo(self):
        self.assertEqual(len(list(pairs(examples("Даю 200", "Даю 200", "За 210")))), 1)

    def test_not_offer(self):
        for text in ("Я его за 600 купил", "Дам в обмен с доплатой 50", "400 не потяну"):
            self.assertFalse(can_replace(examples(text)[0]), text)

    def test_old_offer(self):
        self.assertTrue(can_replace(examples("За 300 взял бы")[0]))

    def test_full_form(self):
        ex = examples("За 1.5 млн руб готов купить", "Повторю 1,5 млн")
        self.assertEqual(wording(ex[1], ex), "1.5 млн руб")

    def test_preserve_abbreviation(self):
        self.assertEqual(abbreviation("25т.р", examples("Можно за 25т.р.?")), "25т.р.")
        self.assertEqual(abbreviation("25т.р", examples("Можно за 25т.р?")), "25т.р")
        self.assertEqual(abbreviation("300", examples("Я бы дал 300.")), "300")

    def test_cutoff(self):
        self.assertEqual(
            revise(["100", "120"], [(0, "110", 0.51), (1, "130", 0.8)], 0.55), ["100", "130"]
        )


if __name__ == "__main__":
    unittest.main()
