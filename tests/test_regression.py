"""Регрессионные проверки на исходных данных из задания."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.io import save_answer
from src.metrics import evaluate
from src.paths import ARTIFACTS, DATA
from src.pipeline import Split, get_scores, predict
from src.ranking import Ranker


@unittest.skipUnless(
    (DATA / "test.csv").is_file() and (DATA / "val.csv").is_file(),
    "Для сверки с V11 нужны исходные CSV",
)
class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranker = Ranker.load(ARTIFACTS / "ranker.json")

    def test_validation(self):
        val = Split.load("val")
        answers = predict(val, self.ranker)
        self.assertAlmostEqual(evaluate(val.rows, answers, False), 0.900688, places=6)

    def test_submission(self):
        test = Split.load("test")
        answers = predict(test, self.ranker)
        self.assertEqual(len(answers), 3349)
        self.assertEqual(sum(v != "NONE" for v in answers.values()), 1211)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "answer.csv"
            save_answer(test.rows, answers, output)
            self.assertEqual(
                hashlib.sha256(output.read_bytes()).hexdigest(),
                "1096c6ba044fc0e27bc3d6fdf828dc4569e5f6189e45361f9bad1d662052e999",
            )

    def test_changed_order(self):
        split = Split.load("val")
        split.rows.reverse()
        with self.assertRaises(ValueError):
            get_scores(split)


if __name__ == "__main__":
    unittest.main()
