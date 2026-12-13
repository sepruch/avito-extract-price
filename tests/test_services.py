"""Быстрые проверки services.py. Обучение не требуется."""

import unittest

import numpy as np
from src.services import refine


def candidate(i, text, vertical="Services", same_turn=False):
    return {"row": i, "text": text, "facts": {"vertical": vertical, "same_turn": same_turn}}


class TestServices(unittest.TestCase):
    def test_isolation(self):
        data = [candidate(i, "1000", v) for i, v in enumerate(("Realty", "Goods", "Transport"))]
        base = np.array([0.31, 0.55, 0.4])
        np.testing.assert_array_equal(refine(data, base, np.zeros(3)), base)

    def test_one_candidate(self):
        data = [candidate(0, "20"), candidate(1, "1500")]
        base = np.array([0.5, 0.28])
        new = refine(data, base, np.array([0.01, 0.8]))
        self.assertEqual(new[0], 0)
        self.assertGreater(new[1], 0.4)
        np.testing.assert_array_equal(base, [0.5, 0.28])

    def test_repeated_offer(self):
        data = [candidate(0, "45"), candidate(0, "50"), candidate(0, "55")]
        new = refine(data, np.array([0.55, 0.45, 0.05]), np.array([0.4, 0.45, 0.98]))
        self.assertEqual(new.argmax(), 1)
        self.assertEqual(new[2], 0.05)

    def test_different_sizes(self):
        data = [candidate(0, "9000"), candidate(0, "40")]
        base = np.array([0.51, 0.38])
        np.testing.assert_array_equal(refine(data, base, np.array([0.01, 0.98])), base)

    def test_period(self):
        data = [candidate(0, "6т.р."), candidate(0, "6т.р")]
        base = np.array([0.65, 0.42])
        np.testing.assert_array_equal(refine(data, base, np.array([0.05, 0.96])), base)


if __name__ == "__main__":
    unittest.main()
