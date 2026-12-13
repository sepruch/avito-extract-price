"""Проверка валидатора CSV. Запуск python test_audit.py"""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from src.validation import check_csv, normalized


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.file = Path(self.home.name) / "probe.csv"
        self.rows = [
            {
                "chat_id": "007",
                "payload": json.dumps(
                    [
                        {"side": False, "text": "За 12,5к заберу"},
                        {"side": True, "text": "14 тысяч минимум"},
                    ]
                ),
            },
            {"chat_id": "008", "payload": "[]"},
        ]
        self.good = [["chat_id", "target_price"], ["008", "NONE"], ["007", "12,5к"]]

    def read(self, table):
        with self.file.open("w", encoding="utf-8", newline="") as fp:
            csv.writer(fp).writerows(table)
        with redirect_stdout(StringIO()):
            return check_csv(self.file, self.rows)

    def test_correct(self):
        self.assertEqual(self.read(self.good), {"007": "12,5к", "008": "NONE"})

    def test_bad_values(self):
        for value in ("", " ", "12,5к ", "14 тысяч", "none", "12500"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.read(self.good[:2] + [["007", value]])

    def test_invalid_ids(self):
        for table in (self.good[:-1], self.good + [self.good[1]], self.good[:2] + [["7", "12,5к"]]):
            with self.assertRaises(ValueError):
                self.read(table)

    def test_bad_format(self):
        with self.assertRaises(ValueError):
            self.read(self.good[:2] + [["007", "12", "5к"]])
        with self.assertRaises(ValueError):
            self.read([["chat_id", "target"]] + self.good[1:])

    def test_roles(self):
        def key(role, text):
            return normalized({"payload": json.dumps([{"side": role, "text": text}])})

        self.assertEqual(key(False, "ЗА  500"), key(False, "за 500"))
        self.assertNotEqual(key(False, "за 500"), key(True, "за 500"))
        self.assertNotEqual(key(False, "за 500"), key(False, "за 600"))


if __name__ == "__main__":
    unittest.main()
