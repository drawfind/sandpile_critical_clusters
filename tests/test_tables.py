"""The archives reproduce every cell of the manuscript tables."""

import json
import re
import unittest
from pathlib import Path

from tests import DATA

import analyze_tables
from sandpile import archive

EXPECTED = json.loads((Path(__file__).parent / "manuscript_tables.json").read_text())
LABEL_COLUMNS = {"I": 2, "II": 2, "III": 1, "IV": 1, "V": 1, "VI": 2, "VII": 1, "VIII": 1}


def numbers(cell):
    return re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", cell)


@unittest.skipUnless((DATA / archive.SCALING).exists(), "archives not in data/")
class ManuscriptTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = analyze_tables.Data(str(DATA))

    def test_cells(self):
        for table, expected in EXPECTED.items():
            _, parts = analyze_tables.TABLES[table](self.data)
            if table == "VI":
                parts = parts[:1]                        # the second part holds the footnote values
            rows = [row[LABEL_COLUMNS[table]:] for _, part in parts for row in part]
            self.assertEqual(len(rows), len(expected), table)
            for i, (got, want) in enumerate(zip(rows, expected)):
                if table == "II" and len(got) == 7:
                    self.assertGreaterEqual(float(got.pop()), 99.9)      # coverage, quoted in the caption
                self.assertEqual(len(got), len(want), (table, i))
                for j, (g, w) in enumerate(zip(got, want)):
                    with self.subTest(table=table, row=i, column=j):
                        self.assertEqual(numbers(g), numbers(w))

    def test_table_vi_footnote(self):
        rows = analyze_tables.TABLES["VI"](self.data)[1][1][1]
        self.assertEqual(rows[0][5:7], ["1.195 ± 0.012", "1.184 ± 0.011"])
        self.assertEqual(rows[1][5:7], ["1.364 ± 0.005", "1.366 ± 0.002"])


if __name__ == "__main__":
    unittest.main()
