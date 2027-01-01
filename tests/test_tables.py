"""The archives reproduce every cell of the manuscript tables."""

import json
import re
import unittest
from pathlib import Path

from tests import DATA

import analyze_tables
from sandpile import archive

EXPECTED = json.loads((Path(__file__).parent / "manuscript_tables.json").read_text())
LABEL_COLUMNS = {"I": 2, "II": 2, "III": 1, "IV": 1, "V": 2, "VI": 2, "VII": 1}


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

    def test_text_numbers(self):
        """A sample of the numbers quoted in the text, at least one per ensemble."""
        got = {key: value for _, rows in analyze_tables.TABLES["text"](self.data)[1] for key, value in rows}
        for key, value in {
            "btw: p_trig, L = 1024": "0.446 ± 0.001",
            "btw: P(q > 1)": "43.4 ± 0.2%",
            "manna: <A | q > 1>": "49,262 ± 1,017",
            "manna / percolation, s = 23–33; 34–49": "0.86; 0.82",
            "btw: P(q > 1), clusters / S_0 at n_3 = 1–3": "1.7–2.4",
            "beta_A at d = 0": "1.28 ± 0.05",
            "beta_A at d = 1, L <= 512; L >= 512": "1.41 ± 0.04; 1.23 ± 0.12",
            "beta_A at d = 9–16, L <= 512; L >= 512": "1.47 ± 0.04; 1.37 ± 0.06",
            "collapse, all triggers: x": "0.60 ± 0.02",
            "collapse, all triggers: chi^2 / dof; scatter; scatter at x = 0": "29 / 21; 4%; 28%",
            "collapse, n_3 = 2: x": "0.57 ± 0.05",
            "collapse, n_3 = 3: x": "0.67 ± 0.08",
            "n_3 = 3, d = 1–2: N, C_2–C_4": "191–382",
            "<|W1| | q > 1> in C_lg": "32,361",
            "kms_undir: D_c": "1.873 ± 0.072",
            "btw: |A n C| / |C|, A and |C| >= 0.01 N, all L": "52–57%",
            "btw: |A n C_host| / |A|": "43.6%",
            "btw: tau_c, s = 10–100; 10^4–10^5": "1.56 ± 0.01; 1.87 ± 0.05",
            "kms_undir: <A>, clusters / S_0 at n_crit = 1–3": "3.2–6.0",
            "kms_undir / kms_dir: <A>": "4.4",
            "kms_dir: P(H = H'), exact": "8,092 / 65,536",
            "kms_dir: runs with rim OR > 1": "25 of 25",
            "kms_dir, L = 512: cluster sites that are balanced": "12.9 ± 0.2%",
            "manna, L = 512, touching clusters merged: ratio to percolation, s = 1–10": "0.97–1.00",
            "manna, L = 512: clusters lost by merging": "1.9%",
            "btw, L = 2048: median age, S_0": "59.6 ± 9.2",
            "btw: excess of lost-grain sites explained by 3 x 3 heights, by L": "17%; 13%; 9%; 6%; 5%",
            "kms_undir: P_stop, S_0 that gained grains / clusters, all L": "1.3–2.0",
            "manna, L = 512: toppled sites with unchanged height": "31.2 ± 0.0%",
        }.items():
            with self.subTest(quantity=key):
                self.assertEqual(got[key], value)


if __name__ == "__main__":
    unittest.main()
