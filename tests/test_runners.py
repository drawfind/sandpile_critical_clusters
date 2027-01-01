"""The runners reproduce the archives and feed the table and figure scripts."""

import contextlib
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from tests import DATA

import analyze_tables
import make_figures
import run_borders
import run_distance
import run_first_wave
import run_kms
import run_mechanisms
import run_mosaic
import run_rim_nulls
import run_scaling
import run_snapshots
import run_static_csd
from sandpile import archive


def call(module, *argv):
    with mock.patch("sys.argv", [module.__name__, *map(str, argv)]), contextlib.redirect_stdout(io.StringIO()):
        return module.main()


class Runners(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    @unittest.skipUnless((DATA / archive.SCALING).exists(), "archives not in data/")
    def test_replicates_are_bitwise_identical_to_archives(self):
        """Rerun L = 128 replicates with default seeds, warmup and steps.

        The manuscript runs recorded more: further fields, and further trailing columns in the
        arrays listed in `longer`.
        """
        longer = {"coarse_a", "fine_a", "trig_n3", "interv_diag"}
        for runner, name, model in (
            (run_scaling, archive.SCALING, "manna"),
            (run_static_csd, archive.STATIC_CSD, "btw"),
            (run_rim_nulls, archive.RIM_BTW, "btw"),
            (run_kms, archive.KMS, "kms_undir"),
            (run_kms, archive.KMS, "kms_dir"),
            (run_mechanisms, archive.MECHANISMS, "kms_dir"),
        ):
            call(runner, "--data-dir", self.tmp, "--L", 128, "--reps", 1, "--workers", 1, "--models", model)
            got = archive.load_archive(self.tmp / name)
            want = archive.load_archive(DATA / name)
            for a, b in ((got[0], want[0]), (got[1][model, 128, 0], archive.current_layout(want[1][model, 128, 0]))):
                self.assertLessEqual(set(a), set(b))
                for field in set(a) - {"elapsed"}:
                    with self.subTest(model=model, field=field):
                        old = b[field][..., :a[field].shape[-1]] if field in longer else b[field]
                        np.testing.assert_array_equal(a[field], old)

    def test_pipeline(self):
        """Short runs of all ensembles, then every table and figure from the new archives."""
        data = self.tmp / "data"
        common = ["--data-dir", data, "--L", 24, 32, "--steps", 3000, "--warmup", 500, "--workers", 2]
        for runner in (run_scaling, run_static_csd, run_rim_nulls, run_distance, run_first_wave, run_kms, run_mechanisms,
                       run_borders):
            call(runner, *common, "--reps", 2)
        call(run_mosaic, *common)
        call(run_snapshots, "--data-dir", data, "--L", 64, "--warmup", 2000)
        self.assertEqual(call(analyze_tables, "--data-dir", data), 0)
        for name in archive.SNAPSHOT.values():
            (data / name.replace("1024", "64")).rename(data / name)
        call(make_figures, "--data-dir", data, "--out-dir", self.tmp / "figures")
        self.assertEqual(len(list((self.tmp / "figures").glob("*.png"))), 5)

    def test_border_records(self):
        """Every touched site is counted once, and rims agree between the three stratifications."""
        call(run_borders, "--data-dir", self.tmp, "--L", 24, "--reps", 1, "--steps", 3000, "--warmup", 2000,
             "--workers", 2)
        shared, records = archive.load_archive(self.tmp / archive.BORDERS)
        self.assertEqual({key[0] for key in records}, set(run_borders.MODELS))
        for (model, L, _), rec in records.items():
            with self.subTest(model=model):
                self.assertGreater(rec["tail"], 0)
                self.assertEqual(rec["ages"].shape[1], len(shared["age_edges"]) - 1)
                np.testing.assert_array_equal(rec["rim"].sum(1), rec["reached"][:, :, 1])
                np.testing.assert_array_equal(rec["base"].sum((0, 1)), rec["ages"].sum(1))
                self.assertEqual(rec["rim"][1, 1:].sum(), 0)     # one grain below threshold: must topple
                self.assertEqual("rim_box" in rec, model in ("btw", "manna"))
                if "rim_box" in rec:
                    np.testing.assert_array_equal(rec["rim_box"].sum(0), rec["rim"].sum((0, 1)))
                    np.testing.assert_array_equal(rec["base_box"].sum(0), rec["base"].sum((0, 1)))

    def test_existing_records_are_kept(self):
        options = ["--data-dir", self.tmp, "--L", 24, "--reps", 1, "--warmup", 100, "--workers", 1]
        call(run_distance, *options, "--steps", 500)
        before = (self.tmp / archive.DISTANCE).read_bytes()
        call(run_distance, *options, "--steps", 500)
        self.assertEqual((self.tmp / archive.DISTANCE).read_bytes(), before)
        with self.assertRaisesRegex(SystemExit, "already holds"):
            call(run_distance, *options, "--steps", 600)
        self.assertEqual((self.tmp / archive.DISTANCE).read_bytes(), before)

    def test_concurrent_writers_keep_all_records(self):
        """Ensembles 3 and 4 share an archive and may run at the same time."""
        path = str(self.tmp / "shared.npz")
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda rep: archive.add_record(path, {}, ("btw", 8, rep), {"x": rep}), range(40)))
        _, records = archive.load_archive(path)
        self.assertEqual({key[2]: rec["x"] for key, rec in records.items()}, {rep: rep for rep in range(40)})


if __name__ == "__main__":
    unittest.main()
