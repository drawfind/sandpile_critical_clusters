"""Statistics helpers against closed forms, and binning grids against the archives."""

import math
import unittest

import numpy as np

from tests import DATA

from sandpile import archive, stats


class Stats(unittest.TestCase):
    @unittest.skipUnless((DATA / archive.SCALING).exists(), "archives not in data/")
    def test_edges_match_archives(self):
        for name, field, edges in (
            (archive.SCALING, "coarse_area_edges", stats.COARSE_AREA_EDGES),
            (archive.SCALING, "fine_area_edges", stats.FINE_AREA_EDGES),
            (archive.SCALING, "fine_s_edges", stats.FINE_S_EDGES),
            (archive.STATIC_CSD, "csd_edges", stats.CSD_EDGES),
            (archive.RIM_MANNA_WAVE, "w1_edges", stats.CSD_EDGES),
        ):
            np.testing.assert_array_equal(archive.load_archive(DATA / name)[0][field], edges)

    def test_power_laws_are_recovered(self):
        x = np.array([128.0, 256.0, 512.0])
        slope, intercept = stats.ols_loglog(x, 3.0 * x ** 1.6)
        self.assertAlmostEqual(slope, 1.6)
        self.assertAlmostEqual(math.exp(intercept), 3.0)
        centers, widths = stats.bin_centers_and_widths(stats.CSD_EDGES)
        counts = 1e12 * centers ** -1.6 * widths
        self.assertAlmostEqual(stats.fit_powerlaw_tau(stats.CSD_EDGES, counts, 10, 1e4)[0], 1.6)
        n, A = np.full(5, 100.0), np.array([1e2, 3e2, 1e3, 3e3, 1e4])
        table = np.column_stack([n, n * A, n * A ** 1.25])
        self.assertAlmostEqual(stats.fit_conditional_SA(table, 1e2, 1e4, 20)[0], 1.25)

    def test_conditioned_null(self):
        base = np.array([[90.0, 10.0], [60.0, 40.0], [5.0, 0.0]])
        r = stats.eval_conditioned_null(base, 2.0 * base)
        self.assertAlmostEqual(r.phi_obs, r.phi_null)
        self.assertAlmostEqual(r.or_mh, 1.0)
        self.assertAlmostEqual(r.coverage, 200 / 205)          # last stratum is below min_base
        r = stats.eval_conditioned_null(np.array([[80.0, 20.0]]), np.array([[50.0, 50.0]]))
        np.testing.assert_allclose((r.E_rim, r.eta_rim, r.or_mh), (2.5, 0.375, 4.0))

    def test_paired_tests(self):
        self.assertEqual(stats.sign_flip_p([1, 2, 3, 4, 5]), 2 / 32)
        self.assertEqual(stats.sign_flip_p([1, -1]), 1.0)
        np.testing.assert_allclose(stats.paired_ttest([1.0, 2.0, 3.0]), (3.4641016, 0.0741799), rtol=1e-6)

    def test_green_function(self):
        L = 8
        lap = 4 * np.eye(L * L)
        for i in range(L * L):
            for j in range(L * L):
                if abs(i // L - j // L) + abs(i % L - j % L) == 1:
                    lap[i, j] = -1
        diag = np.diag(np.linalg.inv(lap)).reshape(L, L)
        self.assertAlmostEqual(stats.dirichlet_green_core(L), diag[2:6, 2:6].mean())


if __name__ == "__main__":
    unittest.main()
