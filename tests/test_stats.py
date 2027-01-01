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
            (archive.STATIC_CSD, "csd_edges", stats.CSD_EDGES),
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

    def test_border_statistics(self):
        base = np.array([[80.0, 15.0, 5.0], [60.0, 30.0, 10.0]])
        r = stats.border_null(base, np.array([[10.0, 10.0, 0.0], [10.0, 10.0, 0.0]]), 1)
        np.testing.assert_allclose((r.phi_obs, r.phi_null), (0.5, 0.225))
        # clusters stop in 10% and 20% of visits; type 1 is reached three times as often in stratum 1
        reached = np.array([[[90.0, 10.0], [50.0, 50.0]], [[80.0, 20.0], [150.0, 150.0]]])
        np.testing.assert_allclose(stats.stopping_probabilities(reached, 1), (0.5, 0.175))
        self.assertAlmostEqual(stats.median_age(np.array([1.0, 2.0, 1.0]), np.array([1.0, 2.0, 8.0, 9.0])), 3.0)

    def test_distance_collapse(self):
        """The rescaling exponent of synthetic areas is recovered, also at fixed n_3."""
        rng, dist = np.random.default_rng(3), {}
        for L in (128, 256, 512, 1024):
            u = np.log(np.concatenate([[0.5], stats.DISTANCES, [30.0]]) / L ** 0.6)
            for r in range(5):
                cells = np.zeros((7, 5, 4))
                cells[..., 0] = 1000.0
                cells[..., 2] = 1000.0 * L ** 1.6 * np.exp(0.3 * u - 0.03 * u * u + 0.01 * rng.normal(size=7))[:, None]
                dist.setdefault(L, {})[r] = cells
        # the overall mean of these areas is not a power law of L, so normalize by hand
        for L, reps in dist.items():
            for cells in reps.values():
                cells[6, :, 2] += 35_000.0 * L ** 1.6 / 5 - cells[..., 2].sum() / 5
        for n3 in (None, 2):
            fit = stats.distance_collapse(dist, n3)
            self.assertAlmostEqual(fit["x"][0], 0.6, delta=0.03)
            self.assertLess(fit["scatter"], 0.02)
            self.assertGreater(fit["scatter_0"], 0.05)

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
