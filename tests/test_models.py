"""Small-lattice checks of the four models, wave rigidity and recurrence."""

import itertools
import unittest

import numpy as np

import tests  # noqa: F401  (sets the import path)
import run_mechanisms
from sandpile import dynamics as dyn
from sandpile import init, stats
from sandpile.rng import rand_int, seed_xoshiro

L = 24
INSIDE = init.interior_mask(L).astype(bool)
OFFSETS = init.neighbor_offsets(L)


def start(model, seed=1):
    """(rng, rule, heights, weights, thresholds, workspace) of a model on the L x L lattice."""
    rng = seed_xoshiro(seed)
    if model.startswith("kms"):
        directed = model == "kms_dir"
        w, H = init.build_kms_matrix(L, 4, directed, rng)
        h = init.init_kms_dir(L, H, rng) if directed else init.sample_kms_undir_recurrent(L, w, H, rng)
        return rng, dyn.KMS, h, w, H, dyn.make_workspace(L, rng, w, H)
    ws = dyn.uniform_workspace(L, rng)
    w, H = np.ones((INSIDE.size, 4), dtype=np.int32), np.full(INSIDE.size, 4)
    if model == "btw":
        return rng, dyn.BTW, init.sample_btw_recurrent(L, rng), w, H, ws
    h = init.init_manna(L, rng)
    dyn.prime_direction_bits(ws)
    return rng, dyn.MANNA, h, w, H, ws


def random_site(rng):
    return (rand_int(rng, L) + 1) * (L + 2) + rand_int(rng, L) + 1


class Relaxation(unittest.TestCase):
    def run_model(self, model):
        """Drive the model and return (avalanches, those in which a site out-topples i_0)."""
        rng, rule, h, w, H, ws = start(model)
        n_avalanches = n_violations = 0
        for _ in range(3000):
            u = random_site(rng)
            if h[u] + 1 < H[u]:
                h[u] += 1
                continue
            before = h.copy()
            before[u] += 1
            av = dyn.relax(rule, ws, h, OFFSETS, u)
            nu = np.where(ws.topp == ws.stamp[0], ws.nu, 0)
            self.assertTrue(np.all((h[INSIDE] >= 0) & (h[INSIDE] < H[INSIDE])))
            self.assertEqual(av[:4], (np.count_nonzero(nu), nu.sum(), nu[u], nu.max()))
            if rule == dyn.MANNA:
                lost = int(before[INSIDE].sum() - h[INSIDE].sum())
                self.assertTrue(0 <= lost <= 4 * av.S)
            else:
                # final state = initial state minus topplings times the toppling matrix
                expected = before - nu * H
                for d in range(4):
                    np.add.at(expected, np.arange(h.size)[INSIDE] + OFFSETS[d], (nu * w[:, d])[INSIDE])
                np.testing.assert_array_equal(h[INSIDE], expected[INSIDE])
            n_avalanches += 1
            n_violations += av.max_nu > av.q
        self.assertGreater(n_avalanches, 300)
        return n_violations

    def test_balanced_models_are_wave_rigid(self):
        self.assertEqual(self.run_model("btw"), 0)
        self.assertEqual(self.run_model("kms_undir"), 0)

    def test_unbalanced_models_are_not(self):
        self.assertGreater(self.run_model("manna"), 0)
        self.assertGreater(self.run_model("kms_dir"), 0)

    def test_first_wave_split_is_abelian(self):
        """Splitting off the first wave changes nothing, and waves topple each site once."""
        rng, _, h, _, _, ws = start("btw")
        ws2 = dyn.uniform_workspace(L, rng)
        for _ in range(3000):
            u = random_site(rng)
            if h[u] < 3:
                h[u] += 1
                continue
            h2 = h.copy()
            av = dyn.relax(dyn.BTW, ws, h, OFFSETS, u)
            av2, w1_area, w1_S = dyn.relax_btw_first_wave(ws2, h2, OFFSETS, u)
            np.testing.assert_array_equal(h, h2)
            self.assertEqual(av[:4], av2[:4])
            self.assertEqual(w1_area, w1_S)
            self.assertTrue(w1_area == av.area if av.q == 1 else w1_area <= av.area)

    def test_mean_topplings_follow_green_function(self):
        rng = seed_xoshiro(1)
        h = init.sample_btw_recurrent(64, rng)
        s = dyn.run_scaling(64, dyn.BTW, 0, 200_000, rng, h, stats.COARSE_AREA_EDGES, stats.FINE_AREA_EDGES)[0]
        self.assertLess(abs(s[4] / s[0] / stats.dirichlet_green_core(64) - 1.0), 0.05)


class TouchingClusters(unittest.TestCase):
    def test_only_manna_clusters_touch(self):
        """An avalanche's rim separates new clusters from old ones, except in Manna."""
        for model in ("kms_dir", "manna"):
            r = run_mechanisms.simulate({"model": model, "L": 48, "warmup": 5_000, "steps": 5_000, "n_snapshots": 10, "seed": 7})
            tracked, merged = r["csd_counts"].sum(), r["csd_merged"].sum()
            if model == "manna":
                self.assertLess(merged, tracked)
            else:
                np.testing.assert_array_equal(r["csd_merged"], r["csd_counts"])


def lattice(heights):
    """Flat array of `heights` surrounded by the empty frame."""
    return np.pad(np.asarray(heights, dtype=np.int32), 1).ravel()


class Recurrence(unittest.TestCase):
    def test_burning_count_equals_determinant(self):
        """The number of recurrent BTW configurations is the determinant of the Laplacian."""
        for size, n_recurrent in ((1, 4), (2, 192), (3, 100_352)):
            count = sum(init.check_recurrent(size, lattice(np.reshape(heights, (size, size))))
                        for heights in itertools.product(range(4), repeat=size ** 2))
            self.assertEqual(count, n_recurrent)

    def test_forbidden_pair_is_not_recurrent(self):
        """Two neighboring empty sites never burn, wherever they are on the lattice."""
        for r, c in itertools.product(range(8), range(7)):
            heights = np.full((8, 8), 3)
            heights[r, c:c + 2] = 0
            self.assertFalse(init.check_recurrent(8, lattice(heights)))
            self.assertFalse(init.check_recurrent(8, lattice(heights.T)))

    def test_samplers_give_recurrent_states(self):
        for seed in range(3):
            rng = seed_xoshiro(seed)
            self.assertTrue(init.check_recurrent(32, init.sample_btw_recurrent(32, rng)))
            w, H = init.build_kms_matrix(32, 4, False, rng)
            h = init.sample_kms_undir_recurrent(32, w, H, rng)
            self.assertTrue(init.check_recurrent_weighted(32, h, w))

    def test_kms_balance(self):
        """Weights out of a site add up to H; weights into it only in the undirected model."""
        sites = np.arange(INSIDE.size)[INSIDE]
        bulk = sites[[INSIDE[u + OFFSETS].all() for u in sites]]
        for directed in (False, True):
            w, H = init.build_kms_matrix(L, 4, directed, seed_xoshiro(3))
            np.testing.assert_array_equal(H[sites], w[sites].sum(axis=1))
            incoming = sum(w[bulk + OFFSETS[d], back] for d, back in enumerate((1, 0, 3, 2)))
            self.assertEqual(bool(np.all(incoming == H[bulk])), not directed)


if __name__ == "__main__":
    unittest.main()
