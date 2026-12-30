"""Binning grids, regressions, conditioned nulls and significance tests.

Uncertainties are sample standard deviations over replicates (ddof = 1) unless a name says
SEM.  Bin edges, fit windows and minimum counts enter the published numbers; do not change
the defaults.
"""

import itertools
import math
from collections import namedtuple

import numpy as np
from scipy import stats as sp_stats
from scipy.ndimage import label as nd_label

NAN = float("nan")


# ---------------------------------------------------------------------------
# Binning grids: bin b holds integers with edges[b] <= x < edges[b + 1]
# ---------------------------------------------------------------------------

def log_edges(max_val, bins_per_decade=10):
    """Integer-aligned logarithmic edges from 1 to max_val + 1."""
    n = int(round(math.log10(float(max_val)) * bins_per_decade)) + 1
    edges = np.unique(np.floor(np.geomspace(1.0, float(max_val), n)).astype(np.int64))
    if edges[0] != 1:
        edges = np.insert(edges, 0, 1)
    if edges[-1] <= max_val:
        edges = np.append(edges, max_val + 1)
    return edges


def cluster_edges(max_size=5_000_000, exact_up_to=10, bins_per_decade=6):
    """One bin per size up to `exact_up_to`, logarithmic bins beyond."""
    exact = np.arange(1, exact_up_to + 2, dtype=np.int64)
    start = float(exact[-1])
    n = max(2, int(round(math.log10(float(max_size) / start) * bins_per_decade))) + 1
    tail = np.floor(np.geomspace(start, float(max_size + 1), n)).astype(np.int64)
    edges = np.unique(np.concatenate([exact, tail]))
    if edges[-1] <= max_size:
        edges = np.append(edges, max_size + 1)
    return edges


COARSE_AREA_EDGES = np.array(
    [1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 5_000_000],
    dtype=np.int64,
)
FINE_AREA_EDGES = log_edges(5_000_000)
CSD_EDGES = cluster_edges()            # static clusters


def bin_centers_and_widths(edges):
    """Geometric mean of the smallest and largest integer in each bin, and bin widths."""
    lo = edges[:-1].astype(np.float64)
    hi = edges[1:].astype(np.float64)
    return np.where(hi - 1.0 > lo, np.sqrt(lo * (hi - 1.0)), lo), hi - lo


# ---------------------------------------------------------------------------
# Averages and regressions
# ---------------------------------------------------------------------------

def mean_std(vals):
    """Mean and sample Std of the finite entries (Std = 0 for a single entry)."""
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return NAN, NAN
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def sem(vals):
    """Standard error of the mean of the finite entries."""
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    return float(np.std(arr, ddof=1)) / math.sqrt(len(arr)) if len(arr) > 1 else NAN


def ols_loglog(xs, ys):
    """Unweighted fit ln y = slope * ln x + intercept over positive finite points."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ok = (xs > 0) & (ys > 0) & np.isfinite(ys)
    if int(np.sum(ok)) < 2:
        return NAN, NAN
    lx, ly = np.log(xs[ok]), np.log(ys[ok])
    mx, my = float(np.mean(lx)), float(np.mean(ly))
    sxx = float(np.sum((lx - mx) ** 2))
    if sxx <= 0.0:
        return NAN, NAN
    slope = float(np.sum((lx - mx) * (ly - my)) / sxx)
    return slope, my - slope * mx


def _wls_loglog(x, y, w):
    """Count-weighted version of `ols_loglog`; needs at least three points."""
    if len(x) < 3:
        return NAN, NAN
    lx, ly = np.log(x), np.log(y)
    W = float(np.sum(w))
    mx = float(np.sum(w * lx)) / W
    my = float(np.sum(w * ly)) / W
    sxx = float(np.sum(w * (lx - mx) ** 2))
    if sxx <= 0.0:
        return NAN, NAN
    slope = float(np.sum(w * (lx - mx) * (ly - my)) / sxx)
    return slope, my - slope * mx


def fit_powerlaw_tau(edges, counts, x_min, x_max, min_count=5):
    """Fit P(x) ~ x^-tau to a histogram on [x_min, x_max].  Returns (tau, intercept, bins)."""
    counts = np.asarray(counts, dtype=np.float64)
    centers, widths = bin_centers_and_widths(edges)
    total = float(np.sum(counts))
    if total <= 0.0:
        return NAN, NAN, 0
    ok = (counts >= min_count) & (centers >= x_min) & (centers <= x_max)
    slope, intercept = _wls_loglog(centers[ok], counts[ok] / (total * widths[ok]), counts[ok])
    return -slope, intercept, int(np.sum(ok))


def fit_conditional_SA(bin_stats, a_min, a_max, min_count):
    """Fit <S | A> ~ A^gamma on [a_min, a_max].  Returns (gamma, bins).

    `bin_stats` columns: count, sum A, sum S.  The published fits use min_count = 20
    for BTW and Manna and 10 for the KMS models.
    """
    cnt, A_sum, S_sum = (bin_stats[:, i].astype(np.float64) for i in range(3))
    keep = (cnt >= min_count) & (A_sum > 0.0) & (S_sum > 0.0)
    A, S, w = A_sum[keep] / cnt[keep], S_sum[keep] / cnt[keep], cnt[keep]
    ok = (A >= a_min) & (A <= a_max)
    return _wls_loglog(A[ok], S[ok], w[ok])[0], int(np.sum(ok))


def replicate_exponent(values):
    """OLS exponent in L for each replicate.  `values[L][rep]` is the observable.

    Returns (list of slopes, list of intercepts, sorted Ls); only replicates present at every
    L are used.
    """
    Ls = sorted(values)
    reps = sorted(set.intersection(*(set(values[L]) for L in Ls)))
    fits = [ols_loglog(Ls, [values[L][r] for L in Ls]) for r in reps]
    return [f[0] for f in fits], [f[1] for f in fits], Ls


# ---------------------------------------------------------------------------
# Exact reference: Dirichlet Green's function
# ---------------------------------------------------------------------------

def dirichlet_green_core(L):
    """Mean of G(x, x) over the central core, computed from the sine modes.

    G is the inverse of the L x L Dirichlet Laplacian.  In stationary BTW and Manna the mean
    number of topplings of the drop site x equals G(x, x).
    """
    xs = np.arange(L // 4 + 1, L - L // 4 + 1, dtype=np.float64)
    ks = np.arange(1, L + 1, dtype=np.float64)
    modes = np.sin(np.outer(xs, ks) * (math.pi / (L + 1.0)))
    w = (2.0 / (L + 1.0)) * np.mean(modes * modes, axis=0)
    lam = 2.0 - 2.0 * np.cos(ks * math.pi / (L + 1.0))
    return float(np.sum(np.outer(w, w) / (lam[:, None] + lam[None, :])))


# ---------------------------------------------------------------------------
# Stopping-rim nulls
# ---------------------------------------------------------------------------

NullResult = namedtuple("NullResult", ["phi_obs", "phi_null", "E_rim", "delta_phi", "eta_rim", "or_mh", "coverage"])


def mantel_haenszel_or(a, b, c, d):
    """Pooled odds ratio of 2 x 2 tables [[a, b], [c, d]] over strata."""
    T = a + b + c + d
    num = float(np.sum(a * d / T))
    den = float(np.sum(b * c / T))
    return num / den if den > 0.0 else NAN


def eval_conditioned_null(base, rim, min_base=10.0):
    """Observed S_0 share of the rim against its expectation from matched core sites.

    `base` and `rim` count sites by conditioning stratum, last axis [C, S_0].  Strata with
    fewer than `min_base` baseline sites are dropped; `coverage` is the rim fraction kept.
    """
    base, rim = base.reshape(-1, 2), rim.reshape(-1, 2)
    total = float(np.sum(rim))
    if total <= 0.0:
        return NullResult(*(NAN,) * 7)
    keep = (np.sum(base, axis=1) >= min_base) & (np.sum(rim, axis=1) > 0.0)
    covered = float(np.sum(np.sum(rim, axis=1)[keep]))
    if covered <= 0.0:
        return NullResult(*(NAN,) * 6, 0.0)
    a, b = rim[keep, 1], rim[keep, 0]
    c, d = base[keep, 1], base[keep, 0]
    obs = float(np.sum(a)) / covered
    null = float(np.sum((a + b) / covered * (c / (c + d))))
    return NullResult(
        obs,
        null,
        obs / null if null > 0.0 else NAN,
        obs - null,
        (obs - null) / (1.0 - null) if null < 1.0 else NAN,
        mantel_haenszel_or(a, b, c, d),
        covered / total,
    )


def summarize_nulls(pairs, min_base=10.0):
    """Mean and Std of every NullResult field over replicates given as (base, rim) pairs.

    Fractions are returned in percent (delta_phi in percentage points).
    """
    rows = np.asarray([eval_conditioned_null(b, r, min_base) for b, r in pairs])
    rows = rows * np.array([100.0, 100.0, 1.0, 100.0, 1.0, 1.0, 100.0])
    return NullResult(*(mean_std(rows[:, i]) for i in range(7)))


def _single_site_null(drop_hs, rim_hs):
    """Observed S_0 share of the rim, and the share expected from the heights alone."""
    n_rim = float(np.sum(rim_hs))
    drops_h = np.sum(drop_hs, axis=1)
    f0_h = np.divide(drop_hs[:, 1], drops_h, out=np.zeros(4), where=drops_h > 0.0)
    return float(np.sum(rim_hs[:, 1])) / n_rim, float(np.sum(np.sum(rim_hs, axis=1) / n_rim * f0_h))


def mosaic_rim_obs_and_null_stats(blk_drop_hs, blk_rim_hs):
    """Observed and height-matched S_0 rim share of one long run, with block SEMs.

    Returns (obs, SEM, null, SEM, enrichment, SEM).
    """
    if float(np.sum(blk_rim_hs)) <= 0.0:
        return (NAN,) * 6
    obs, null = _single_site_null(np.sum(blk_drop_hs, axis=0), np.sum(blk_rim_hs, axis=0))
    blocks = np.array([
        _single_site_null(d, r) for d, r in zip(blk_drop_hs, blk_rim_hs) if np.sum(d) > 0.0 and np.sum(r) > 0.0
    ]).reshape(-1, 2)
    pos = blocks[:, 1] > 0.0
    return (
        obs, sem(blocks[:, 0]), null, sem(blocks[:, 1]),
        obs / null if null > 0.0 else NAN, sem(blocks[pos, 0] / blocks[pos, 1]),
    )


# ---------------------------------------------------------------------------
# Site percolation reference
# ---------------------------------------------------------------------------

def site_percolation_csd(p_occ, edges, seed, L_perc=1024, n_samples=400):
    """Cluster-size density of 4-connected site percolation at occupation `p_occ` < p_c.

    Returns (centers, density) for bins with at least ten clusters, or (None, None) if
    `p_occ` is out of range or no cluster was found.
    """
    if not 0.0 < p_occ < 0.59:           # p_c = 0.5927
        return None, None
    rng = np.random.default_rng(seed)
    counts = np.zeros(len(edges) - 1, dtype=np.float64)
    n_clusters = 0
    for _ in range(n_samples):
        lab, nc = nd_label(rng.random((L_perc, L_perc)) < p_occ)
        sizes = np.bincount(lab.ravel())[1:]
        idx = np.clip(np.searchsorted(edges, sizes, side="right") - 1, 0, len(edges) - 2)
        np.add.at(counts, idx, 1.0)
        n_clusters += nc
    if n_clusters == 0:
        return None, None
    centers, widths = bin_centers_and_widths(edges)
    ok = counts >= 10
    return centers[ok], counts[ok] / (float(n_clusters) * widths[ok])


# ---------------------------------------------------------------------------
# Trigger strata, counterfactuals, distance scaling
# ---------------------------------------------------------------------------

def stratum_mean_areas(trig):
    """Mean areas by trigger stratum, with partial counterfactuals.

    trig[category, k, :6] holds n, n(q > 1), sum A, n(q = 1), sum A(q = 1), sum A(q > 1) for
    categories S_0, small and large clusters; k is n_3 (BTW, Manna) or n_crit (KMS).
      cf_n3: S_0 mean areas reweighted to the overall k distribution
      cf1:   clusters get P(q > 1) of S_0 but keep their areas at given wave class
      cf2:   clusters keep P(q > 1) but get the areas of S_0
    """
    cat = np.sum(trig[:, :, :6], axis=1)
    s0, c = cat[0], cat[1] + cat[2]
    n = s0[0] + c[0]
    if s0[0] <= 0.0:
        return None

    def split(x):
        """(P(q > 1), <A | q = 1>, <A | q > 1>)"""
        return (
            x[1] / x[0] if x[0] > 0 else 0.0,
            x[4] / x[3] if x[3] > 0 else 0.0,
            x[5] / x[1] if x[1] > 0 else 0.0,
        )

    w_s0, w_c = s0[0] / n, c[0] / n
    A_s0 = s0[2] / s0[0]
    p_s0, A_s0_q1, A_s0_qm = split(s0)
    p_c, A_c_q1, A_c_qm = split(c)

    num = den = 0.0
    for k in range(trig.shape[1]):
        n_s0, n_c = trig[0, k, 0], trig[1, k, 0] + trig[2, k, 0]
        if n_s0 + n_c <= 0.0:
            continue
        if n_s0 > 0.0:
            num += (n_s0 + n_c) * (trig[0, k, 2] / n_s0)
        else:
            num += trig[1, k, 2] + trig[2, k, 2]
        den += n_s0 + n_c
    return {
        "w_s0": w_s0,
        "all": (s0[2] + c[2]) / n,
        "c": c[2] / c[0] if c[0] > 0 else NAN,
        "s0": A_s0,
        "s0_reweighted": num / den,
        "cf1": w_s0 * A_s0 + w_c * ((1.0 - p_s0) * A_c_q1 + p_s0 * A_c_qm),
        "cf2": w_s0 * A_s0 + w_c * ((1.0 - p_c) * A_s0_q1 + p_c * A_s0_qm),
    }


def surviving_gap(b_all, b_cf, ref):
    """Percentage of the exponent gap to `ref` = (mean, Std) left in a counterfactual.

    Returns (percentage, Std), with Std propagated from the replicate covariance, or NaN if
    the gap is at most 0.05.
    """
    b_all, b_cf = np.asarray(b_all, dtype=np.float64), np.asarray(b_cf, dtype=np.float64)
    ok = np.isfinite(b_all) & np.isfinite(b_cf)
    if int(np.sum(ok)) < 2:
        return NAN, NAN
    b_all, b_cf = b_all[ok], b_cf[ok]
    removed = b_all - b_cf
    gap = float(np.mean(b_all)) - ref[0]
    if gap <= 0.05:
        return NAN, NAN
    m_rem, s_rem = float(np.mean(removed)), float(np.std(removed, ddof=1))
    s_all = float(np.std(b_all, ddof=1))
    cov = float(np.cov(b_all, removed, ddof=1)[0, 1])
    var = (
        (s_rem / gap) ** 2
        + (m_rem / gap ** 2) ** 2 * (s_all ** 2 + ref[1] ** 2)
        - 2.0 * (m_rem / gap ** 3) * cov
    )
    return 100.0 * (float(np.mean(b_cf)) - ref[0]) / gap, 100.0 * math.sqrt(max(var, 0.0))


def beta_decomposition(trig_by_L, ref):
    """beta_A per stratum and counterfactual from trig_by_L[L][rep].

    Returns ({key: ((mean, Std), (gap %, Std))}, {L: mean S_0 trigger weight}).
    """
    strata = {L: {r: stratum_mean_areas(t) for r, t in reps.items()} for L, reps in trig_by_L.items()}
    slopes = {
        key: replicate_exponent({L: {r: m[key] for r, m in reps.items()} for L, reps in strata.items()})[0]
        for key in ("all", "c", "s0", "s0_reweighted", "cf1", "cf2")
    }
    out = {key: (mean_std(b), surviving_gap(slopes["all"], b, ref)) for key, b in slopes.items()}
    return out, {L: mean_std([m["w_s0"] for m in reps.values()])[0] for L, reps in strata.items()}


def distance_scaling(dist_by_L, min_count=10):
    """beta_A at fixed distance to S_0 from dist_by_L[L][rep][distance, n_3, (n, n(q>1), sum A, ..)].

    Returns {"overall": (mean, Std), "bins": [{"all", "n2", "n3"}, ...]}; n2 and n3 restrict
    to triggers with two or three h = 3 neighbors.
    """
    def beta(select, floor):
        values = {}
        for L, reps in dist_by_L.items():
            values[L] = {}
            for r, td in reps.items():
                n, A = select(td)
                values[L][r] = float(A) / float(n) if n >= floor else NAN
        return mean_std(replicate_exponent(values)[0])

    n_bins = next(iter(next(iter(dist_by_L.values())).values())).shape[0]
    bins = []
    for b in range(n_bins):
        bins.append({
            "all": beta(lambda td: (np.sum(td[b, :, 0]), np.sum(td[b, :, 2])), min_count),
            "n2": beta(lambda td: (td[b, 2, 0], td[b, 2, 2]), min_count),
            "n3": beta(lambda td: (td[b, 3, 0], td[b, 3, 2]), min_count),
        })
    return {"overall": beta(lambda td: (np.sum(td[:, :, 0]), np.sum(td[:, :, 2])), 1), "bins": bins}


def multiwave_probability(trig_reps, cat, min_pool=20, min_rep=5):
    """P(q > 1) in percent against n_3 (or n_crit) for one trigger category.

    Returns (x, mean, Std), skipping x with fewer than `min_pool` pooled triggers.
    Replicates with fewer than `min_rep` triggers at x are left out.
    """
    pooled = np.sum(trig_reps, axis=0)
    xs, means, stds = [], [], []
    for k in range(5):
        if float(pooled[cat, k, 0]) < min_pool:
            continue
        m, s = mean_std([100.0 * float(t[cat, k, 1]) / float(t[cat, k, 0]) for t in trig_reps if t[cat, k, 0] >= min_rep])
        xs.append(k)
        means.append(m)
        stds.append(s)
    return np.asarray(xs, dtype=np.float64), np.asarray(means), np.asarray(stds)


# ---------------------------------------------------------------------------
# Paired tests
# ---------------------------------------------------------------------------

def paired_ttest(diffs):
    """(t, two-sided p) of paired differences against zero."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return NAN, NAN
    s = float(np.std(arr, ddof=1))
    if s <= 0.0:
        return (math.inf, 0.0) if np.mean(arr) != 0.0 else (0.0, 1.0)
    t = float(np.mean(arr)) / (s / math.sqrt(n))
    return t, float(2.0 * sp_stats.t.sf(abs(t), df=n - 1))


def sign_flip_p(diffs):
    """Exact two-sided sign-flip permutation p-value of the mean (all 2^n sign patterns)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return NAN
    if len(arr) > 20:
        raise ValueError("exact enumeration is limited to 20 pairs")
    observed = abs(float(np.mean(arr)))
    hits = sum(abs(float(np.mean(arr * np.asarray(s)))) >= observed - 1e-12
               for s in itertools.product((-1.0, 1.0), repeat=len(arr)))
    return hits / 2 ** len(arr)
