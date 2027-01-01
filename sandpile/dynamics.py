"""Relaxation kernels, cluster tracking and the recording loops of all ensembles.

Relaxation.  `relax` adds one grain and topples in FIFO order, emptying each site in bulk
(k = h // H topplings at once).  The single loop in `_topple` serves BTW, Manna and KMS.  It
stores the pre-avalanche height and cluster label of every site on first contact and clears
the label.

Critical clusters.  A site toppled by an avalanche whose height is unchanged afterwards
belongs to that avalanche's critical set C_t.  `ws.label` holds the cluster field; 0 marks
the unclustered scar set S_0.  Ensembles 1-5 write the avalanche number into it
(`_stamp_clusters`), so clusters are the connected components of equal label.  Ensemble 6
keeps explicit cluster ids and sizes instead (`_update_mosaic`).

Every kernel consumes random numbers in the order used for the archived data.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from .init import interior_mask, is_recurrent, neighbor_offsets
from .rng import next_word, rand_int, xoshiro256ss

BTW, MANNA, KMS = 0, 1, 2                        # toppling rules

N_H5_BINS = 25                                   # sum over 24 sites (0..72) in bins of 3
DIST_LABELS = ("0 (S0)", "1", "2", "3-4", "5-8", "9-16", ">16")
N_DIST_BINS = len(DIST_LABELS)
INTERV_NAMES = (                                 # explained in `_run_interventions`
    "ctrl", "shuf_S0", "shuf_S0_shift", "shuf_S0_rec", "shuf_S0_shift_rec", "swap_S0_C", "swap_S0_C_rec",
)
N_INTERV = len(INTERV_NAMES)


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------

Workspace = namedtuple("Workspace", [
    "interior",    # 1 on lattice sites, 0 on the frame
    "fifo",        # ring buffer of active sites, power-of-two length > N
    "queued",      # == stamp while a site is in the ring buffer
    "seen",        # == stamp once a site was touched by the current avalanche
    "topp",        # == stamp once a site toppled in the current avalanche
    "nu",          # topplings per site; valid where topp == stamp
    "h_pre",       # pre-avalanche height; valid where seen == stamp
    "lab_pre",     # pre-avalanche label; valid where seen == stamp
    "label",       # cluster field, 0 = S_0
    "seen_list",   # touched sites in order of first contact
    "topp_list",   # toppled sites in order of first toppling
    "stamp",       # [current avalanche stamp]
    "bits",        # [unused direction bits, number of 2-bit draws left]
    "vis",         # == vis_stamp for sites visited by a capped BFS
    "vis_stamp",   # [current BFS stamp]
    "bfs",         # BFS queue
    "rng",         # generator state used for Manna directions
    "w",           # KMS weights w[u, d]; unused otherwise
    "H",           # KMS thresholds; unused otherwise
])

Avalanche = namedtuple("Avalanche", [
    "area",        # number of distinct toppled sites |A|
    "S",           # total number of topplings
    "q",           # topplings of the drop site (number of waves in balanced models)
    "max_nu",      # largest number of topplings of any site
    "n_seen",      # number of touched sites: toppled sites and stopping rim
])


@njit(cache=True)
def make_workspace(L, rng, w, H):
    """Allocate the scratch arrays of an L x L lattice (fields: see `Workspace`)."""
    n = (L + 2) * (L + 2)
    N = L * L
    cap = 1
    while cap <= N:
        cap <<= 1
    return Workspace(
        interior_mask(L),
        np.empty(cap, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.zeros(n, dtype=np.int32),
        np.empty(N, dtype=np.int32),
        np.empty(N, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.zeros(2, dtype=np.uint64),
        np.zeros(n, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.empty(N, dtype=np.int32),
        rng,
        w,
        H,
    )


@njit(cache=True)
def uniform_workspace(L, rng):
    """Workspace for BTW and Manna, which have no quenched weights."""
    return make_workspace(L, rng, np.zeros((1, 4), dtype=np.int32), np.zeros(1, dtype=np.int32))


@njit(cache=True)
def prime_direction_bits(ws):
    """Draw the first word of Manna directions.

    `run_scaling`, `run_static_csd` and `run_rim_nulls` do this for BTW as well.  BTW never
    uses the word, but drawing it is part of the archived random sequence.
    """
    ws.bits[0] = xoshiro256ss(ws.rng)
    ws.bits[1] = np.uint64(32)


@njit(cache=True)
def core_bounds(L):
    """First and last row (column) of the central L/2 x L/2 core."""
    return L // 4 + 1, L - L // 4


# ---------------------------------------------------------------------------
# Relaxation
# ---------------------------------------------------------------------------

@njit(cache=True)
def _start(ws, h, u0):
    """Open a new avalanche at u0 and add the driving grain.  Returns its stamp."""
    ws.stamp[0] += 1
    if ws.stamp[0] >= 2_000_000_000:             # restart before int32 overflows
        ws.queued[:] = 0
        ws.seen[:] = 0
        ws.topp[:] = 0
        ws.stamp[0] = 1
    stamp = ws.stamp[0]
    ws.seen[u0] = stamp
    ws.h_pre[u0] = h[u0]
    ws.lab_pre[u0] = ws.label[u0]
    ws.label[u0] = 0
    ws.seen_list[0] = u0
    h[u0] += 1
    ws.fifo[0] = u0
    ws.queued[u0] = stamp
    return stamp


@njit(cache=True, inline="always")
def _topple(rule, ws, h, offsets, u0, frozen, area, S, q, max_nu, n_seen):
    """Topple from the single queued site u0 until every site is stable.

    BTW sends k grains to each neighbor and KMS k * w[u, d].  Manna sends each of its 4k
    grains in a random direction given by two bits; unused bits stay in `ws.bits` for the
    next avalanche.  A site may topple more than once per visit (bulk update).

    `frozen` lets u0 topple only once: it keeps collecting grains but is not queued again.
    `area`, `S`, `q`, `max_nu` and `n_seen` are the totals so far: 0, 0, 0, 0, 1 for a new
    avalanche.  Returns the updated totals as an `Avalanche`.
    """
    # Local names instead of ws.<field>, and no helper calls in the loop: otherwise Numba
    # counts array references on every grain transfer, which is several times slower.
    interior, fifo, queued, seen, topp, nu, h_pre, lab_pre, label, seen_list, topp_list = ws[:11]
    rng, w, H = ws.rng, ws.w, ws.H
    mask = len(fifo) - 1
    stamp = ws.stamp[0]
    word = ws.bits[0]
    left = np.int64(ws.bits[1])
    blocked = u0 if frozen else -1
    head, tail = 0, 1
    while head != tail:
        u = fifo[head]
        head = (head + 1) & mask
        queued[u] = 0
        if rule == KMS:                          # k topplings leave u stable
            k = h[u] // H[u]
            h[u] -= k * H[u]
        else:
            k = h[u] >> 2                        # h // 4: number of topplings
            h[u] &= 3                            # h % 4: grains that remain
        if k == 0:
            continue

        S += k
        if u == u0:
            q += k
        if topp[u] != stamp:
            topp[u] = stamp
            topp_list[area] = u
            area += 1
            nu_u = k
        else:
            nu_u = nu[u] + k
        nu[u] = nu_u
        if nu_u > max_nu:
            max_nu = nu_u

        for j in range(4 * k if rule == MANNA else 4):
            if rule == MANNA:
                if left == 0:
                    word = next_word(rng)
                    left = 32
                v = u + offsets[np.int64(word & np.uint64(3))]
                word >>= np.uint64(2)
                left -= 1
                grains = 1
            else:
                v = u + offsets[j]
                grains = k * w[u, j] if rule == KMS else k
            if interior[v] == 0:
                continue
            if seen[v] != stamp:
                seen[v] = stamp
                h_pre[v] = h[v]
                lab_pre[v] = label[v]
                label[v] = 0
                seen_list[n_seen] = v
                n_seen += 1
            h[v] += grains
            if h[v] >= (H[v] if rule == KMS else 4) and queued[v] != stamp and v != blocked:
                queued[v] = stamp
                fifo[tail] = v
                tail = (tail + 1) & mask
    ws.bits[0] = word
    ws.bits[1] = np.uint64(left)
    return Avalanche(area, S, q, max_nu, n_seen)


@njit(cache=True)
def relax(rule, ws, h, offsets, u0):
    """Add a grain at u0, which must be one below threshold, and topple until stable.

    `h` is updated in place.  Returns an `Avalanche`; per-site results stay in `ws`.
    """
    _start(ws, h, u0)
    # `_topple` is inlined, so a constant rule removes the branches of the other models.
    if rule == BTW:
        return _topple(BTW, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)
    if rule == MANNA:
        return _topple(MANNA, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)
    return _topple(KMS, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)


@njit(cache=True)
def relax_btw_first_wave(ws, h, offsets, u0):
    """BTW avalanche split into its first wave and the rest.

    u0 topples once and stays frozen while everything else relaxes, which yields the first
    wave; if u0 is unstable afterwards the remainder is relaxed normally.  By the Abelian
    property the final state equals that of `relax`.
    Returns (avalanche, wave area, wave topplings).
    """
    stamp = _start(ws, h, u0)
    av = _topple(BTW, ws, h, offsets, u0, True, 0, 0, 0, 0, 1)
    w1_area = av.area
    w1_S = av.S
    if h[u0] >= 4:
        ws.fifo[0] = u0
        ws.queued[u0] = stamp
        av = _topple(BTW, ws, h, offsets, u0, False, av.area, av.S, av.q, av.max_nu, av.n_seen)
    return av, w1_area, w1_S


# ---------------------------------------------------------------------------
# Cluster field and local-environment measurements
# ---------------------------------------------------------------------------

@njit(cache=True)
def _stamp_clusters(ws, h, area, aval_id):
    """Write `aval_id` on the critical set C_t (toppled, height unchanged)."""
    for i in range(area):
        u = ws.topp_list[i]
        if h[u] == ws.h_pre[u]:
            ws.label[u] = aval_id


@njit(cache=True)
def _host_size_capped(ws, stride, u0, cap):
    """min(size of the cluster containing u0, cap)."""
    lab = ws.label[u0]
    ws.vis_stamp[0] += 1
    if ws.vis_stamp[0] >= 2_000_000_000:
        ws.vis[:] = 0
        ws.vis_stamp[0] = 1
    vs = ws.vis_stamp[0]
    ws.vis[u0] = vs
    ws.bfs[0] = u0
    head, tail = 0, 1
    while head < tail:
        if tail >= cap:
            return cap
        u = ws.bfs[head]
        head += 1
        for v in (u - stride, u + stride, u - 1, u + 1):
            if ws.label[v] == lab and ws.vis[v] != vs:
                ws.vis[v] = vs
                ws.bfs[tail] = v
                tail += 1
    return min(tail, cap)


@njit(cache=True)
def _dist_to_s0_bin(r0, c0, L, label):
    """Bin (see DIST_LABELS) of the Manhattan distance to the nearest S_0 site."""
    stride = L + 2
    if label[r0 * stride + c0] == 0:
        return 0
    dist = 17                                    # stands for any distance above 16
    for d in range(1, 17):
        for dr in range(-d, d + 1):
            r = r0 + dr
            if r < 1 or r > L:
                continue
            rem = d - abs(dr)
            if (c0 - rem >= 1 and label[r * stride + c0 - rem] == 0) or (
                c0 + rem <= L and label[r * stride + c0 + rem] == 0
            ):
                dist = d
                break
        if dist == d:
            break
    if dist <= 2:
        return dist
    if dist <= 4:
        return 3
    if dist <= 8:
        return 4
    if dist <= 16:
        return 5
    return 6


@njit(cache=True)
def _height_before(ws, h, u, stamp):
    """Height of u before avalanche `stamp`; stamp = -1 gives the current height."""
    return ws.h_pre[u] if ws.seen[u] == stamp else h[u]


@njit(cache=True)
def _nn_profile(ws, h, stride, u, stamp):
    """(number of h = 3 neighbors, sum of neighbor heights) before avalanche `stamp`."""
    n3 = 0
    total = 0
    for v in (u - stride, u + stride, u - 1, u + 1):
        if ws.interior[v] == 1:
            hv = _height_before(ws, h, v, stamp)
            total += hv
            if hv == 3:
                n3 += 1
    return n3, total


@njit(cache=True)
def _box5_sum(ws, h, L, u, stamp):
    """Sum of heights in the 5 x 5 box around u, excluding u, before avalanche `stamp`."""
    stride = L + 2
    r0 = u // stride
    c0 = u - r0 * stride
    total = 0
    for r in range(max(1, r0 - 2), min(L, r0 + 2) + 1):
        for c in range(max(1, c0 - 2), min(L, c0 + 2) + 1):
            v = r * stride + c
            if v != u:
                total += _height_before(ws, h, v, stamp)
    return total


@njit(cache=True)
def _n_crit(ws, h, offsets, u, w, H, stamp):
    """Number of neighbors that one toppling of u would destabilize."""
    n = 0
    for d in range(4):
        v = u + offsets[d]
        if ws.interior[v] == 1 and _height_before(ws, h, v, stamp) + w[u, d] >= H[v]:
            n += 1
    return n


@njit(cache=True)
def find_bin(val, edges):
    """Index b with edges[b] <= val < edges[b + 1], clipped to the valid range."""
    lo = 0
    hi = len(edges) - 2
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if val >= edges[mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


@njit(cache=True)
def _add_cluster_snapshot(ws, L, csd_edges, csd_counts, snap_stats):
    """Add the static cluster-size distribution of the whole lattice to `csd_counts`.

    snap_stats: [snapshots, sum n_clusters, sum s, sum s^2, sum s_max, max s_max,
                 sum f_0(full), sum f_0(core)]
    """
    stride = L + 2
    label = ws.label
    lo, hi = core_bounds(L)
    done = np.zeros(stride * stride, dtype=np.uint8)
    n_s0 = 0
    n_s0_core = 0
    n_clusters = 0
    s_sum = 0.0
    s2_sum = 0.0
    s_max = 0
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u0 = r * stride + c
            lab = label[u0]
            if lab == 0:
                n_s0 += 1
                if lo <= r <= hi and lo <= c <= hi:
                    n_s0_core += 1
                continue
            if done[u0] != 0:
                continue
            done[u0] = 1
            ws.bfs[0] = u0
            head, tail = 0, 1
            while head < tail:
                u = ws.bfs[head]
                head += 1
                for v in (u - stride, u + stride, u - 1, u + 1):
                    if label[v] == lab and done[v] == 0:
                        done[v] = 1
                        ws.bfs[tail] = v
                        tail += 1
            n_clusters += 1
            s_sum += float(tail)
            s2_sum += float(tail) * float(tail)
            s_max = max(s_max, tail)
            csd_counts[find_bin(tail, csd_edges)] += 1.0

    snap_stats[0] += 1.0
    snap_stats[1] += float(n_clusters)
    snap_stats[2] += s_sum
    snap_stats[3] += s2_sum
    snap_stats[4] += float(s_max)
    snap_stats[5] = max(snap_stats[5], float(s_max))
    snap_stats[6] += float(n_s0) / float(L * L)
    snap_stats[7] += float(n_s0_core) / float((hi - lo + 1) ** 2)


@njit(cache=True)
def _snapshot_steps(warmup, steps, n_snapshots):
    """Evenly spaced snapshot times from the end of warmup to the end of the run."""
    n = max(1, n_snapshots)
    out = np.empty(n, dtype=np.int64)
    out[0] = warmup + steps
    if n > 1:
        for k in range(n):
            out[k] = warmup + (k * steps) // (n - 1)
    return out


# ---------------------------------------------------------------------------
# Ensemble 1: scaling
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_scaling(L, rule, warmup, steps, rng, h, coarse_edges, fine_a_edges):
    """Avalanche moments and binned area statistics for core-triggered avalanches.

    scalars: 0 drops, 1 triggers, 2 sum S, 3 sum A, 4 sum q, 5 sum max_nu, 6 sum S/A,
      7 #(max_nu > q), 8 #(A >= 2), 9 #(A >= 2, max_nu > q), 10 #(A >= 100),
      11 #(A >= 100, max_nu > q), 12 sum max_nu/q (A >= 100), 13 #(A >= 0.01 N),
      14-16 (#, sum A, sum S) for q = 1, 17-19 the same for q > 1,
      20 sum A^2, 21 sum A^3, 22 sum S^2, 23 sum S^3,
      24-27 (drops, sum h, sum q, triggers) in the first half of the run, 28-31 second half.
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    ws = uniform_workspace(L, rng)

    scalars = np.zeros(32, dtype=np.float64)
    coarse_a = np.zeros((len(coarse_edges) - 1, 3), dtype=np.float64)   # n, A, S
    fine_a = np.zeros((len(fine_a_edges) - 1, 3), dtype=np.float64)     # n, A, S

    prime_direction_bits(ws)
    for step in range(warmup + steps):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        h0 = h[u0]
        rec = step >= warmup and lo <= r0 <= hi and lo <= c0 <= hi
        half = 24 if step - warmup < steps // 2 else 28
        if rec:
            scalars[0] += 1.0
            scalars[half] += 1.0
            scalars[half + 1] += float(h0)

        if h0 < 3:
            h[u0] = h0 + 1
            continue
        av = relax(rule, ws, h, offsets, u0)
        if not rec:
            continue

        fA, fS, fq, fM = float(av.area), float(av.S), float(av.q), float(av.max_nu)
        exceeds = av.max_nu > av.q
        scalars[1] += 1.0
        scalars[2] += fS
        scalars[3] += fA
        scalars[4] += fq
        scalars[5] += fM
        scalars[6] += fS / fA
        if exceeds:
            scalars[7] += 1.0
        if av.area >= 2:
            scalars[8] += 1.0
            if exceeds:
                scalars[9] += 1.0
        if av.area >= 100:
            scalars[10] += 1.0
            if exceeds:
                scalars[11] += 1.0
            scalars[12] += fM / fq
        if av.area >= tail_cut:
            scalars[13] += 1.0
        k = 14 if av.q == 1 else 17
        scalars[k] += 1.0
        scalars[k + 1] += fA
        scalars[k + 2] += fS
        scalars[20] += fA * fA
        scalars[21] += fA * fA * fA
        scalars[22] += fS * fS
        scalars[23] += fS * fS * fS
        scalars[half + 2] += fq
        scalars[half + 3] += 1.0

        b = find_bin(av.area, coarse_edges)
        coarse_a[b, 0] += 1.0
        coarse_a[b, 1] += fA
        coarse_a[b, 2] += fS
        b = find_bin(av.area, fine_a_edges)
        fine_a[b, 0] += 1.0
        fine_a[b, 1] += fA
        fine_a[b, 2] += fS

    return scalars, coarse_a, fine_a


# ---------------------------------------------------------------------------
# Ensemble 2: static cluster-size distribution
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_static_csd(L, rule, warmup, sample_steps, n_snapshots, rng, h, csd_edges):
    """Cluster-size histogram summed over `n_snapshots` static snapshots.

    Returns (csd_counts, snap_stats); see `_add_cluster_snapshot`.
    """
    stride = L + 2
    offsets = neighbor_offsets(L)
    ws = uniform_workspace(L, rng)
    csd_counts = np.zeros(len(csd_edges) - 1, dtype=np.float64)
    snap_stats = np.zeros(8, dtype=np.float64)
    snap_steps = _snapshot_steps(warmup, sample_steps, n_snapshots)
    n_snaps = len(snap_steps)
    next_snap = 0

    prime_direction_bits(ws)
    aval_id = 0
    for step in range(snap_steps[n_snaps - 1] + 1):
        if step > 0:                             # step 0: possible snapshot without warmup
            r0 = rand_int(rng, L) + 1
            c0 = rand_int(rng, L) + 1
            u0 = r0 * stride + c0
            if h[u0] < 3:
                h[u0] += 1
            else:
                av = relax(rule, ws, h, offsets, u0)
                aval_id += 1
                _stamp_clusters(ws, h, av.area, aval_id)
        while next_snap < n_snaps and step == snap_steps[next_snap]:
            _add_cluster_snapshot(ws, L, csd_edges, csd_counts, snap_stats)
            next_snap += 1
    return csd_counts, snap_stats


# ---------------------------------------------------------------------------
# Ensemble 3: stopping-rim nulls, trigger conditioning, interventions
# ---------------------------------------------------------------------------

RimHist = namedtuple("RimHist", ["h", "hn3", "hsnn", "hh5"])   # last axis: [C, S_0]


@njit(cache=True)
def _make_rim_hist():
    """Empty histograms over h alone and h with n_3, the neighbor sum or the 5 x 5 sum."""
    return RimHist(
        np.zeros((4, 2), dtype=np.float64),
        np.zeros((4, 5, 2), dtype=np.float64),
        np.zeros((4, 13, 2), dtype=np.float64),
        np.zeros((4, N_H5_BINS, 2), dtype=np.float64),
    )


@njit(cache=True)
def _add_rim(hist, hu, n3, snn, h5_bin, in_s0):
    """Count one site of height `hu` in all four histograms."""
    hist.h[hu, in_s0] += 1.0
    hist.hn3[hu, n3, in_s0] += 1.0
    hist.hsnn[hu, snn, in_s0] += 1.0
    hist.hh5[hu, h5_bin, in_s0] += 1.0


@njit(cache=True)
def _add_trigger(row, qgt1, fA):
    """Count one trigger in row = [n, n(q > 1), sum A, n(q = 1), sum A(q = 1), sum A(q > 1)]."""
    row[0] += 1.0
    row[2] += fA
    if qgt1:
        row[1] += 1.0
        row[5] += fA
    else:
        row[3] += 1.0
        row[4] += fA


@njit(cache=True)
def run_rim_nulls(L, rule, warmup, steps, probe_snaps, probes_per_snap, max_burn_checks,
                  rng, h):
    """Local environment of drop sites, stopping rims and triggers, split by S_0 membership.

    Histograms are filled for every core drop (`base`) and for untoppled core rim sites of
    avalanches with A >= 0.01 N (`rimt`), before the avalanche.
    Trigger categories: 0 = S_0, 1 = cluster < 0.01 N, 2 = cluster >= 0.01 N.
    `probe_snaps` > 0 adds the paired S_0 height interventions (BTW only).

    Returns (base, rimt, trig_n3, trig_h5, interv_area, interv_diag).  trig_n3[category, n_3]
    and trig_h5[category, H5 bin] have the columns of `_add_trigger`; the last two arrays are
    described in `_run_interventions`.
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    ws = uniform_workspace(L, rng)
    burned = np.zeros(stride * stride, dtype=np.uint8)
    deg = np.zeros(stride * stride, dtype=np.int32)

    base, rimt = _make_rim_hist(), _make_rim_hist()
    trig_n3 = np.zeros((3, 5, 6), dtype=np.float64)              # columns: see _add_trigger
    trig_h5 = np.zeros((3, N_H5_BINS, 6), dtype=np.float64)
    interv_area = np.zeros((N_INTERV, 3), dtype=np.float64)
    interv_diag = np.zeros((N_INTERV, 3), dtype=np.float64)

    snap_steps = np.empty(probe_snaps, dtype=np.int64)
    if probe_snaps == 1:
        snap_steps[0] = warmup + steps // 2
    else:
        for k in range(probe_snaps):
            snap_steps[k] = warmup + 1 + (k * max(0, steps - 1)) // (probe_snaps - 1)
    next_snap = 0

    prime_direction_bits(ws)
    aval_id = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        h0 = h[u0]
        rec = step > warmup and lo <= r0 <= hi and lo <= c0 <= hi

        n3, h5_bin, cat = 0, 0, 0
        if rec:
            in_s0 = 1 if ws.label[u0] == 0 else 0
            n3, snn = _nn_profile(ws, h, stride, u0, -1)
            h5_bin = min(_box5_sum(ws, h, L, u0, -1) // 3, N_H5_BINS - 1)
            _add_rim(base, h0, n3, snn, h5_bin, in_s0)
            if h0 == 3 and in_s0 == 0:
                cat = 2 if _host_size_capped(ws, stride, u0, tail_cut) >= tail_cut else 1

        if h0 < 3:
            h[u0] = h0 + 1
        else:
            av = relax(rule, ws, h, offsets, u0)
            stamp = ws.stamp[0]

            if rec:
                fA = float(av.area)
                qgt1 = av.q > 1
                _add_trigger(trig_n3[cat, n3], qgt1, fA)
                _add_trigger(trig_h5[cat, h5_bin], qgt1, fA)

                if av.area >= tail_cut:
                    for i in range(av.n_seen):
                        u = ws.seen_list[i]
                        if ws.topp[u] == stamp or ws.h_pre[u] > 2:
                            continue
                        r = u // stride
                        c = u - r * stride
                        if r < lo or r > hi or c < lo or c > hi:
                            continue
                        in_s0 = 1 if ws.lab_pre[u] == 0 else 0
                        n3_u, snn = _nn_profile(ws, h, stride, u, stamp)
                        b5 = min(_box5_sum(ws, h, L, u, stamp) // 3, N_H5_BINS - 1)
                        _add_rim(rimt, ws.h_pre[u], n3_u, snn, b5, in_s0)

            aval_id += 1
            _stamp_clusters(ws, h, av.area, aval_id)

        if next_snap < probe_snaps and step == snap_steps[next_snap]:
            _run_interventions(L, h, ws, probes_per_snap, max_burn_checks, rng,
                               burned, deg, interv_area, interv_diag)
            next_snap += 1

    return base, rimt, trig_n3, trig_h5, interv_area, interv_diag


@njit(cache=True)
def _add_distance(row, qgt1, fA):
    """Count one trigger in row = [n, n(q > 1), sum A, sum A(q = 1)]."""
    row[0] += 1.0
    row[2] += fA
    if qgt1:
        row[1] += 1.0
    else:
        row[3] += fA


@njit(cache=True)
def run_distance(L, warmup, steps, rng, h):
    """BTW trigger statistics by distance to S_0 and n_3.

    Returns trig_dist[distance bin, n_3] with the columns of `_add_distance`.
    """
    stride = L + 2
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    ws = uniform_workspace(L, rng)
    trig_dist = np.zeros((N_DIST_BINS, 5, 4), dtype=np.float64)
    aval_id = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        if h[u0] < 3:
            h[u0] += 1
            continue
        rec = step > warmup and lo <= r0 <= hi and lo <= c0 <= hi
        n3, d_bin = 0, 0
        if rec:
            n3, _ = _nn_profile(ws, h, stride, u0, -1)
            d_bin = _dist_to_s0_bin(r0, c0, L, ws.label)
        av = relax(BTW, ws, h, offsets, u0)
        if rec:
            _add_distance(trig_dist[d_bin, n3], av.q > 1, float(av.area))
        aval_id += 1
        _stamp_clusters(ws, h, av.area, aval_id)
    return trig_dist


# --- Paired S_0 height interventions ----------------------------------------

@njit(cache=True)
def _swap(h, u, v):
    tmp = h[u]
    h[u] = h[v]
    h[v] = tmp


@njit(cache=True)
def _permute_heights(h, sites, rng):
    """Fisher-Yates permutation of the heights on `sites`."""
    for i in range(len(sites) - 1, 0, -1):
        _swap(h, sites[i], sites[rand_int(rng, i + 1)])


@njit(cache=True)
def _exchange_heights(h, sites_a, sites_b, rng):
    """Exchange heights between min(|A|, |B|) random sites of A and as many of B."""
    a = sites_a.copy()
    b = sites_b.copy()
    for i in range(min(len(a), len(b))):
        _swap(a, i, i + rand_int(rng, len(a) - i))
        _swap(b, i, i + rand_int(rng, len(b) - i))
        _swap(h, a[i], b[i])


@njit(cache=True)
def _locally_forbidden(h, interior, stride, u):
    """Quick rejection: u in an adjacent (0, 0) pair or in a 2 x 2 block with all h <= 1."""
    if h[u] == 0:
        for v in (u - stride, u + stride, u - 1, u + 1):
            if interior[v] == 1 and h[v] == 0:
                return True
    if h[u] <= 1:
        for dr in (-stride, stride):
            for dc in (-1, 1):
                if (
                    interior[u + dr] == 1 and interior[u + dc] == 1 and interior[u + dr + dc] == 1
                    and h[u + dr] <= 1 and h[u + dc] <= 1 and h[u + dr + dc] <= 1
                ):
                    return True
    return False


@njit(cache=True)
def _recurrent_swaps(L, h, ws, sites_a, sites_b, target, max_burn_checks, rng, burned, deg):
    """Swap random heights between `sites_a` and `sites_b`, keeping the state recurrent.

    Swaps are applied in batches.  A batch that fails the burning test is reverted and the
    batch size halved; after a success it is doubled.  Stops after `target` accepted swaps
    or `max_burn_checks` tests.
    """
    stride = L + 2
    batch_max = min(16 if L <= 128 else (32 if L <= 256 else 64), max(1, target))
    batch = batch_max
    buf_u = np.empty(batch_max, dtype=np.int32)
    buf_v = np.empty(batch_max, dtype=np.int32)
    accepted = 0
    checks = 0
    while accepted < target and checks < max_burn_checks:
        want = min(batch, target - accepted)
        n = 0
        tries = 0
        while n < want and tries < batch_max * 10:
            tries += 1
            u = sites_a[rand_int(rng, len(sites_a))]
            v = sites_b[rand_int(rng, len(sites_b))]
            if u == v or h[u] == h[v]:
                continue
            _swap(h, u, v)
            if _locally_forbidden(h, ws.interior, stride, u) or _locally_forbidden(h, ws.interior, stride, v):
                _swap(h, u, v)
                continue
            buf_u[n] = u
            buf_v[n] = v
            n += 1
        if n == 0:
            break
        checks += 1
        if is_recurrent(L, h, ws.interior, burned, deg, ws.bfs):
            accepted += n
            batch = min(batch_max, batch * 2)
        else:
            for i in range(n - 1, -1, -1):
                _swap(h, buf_u[i], buf_v[i])
            batch = max(1, batch // 2)


@njit(cache=True)
def _probe(L, h, ws, u0):
    """Area of an avalanche launched at u0; `h` and the cluster field are restored."""
    av = relax(BTW, ws, h, neighbor_offsets(L), u0)
    for i in range(av.n_seen):
        u = ws.seen_list[i]
        h[u] = ws.h_pre[u]
        ws.label[u] = ws.lab_pre[u]
    return av.area


@njit(cache=True)
def _changed_fraction(h_old, h_new, sites):
    """Fraction of `sites` whose height differs between the two states."""
    n_changed = 0
    for u in sites:
        if h_old[u] != h_new[u]:
            n_changed += 1
    return float(n_changed) / float(len(sites))


@njit(cache=True)
def _run_interventions(L, h, ws, probes_per_snap, max_burn_checks, rng,
                       burned, deg, areas, diag):
    """Launch probe avalanches from the same triggers on the current and six modified states.

    Modifications (INTERV_NAMES[1:]): permute heights within S_0; the same on a cyclically
    shifted S_0 mask; both again with burning-tested swaps; exchange heights between S_0 and
    C, without and with burning tests.  Triggers are core cluster sites with h = 3; a probe
    is skipped where the modification changed the trigger height.

    The article does not use these probes.  They stay because they draw random numbers: without
    them the BTW runs up to L = 512 would take another course.

    areas[m]: probes, sum A, sum A of the paired control probes
    diag[m]: snapshots, #recurrent, sum of changed fractions
    """
    stride = L + 2
    lo, hi = core_bounds(L)
    label = ws.label
    n_s0, n_c, n_cand = 0, 0, 0
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u = r * stride + c
            if label[u] == 0:
                n_s0 += 1
            else:
                n_c += 1
                if lo <= r <= hi and lo <= c <= hi and h[u] == 3:
                    n_cand += 1
    if n_s0 < 2 or n_c < 2 or n_cand == 0:
        return

    shift_r = L // 4 + rand_int(rng, max(1, L // 2))
    shift_c = L // 4 + rand_int(rng, max(1, L // 2))
    s0_sites = np.empty(n_s0, dtype=np.int32)
    shifted = np.empty(n_s0, dtype=np.int32)
    c_sites = np.empty(n_c, dtype=np.int32)
    cand = np.empty(n_cand, dtype=np.int32)
    i_s0, i_c, i_cand = 0, 0, 0
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u = r * stride + c
            if label[u] == 0:
                s0_sites[i_s0] = u
                shifted[i_s0] = ((r - 1 + shift_r) % L + 1) * stride + (c - 1 + shift_c) % L + 1
                i_s0 += 1
            else:
                c_sites[i_c] = u
                i_c += 1
                if lo <= r <= hi and lo <= c <= hi and h[u] == 3:
                    cand[i_cand] = u
                    i_cand += 1

    n_p = min(probes_per_snap, n_cand)
    for i in range(n_p):
        _swap(cand, i, i + rand_int(rng, n_cand - i))
    ctrl = np.empty(n_p, dtype=np.float64)

    for m in range(N_INTERV):
        hm = h.copy()
        sites = shifted if m in (2, 4) else s0_sites
        if m == 0:
            pass
        elif m <= 2:
            _permute_heights(hm, sites, rng)
        elif m <= 4:
            _recurrent_swaps(L, hm, ws, sites, sites, min(2 * n_s0, 100_000),
                             max_burn_checks, rng, burned, deg)
        elif m == 5:
            _exchange_heights(hm, s0_sites, c_sites, rng)
        else:
            _recurrent_swaps(L, hm, ws, s0_sites, c_sites, min(n_s0, n_c, 50_000),
                             max_burn_checks, rng, burned, deg)
        # Control and tested swaps are counted as recurrent; the rest is checked.
        recurrent = True
        if m in (1, 2, 5):
            recurrent = is_recurrent(L, hm, ws.interior, burned, deg, ws.bfs)

        diag[m, 0] += 1.0
        diag[m, 1] += 1.0 if recurrent else 0.0
        diag[m, 2] += _changed_fraction(h, hm, sites)

        for i in range(n_p):
            u0 = cand[i]
            if hm[u0] != 3:
                continue
            area = float(_probe(L, hm, ws, u0))
            if m == 0:
                ctrl[i] = area
            areas[m, 0] += 1.0
            areas[m, 1] += area
            areas[m, 2] += ctrl[i]


# ---------------------------------------------------------------------------
# Ensemble 4: first-wave decomposition
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_first_wave(L, warmup, steps, rng, h):
    """BTW avalanches and their first wave by host-cluster size, distance to S_0 and n_3.

    joint[size, distance, n_3]: n, n(q > 1), sum A, sum A(q = 1), sum A(q > 1), sum W1,
      sum W1(q > 1).  Size classes: S_0 and clusters split at 0.001, 0.01 and
      0.04 of the lattice.
    audit: drops, triggers, #first waves with a repeated toppling (must be 0), then
      (drops, sum h) for both halves of the run.
    Returns (audit, joint).
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    cut_1 = max(2, N // 1000)
    cut_2 = max(cut_1 + 1, N // 100)
    cut_3 = max(cut_2 + 1, (4 * N) // 100)
    ws = uniform_workspace(L, rng)
    joint = np.zeros((5, N_DIST_BINS, 5, 7), dtype=np.float64)
    audit = np.zeros(7, dtype=np.float64)

    aval_id = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        h0 = h[u0]
        rec = step > warmup and lo <= r0 <= hi and lo <= c0 <= hi
        if rec:
            audit[0] += 1.0
            half = 3 if step - warmup <= steps // 2 else 5
            audit[half] += 1.0
            audit[half + 1] += float(h0)
        if h0 < 3:
            h[u0] = h0 + 1
            continue

        if rec:
            n3, _ = _nn_profile(ws, h, stride, u0, -1)
            d_bin = _dist_to_s0_bin(r0, c0, L, ws.label)
            size_cat = 0
            if ws.label[u0] != 0:
                size = _host_size_capped(ws, stride, u0, cut_3)
                size_cat = 1 + (size >= cut_1) + (size >= cut_2) + (size >= cut_3)

            av, w1_area, w1_S = relax_btw_first_wave(ws, h, offsets, u0)

            fA, fW = float(av.area), float(w1_area)
            audit[1] += 1.0
            if w1_S != w1_area:
                audit[2] += 1.0
            cell = joint[size_cat, d_bin, n3]
            cell[0] += 1.0
            cell[2] += fA
            cell[5] += fW
            if av.q > 1:
                cell[1] += 1.0
                cell[4] += fA
                cell[6] += fW
            else:
                cell[3] += fA
        else:
            av = relax(BTW, ws, h, offsets, u0)

        aval_id += 1
        _stamp_clusters(ws, h, av.area, aval_id)
    return audit, joint


# ---------------------------------------------------------------------------
# Ensemble 5: KMS quenched toppling matrices
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_kms(L, m_max, warmup, steps, n_snapshots, rng, w, H, h, coarse_edges, csd_edges):
    """Scaling, static clusters, rim nulls and trigger conditioning for the KMS models.

    scalars: 0 drops, 1 triggers, 2 sum S, 3 sum A, 4 sum q, 5 sum max_nu, 6 #(max_nu > q),
      7 #(A >= 2), 8 #(A >= 2, max_nu > q), 9 #(A >= 100), 10 #(A >= 100, max_nu > q),
      11 sum max_nu/q (A >= 100), 12 #(A >= 0.01 N), 13-14 (#, sum A) for q = 1,
      15-16 the same for q > 1, 17 sum A^2, 18 sum S^2, 19-20 (drops, sum h/H) in the first
      half, 21-22 second half, 23-24 (drops, sum h/H) on clusters, 25-26 on S_0,
      27 fraction of balanced bulk sites.
    base, rimt: histograms over (slack H - h, n_crit) of core drops and of core rim sites of
      avalanches with A >= 0.01 N.
    trig_nc[category, n_crit]: columns of `_add_trigger`, categories as in `run_rim_nulls`.
    Returns (scalars, coarse_a, csd_counts, snap_stats, base, rimt, trig_nc).
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    H_max = 4 * m_max
    ws = make_workspace(L, rng, w, H)

    scalars = np.zeros(28, dtype=np.float64)
    n_balanced = 0
    for r in range(2, L):
        for c in range(2, L):
            u = r * stride + c
            # balanced: the neighbors send u as many grains as u itself releases
            if w[u - stride, 1] + w[u + stride, 0] + w[u - 1, 3] + w[u + 1, 2] == H[u]:
                n_balanced += 1
    scalars[27] = float(n_balanced) / float(max((L - 2) * (L - 2), 1))

    coarse_a = np.zeros((len(coarse_edges) - 1, 3), dtype=np.float64)   # n, A, S
    csd_counts = np.zeros(len(csd_edges) - 1, dtype=np.float64)
    snap_stats = np.zeros(8, dtype=np.float64)
    base = np.zeros((H_max + 1, 5, 2), dtype=np.float64)
    rimt = np.zeros((H_max + 1, 5, 2), dtype=np.float64)
    trig_nc = np.zeros((3, 5, 6), dtype=np.float64)

    snap_steps = _snapshot_steps(warmup, steps, n_snapshots)
    next_snap = 0
    aval_id = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        h0 = h[u0]
        H0 = H[u0]
        rec = step > warmup and lo <= r0 <= hi and lo <= c0 <= hi
        nc, cat = 0, 0
        if rec:
            rel_h = float(h0) / float(H0)
            in_s0 = 1 if ws.label[u0] == 0 else 0
            scalars[0] += 1.0
            half = 19 if step - warmup <= steps // 2 else 21
            scalars[half] += 1.0
            scalars[half + 1] += rel_h
            scalars[23 + 2 * in_s0] += 1.0
            scalars[24 + 2 * in_s0] += rel_h
            nc = _n_crit(ws, h, offsets, u0, w, H, -1)
            base[H0 - h0, nc, in_s0] += 1.0
            if h0 + 1 >= H0 and in_s0 == 0:
                cat = 2 if _host_size_capped(ws, stride, u0, tail_cut) >= tail_cut else 1

        if h0 + 1 < H0:
            h[u0] = h0 + 1
        else:
            av = relax(KMS, ws, h, offsets, u0)
            stamp = ws.stamp[0]
            if rec:
                fA, fS, fq, fM = float(av.area), float(av.S), float(av.q), float(av.max_nu)
                exceeds = av.max_nu > av.q
                is_100 = av.area >= 100
                is_tail = av.area >= tail_cut
                scalars[1] += 1.0
                scalars[2] += fS
                scalars[3] += fA
                scalars[4] += fq
                scalars[5] += fM
                scalars[17] += fA * fA
                scalars[18] += fS * fS
                if exceeds:
                    scalars[6] += 1.0
                if av.area >= 2:
                    scalars[7] += 1.0
                    if exceeds:
                        scalars[8] += 1.0
                if is_100:
                    scalars[9] += 1.0
                    if exceeds:
                        scalars[10] += 1.0
                    scalars[11] += fM / fq
                if is_tail:
                    scalars[12] += 1.0
                k = 13 if av.q == 1 else 15
                scalars[k] += 1.0
                scalars[k + 1] += fA
                _add_trigger(trig_nc[cat, nc], av.q > 1, fA)

                b = find_bin(av.area, coarse_edges)
                coarse_a[b, 0] += 1.0
                coarse_a[b, 1] += fA
                coarse_a[b, 2] += fS

                if is_tail:
                    for i in range(av.n_seen):
                        u = ws.seen_list[i]
                        if ws.topp[u] == stamp:
                            continue
                        r = u // stride
                        c = u - r * stride
                        if r < lo or r > hi or c < lo or c > hi:
                            continue
                        in_s0 = 1 if ws.lab_pre[u] == 0 else 0
                        nc_u = _n_crit(ws, h, offsets, u, w, H, stamp)
                        rimt[H[u] - ws.h_pre[u], nc_u, in_s0] += 1.0

            aval_id += 1
            _stamp_clusters(ws, h, av.area, aval_id)

        while next_snap < len(snap_steps) and step == snap_steps[next_snap]:
            _add_cluster_snapshot(ws, L, csd_edges, csd_counts, snap_stats)
            next_snap += 1

    return scalars, coarse_a, csd_counts, snap_stats, base, rimt, trig_nc


# ---------------------------------------------------------------------------
# Ensemble 6: persistent mosaic with explicit cluster ids
# ---------------------------------------------------------------------------

Mosaic = namedtuple("Mosaic", [
    "size",         # size of each cluster id
    "free",         # stack of unused ids
    "n_free",       # [stack height]
    "state",        # per id: 0 untouched, 1 lost sites, 2 must be re-segmented
    "lost",         # per id: number of sites lost
    "last",         # per id: last lost site
    "hit",          # ids touched by the current avalanche
    "critical",     # per site: 1 if in C_t and not yet assigned to a cluster
])


@njit(cache=True)
def make_mosaic(L):
    """Empty mosaic: every id is unused and every site belongs to S_0."""
    N = L * L
    free = np.empty(N, dtype=np.int32)
    for i in range(N):
        free[i] = N - i
    n_free = np.empty(1, dtype=np.int64)
    n_free[0] = N
    return Mosaic(
        np.zeros(N + 1, dtype=np.int32),
        free,
        n_free,
        np.zeros(N + 1, dtype=np.uint8),
        np.zeros(N + 1, dtype=np.int32),
        np.zeros(N + 1, dtype=np.int32),
        np.empty(N + 1, dtype=np.int32),
        np.zeros((L + 2) * (L + 2), dtype=np.uint8),
    )


@njit(cache=True)
def _removal_keeps_connected(cid, stride, u, i):
    """Whether cluster `i` certainly stays connected after losing site u.

    True if its members among the four neighbors of u are linked within the ring of eight
    surrounding sites.  False means only that a longer path would have to be checked.
    """
    ring = (u - stride, u - stride + 1, u + 1, u + stride + 1, u + stride, u + stride - 1, u - 1, u - stride - 1)
    n_nn = 0
    n_groups = 0       # runs of consecutive ring members containing a nearest neighbor
    n_members = 0
    for k in range(8):
        if cid[ring[k]] == i:
            n_members += 1
            if k % 2 == 0:
                n_nn += 1
    if n_nn <= 1 or n_members == 8:
        return True
    for k in range(8):
        if cid[ring[k]] == i and cid[ring[(k - 1) & 7]] != i:     # start of a run
            j = k
            while cid[ring[j]] == i:
                if j % 2 == 0:
                    n_groups += 1
                    break
                j = (j + 1) & 7
    return n_groups == 1


@njit(cache=True)
def _update_mosaic(ws, mos, h, offsets, n_seen):
    """Apply one avalanche to the mosaic in O(sites touched + clusters re-segmented).

    `ws.label` holds cluster ids and has already been cleared on touched sites, with old ids
    in `ws.lab_pre`.  Clusters that lost sites are re-segmented into connected fragments,
    then the critical set C_t is added as new clusters.
    """
    cid = ws.label
    stride = offsets[1]
    stamp = ws.stamp[0]
    n_free = mos.n_free[0]
    n_hit = 0
    for k in range(n_seen):
        u = ws.seen_list[k]
        if ws.topp[u] == stamp and h[u] == ws.h_pre[u]:
            mos.critical[u] = 1
        i = ws.lab_pre[u]
        if i > 0:
            if mos.state[i] == 0:
                mos.state[i] = 1
                mos.lost[i] = 0
                mos.hit[n_hit] = i
                n_hit += 1
            mos.lost[i] += 1
            mos.last[i] = u

    for k in range(n_hit):
        i = mos.hit[k]
        remaining = mos.size[i] - mos.lost[i]
        if remaining == 0:
            mos.size[i] = 0
            mos.free[n_free] = i
            n_free += 1
        elif mos.lost[i] == 1 and _removal_keeps_connected(cid, stride, mos.last[i], i):
            mos.size[i] = remaining
        else:
            mos.state[i] = 2

    # Every fragment of a re-segmented cluster borders a touched site.
    for k in range(n_seen):
        for d in range(4):
            v = ws.seen_list[k] + offsets[d]
            old = cid[v]
            if old > 0 and mos.state[old] == 2:
                n_free -= 1
                new = mos.free[n_free]
                cid[v] = new
                ws.bfs[0] = v
                head, tail = 0, 1
                while head < tail:
                    u = ws.bfs[head]
                    head += 1
                    for dd in range(4):
                        x = u + offsets[dd]
                        if cid[x] == old:
                            cid[x] = new
                            ws.bfs[tail] = x
                            tail += 1
                mos.size[new] = tail

    for k in range(n_hit):
        i = mos.hit[k]
        if mos.state[i] == 2:
            mos.size[i] = 0
            mos.free[n_free] = i
            n_free += 1

    for k in range(n_seen):
        v = ws.seen_list[k]
        if mos.critical[v] == 0:
            continue
        n_free -= 1
        new = mos.free[n_free]
        mos.critical[v] = 0
        cid[v] = new
        ws.bfs[0] = v
        head, tail = 0, 1
        while head < tail:
            u = ws.bfs[head]
            head += 1
            for dd in range(4):
                x = u + offsets[dd]
                if mos.critical[x] == 1:
                    mos.critical[x] = 0
                    cid[x] = new
                    ws.bfs[tail] = x
                    tail += 1
        mos.size[new] = tail

    for k in range(n_hit):
        mos.state[mos.hit[k]] = 0
    mos.n_free[0] = n_free


@njit(cache=True)
def run_mosaic(L, rule, warmup, steps, n_blocks, rng, h):
    """Rim and host-cluster statistics in `n_blocks` consecutive blocks.

    Returns (drop_hs, rimt_hs, host_stats).
    drop_hs, rimt_hs[block, h, in S_0]: core drops, and core rim sites of avalanches with
      A >= 0.01 N.
    host_stats[block]: (drops, sum h) on S_0, the same on clusters, then for avalanches with
      A >= 0.01 N from clusters C with |C| >= 0.01 N their number and the sum of |A n C|/|C|.
    Requires `rng.seed_numba` (drop sites use Numba's generator); `rng` supplies the Manna
    directions.
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    ws = uniform_workspace(L, rng)
    mos = make_mosaic(L)

    host_stats = np.zeros((n_blocks, 6), dtype=np.float64)
    drop_hs = np.zeros((n_blocks, 4, 2), dtype=np.float64)       # core drops by (h, in S_0)
    rimt_hs = np.zeros((n_blocks, 4, 2), dtype=np.float64)       # core rim sites, A >= 0.01 N

    for step in range(warmup + steps):
        r0 = np.random.randint(1, L + 1)
        c0 = np.random.randint(1, L + 1)
        u0 = r0 * stride + c0
        h0 = h[u0]
        host = ws.label[u0]
        s_host = mos.size[host] if host > 0 else 0
        rec = step >= warmup and lo <= r0 <= hi and lo <= c0 <= hi
        b = min(((step - warmup) * n_blocks) // steps, n_blocks - 1) if rec else 0
        if rec:
            in_s0 = 1 if host == 0 else 0
            drop_hs[b, h0, in_s0] += 1.0
            host_stats[b, 2 - 2 * in_s0] += 1.0
            host_stats[b, 3 - 2 * in_s0] += float(h0)

        if h0 < 3:
            h[u0] = h0 + 1
            continue
        av = relax(rule, ws, h, offsets, u0)
        stamp = ws.stamp[0]

        if rec and av.area >= tail_cut:
            overlap = 0
            for i in range(av.n_seen):
                u = ws.seen_list[i]
                lab = ws.lab_pre[u]
                if ws.topp[u] == stamp:
                    if host > 0 and lab == host:
                        overlap += 1
                    continue
                r = u // stride
                c = u - r * stride
                if lo <= r <= hi and lo <= c <= hi:
                    rimt_hs[b, ws.h_pre[u], 1 if lab == 0 else 0] += 1.0
            if s_host >= tail_cut:
                host_stats[b, 4] += 1.0
                host_stats[b, 5] += float(overlap) / float(s_host)

        _update_mosaic(ws, mos, h, offsets, av.n_seen)

    return drop_hs, rimt_hs, host_stats


@njit(cache=True)
def capture_snapshot(L, rule, warmup, max_search, min_host, min_area, max_area, min_q, event_index, rng, h):
    """Capture the configuration just before a large core avalanche.

    The avalanche is the `event_index`-th after warmup with a host cluster of at least
    `min_host` sites, `min_area` <= A <= `max_area` and q >= `min_q`.
    Returns (meta, cid, size, h, nu, rim) with L x L maps and meta = [found, search steps,
    row, column, host id, host size, area, q, S, max_nu].  Same random streams as
    `run_mosaic`.
    """
    stride = L + 2
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    ws = uniform_workspace(L, rng)
    mos = make_mosaic(L)
    meta = np.zeros(10, dtype=np.int64)
    out_cid = np.zeros((L, L), dtype=np.int32)
    out_size = np.zeros((L, L), dtype=np.int32)
    out_h = np.zeros((L, L), dtype=np.int8)
    out_nu = np.zeros((L, L), dtype=np.int32)
    out_rim = np.zeros((L, L), dtype=np.uint8)

    n_match = 0
    for step in range(warmup + max_search):
        r0 = np.random.randint(1, L + 1)
        c0 = np.random.randint(1, L + 1)
        u0 = r0 * stride + c0
        if h[u0] < 3:
            h[u0] += 1
            continue
        host = ws.label[u0]
        s_host = mos.size[host] if host > 0 else 0
        av = relax(rule, ws, h, offsets, u0)
        if (
            step >= warmup and lo <= r0 <= hi and lo <= c0 <= hi
            and s_host >= min_host and min_area <= av.area <= max_area and av.q >= min_q
        ):
            n_match += 1
            if n_match == event_index:
                stamp = ws.stamp[0]
                for r in range(L):
                    for c in range(L):
                        u = (r + 1) * stride + c + 1
                        seen = ws.seen[u] == stamp
                        topp = ws.topp[u] == stamp
                        i = ws.lab_pre[u] if seen else ws.label[u]
                        out_cid[r, c] = i
                        out_size[r, c] = mos.size[i] if i > 0 else 0
                        out_h[r, c] = ws.h_pre[u] if seen else h[u]
                        out_nu[r, c] = ws.nu[u] if topp else 0
                        out_rim[r, c] = 1 if seen and not topp else 0
                meta[0] = 1
                meta[1] = step - warmup + 1
                meta[2] = r0 - 1
                meta[3] = c0 - 1
                meta[4] = host
                meta[5] = s_host
                meta[6] = av.area
                meta[7] = av.q
                meta[8] = av.S
                meta[9] = av.max_nu
                return meta, out_cid, out_size, out_h, out_nu, out_rim
        _update_mosaic(ws, mos, h, offsets, av.n_seen)

    meta[1] = max_search
    return meta, out_cid, out_size, out_h, out_nu, out_rim


# ---------------------------------------------------------------------------
# Auxiliary runs: unchanged heights and repeated topplings
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_mechanisms(L, rule, warmup, steps, n_snapshots, rng, h, ws, H, csd_edges):
    """Unchanged heights in avalanches, balance of cluster and most-toppled sites, merged clusters.

    Sites are classed by what they receive when all neighbors topple once, compared with
    what they release: 0 = less, 1 = the same, 2 = more.  Manna has no such classes; all its
    bulk sites are in class 1 on average.

    Returns (unchanged, top_site, cluster_sites, all_sites, csd_counts, csd_merged, snap_stats).
    unchanged: toppled sites, and those with unchanged height, of core-triggered avalanches.
    top_site[class]: core-triggered avalanches with A >= 100 by the class of the site with the
      most topplings (the first to topple among equals).
    cluster_sites, all_sites[class]: core sites in clusters and all core sites, summed over
      `n_snapshots` snapshots.
    csd_counts, csd_merged: cluster-size histograms of the same snapshots (whole lattice), with
      clusters as tracked, and with touching clusters of different avalanches merged.  These
      occur only in Manna, where a neighbor of an avalanche may receive no grain.
    snap_stats: see `_add_cluster_snapshot`, for the tracked clusters.
    """
    stride = L + 2
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    back = (1, 0, 3, 2)                          # opposite of each direction
    site_class = np.ones(stride * stride, dtype=np.int64)
    if rule == KMS:
        for r in range(1, L + 1):
            for c in range(1, L + 1):
                u = r * stride + c
                received = 0
                for d in range(4):
                    received += ws.w[u + offsets[d], back[d]]
                site_class[u] = 1 + (received > H[u]) - (received < H[u])

    unchanged = np.zeros(2, dtype=np.float64)
    top_site = np.zeros(3, dtype=np.float64)
    cluster_sites = np.zeros(3, dtype=np.float64)
    all_sites = np.zeros(3, dtype=np.float64)
    csd_counts = np.zeros(len(csd_edges) - 1, dtype=np.float64)
    csd_merged = np.zeros(len(csd_edges) - 1, dtype=np.float64)
    snap_stats = np.zeros(8, dtype=np.float64)
    snap_steps = _snapshot_steps(warmup, steps, n_snapshots)
    next_snap = 0
    aval_id = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        if h[u0] + 1 < H[u0]:
            h[u0] += 1
        else:
            av = relax(rule, ws, h, offsets, u0)
            aval_id += 1
            _stamp_clusters(ws, h, av.area, aval_id)
            if step > warmup and lo <= r0 <= hi and lo <= c0 <= hi:
                top = -1
                for i in range(av.area):
                    u = ws.topp_list[i]
                    unchanged[0] += 1.0
                    if h[u] == ws.h_pre[u]:
                        unchanged[1] += 1.0
                    if top < 0 and ws.nu[u] == av.max_nu:
                        top = u
                if av.area >= 100:
                    top_site[site_class[top]] += 1.0

        while next_snap < len(snap_steps) and step == snap_steps[next_snap]:
            for r in range(lo, hi + 1):
                for c in range(lo, hi + 1):
                    u = r * stride + c
                    all_sites[site_class[u]] += 1.0
                    if ws.label[u] > 0:
                        cluster_sites[site_class[u]] += 1.0
            _add_cluster_snapshot(ws, L, csd_edges, csd_counts, snap_stats)
            tracked = ws.label.copy()
            for u in range(len(tracked)):
                ws.label[u] = 1 if tracked[u] > 0 else 0
            _add_cluster_snapshot(ws, L, csd_edges, csd_merged, np.zeros(8, dtype=np.float64))
            for u in range(len(tracked)):
                ws.label[u] = tracked[u]
            next_snap += 1
    return unchanged, top_site, cluster_sites, all_sites, csd_counts, csd_merged, snap_stats


# ---------------------------------------------------------------------------
# Border runs: S_0 sites that lost or gained grains, lifetimes
# ---------------------------------------------------------------------------

@njit(cache=True)
def _box3_code(ws, h, stride, u, stamp):
    """Heights (0-3) of the 3 x 3 box around u as a base-4 number, u first, before avalanche `stamp`."""
    code = _height_before(ws, h, u, stamp)
    for dr in (-stride, 0, stride):
        for dc in (-1, 0, 1):
            if dr != 0 or dc != 0:
                code = 4 * code + _height_before(ws, h, u + dr + dc, stamp)
    return code


@njit(cache=True)
def run_borders(L, rule, warmup, steps, n_snapshots, rng, h, ws, H, age_edges):
    """Stopping rims, stopping of reached sites and ages by the last change of each site.

    Site types, set by the last avalanche that touched the site: 0 = cluster (toppled, height
    unchanged), 1 = S_0 that lost grains, 2 = S_0 that gained grains (which includes every
    untoppled rim site), 3 = not touched yet.  `ws` needs weights and thresholds for every
    rule (unit weights and H = 4 for BTW and Manna).  All sites are core sites; avalanches are
    core-triggered with A >= 0.01 N.

    Returns (base, rim, reached, base_box, rim_box, ages, tail).
    base[H - h, n_crit, type]: all sites, summed over `n_snapshots` snapshots.
    rim[H - h, n_crit, type]: untoppled rim sites.
    reached[H - h, type, 0 or 1]: touched sites other than the drop site that toppled (0) or
      stopped (1).
    base_box, rim_box[code, type]: the same as base and rim by the heights of the 3 x 3 box
      (see `_box3_code`); empty for the KMS models, whose heights are not limited to 0-3.
    ages[type, bin]: driving steps since the site was last touched, plus 1, at the snapshots.
    tail: number of avalanches.
    """
    stride = L + 2
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, L * L // 100)
    n_slack = 17
    n_box = 0 if rule == KMS else 4 ** 9
    site_type = np.full(stride * stride, 3, dtype=np.int8)
    touched = np.zeros(stride * stride, dtype=np.int64)
    base = np.zeros((n_slack, 5, 4), dtype=np.float64)
    rim = np.zeros((n_slack, 5, 4), dtype=np.float64)
    reached = np.zeros((n_slack, 4, 2), dtype=np.float64)
    base_box = np.zeros((n_box, 4), dtype=np.float64)
    rim_box = np.zeros((n_box, 4), dtype=np.float64)
    ages = np.zeros((4, len(age_edges) - 1), dtype=np.float64)
    tail = 0
    snap_steps = _snapshot_steps(warmup, steps, n_snapshots)
    next_snap = 0
    for step in range(1, warmup + steps + 1):
        r0 = rand_int(rng, L) + 1
        c0 = rand_int(rng, L) + 1
        u0 = r0 * stride + c0
        if h[u0] + 1 < H[u0]:
            h[u0] += 1
        else:
            av = relax(rule, ws, h, offsets, u0)
            stamp = ws.stamp[0]
            if step > warmup and av.area >= tail_cut and lo <= r0 <= hi and lo <= c0 <= hi:
                tail += 1
                for i in range(av.n_seen):
                    u = ws.seen_list[i]
                    r = u // stride
                    c = u - r * stride
                    if u == u0 or r < lo or r > hi or c < lo or c > hi:
                        continue
                    slack = H[u] - ws.h_pre[u]
                    if ws.topp[u] == stamp:
                        reached[slack, site_type[u], 0] += 1.0
                        continue
                    reached[slack, site_type[u], 1] += 1.0
                    rim[slack, _n_crit(ws, h, offsets, u, ws.w, H, stamp), site_type[u]] += 1.0
                    if n_box > 0:
                        rim_box[_box3_code(ws, h, stride, u, stamp), site_type[u]] += 1.0
            for i in range(av.n_seen):
                u = ws.seen_list[i]
                touched[u] = step
                if ws.topp[u] != stamp or h[u] > ws.h_pre[u]:
                    site_type[u] = 2
                else:
                    site_type[u] = 0 if h[u] == ws.h_pre[u] else 1

        while next_snap < len(snap_steps) and step == snap_steps[next_snap]:
            for r in range(lo, hi + 1):
                for c in range(lo, hi + 1):
                    u = r * stride + c
                    base[H[u] - h[u], _n_crit(ws, h, offsets, u, ws.w, H, -1), site_type[u]] += 1.0
                    if n_box > 0:
                        base_box[_box3_code(ws, h, stride, u, -1), site_type[u]] += 1.0
                    ages[site_type[u], find_bin(step - touched[u] + 1, age_edges)] += 1.0
            next_snap += 1
    return base, rim, reached, base_box, rim_box, ages, tail
