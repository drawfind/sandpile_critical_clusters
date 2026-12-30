"""Relaxation kernels, cluster tracking and the recording loops of all six ensembles.

Relaxation.  `relax` adds one grain and topples in FIFO order, emptying each site in bulk
(k = h // H topplings at once).  The single loop in `_drain` serves BTW, Manna and KMS.  It
stores the pre-avalanche height and cluster label of every site on first contact and clears
the label.

Critical clusters.  A site toppled by an avalanche whose height is unchanged afterwards
belongs to that avalanche's critical set C_t.  `ws.label` holds the cluster field; 0 marks
the unclustered scar set S_0.  Ensembles 1-5 write the avalanche number into it
(`_stamp_clusters`), so clusters are the connected components of equal label.  Ensemble 6
keeps explicit cluster ids and sizes instead (`_update_mosaic`).

Every kernel consumes random numbers in the order used for the archived data.
"""

import math
from collections import namedtuple

import numpy as np
from numba import njit

from .init import interior_mask, is_recurrent, neighbor_offsets
from .rng import next_word, rand_int, xoshiro256ss

BTW, MANNA, KMS = 0, 1, 2                        # toppling rules

N_H5_BINS = 25                                   # sum over 24 sites (0..72) in bins of 3
DIST_LABELS = ("0 (S0)", "1", "2", "3-4", "5-8", "9-16", ">16")
N_DIST_BINS = len(DIST_LABELS)
INTERV_NAMES = (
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

Avalanche = namedtuple("Avalanche", ["area", "S", "q", "max_nu", "n_seen"])


@njit(cache=True)
def make_workspace(L, rng, w, H):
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
    """Draw the first word of Manna directions.  Ensembles 1-3 do this for BTW as well,
    where the word is discarded, so it is part of their random sequence."""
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
    if ws.stamp[0] >= 2_000_000_000:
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
def _drain(rule, ws, h, offsets, u0, frozen, area, S, q, max_nu, n_seen):
    """Topple from the single queued site u0 until every site is stable.

    BTW sends k grains to each neighbor and KMS k * w[u, d].  Manna sends each of its 4k
    grains in a random direction given by two bits; unused bits stay in `ws.bits` for the
    next avalanche.  A site may topple more than once per visit (bulk update).

    frozen = 1 lets u0 topple only once: it keeps collecting grains but is not queued again.
    The other arguments continue the running totals of an avalanche.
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
        if rule == KMS:
            k = h[u] // H[u]
            h[u] -= k * H[u]
        else:
            k = h[u] >> 2
            h[u] &= 3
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
    """Add a grain at u0, which must be one below threshold, and relax the avalanche."""
    _start(ws, h, u0)
    # `_drain` is inlined, so a constant rule removes the branches of the other models.
    if rule == BTW:
        return _drain(BTW, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)
    if rule == MANNA:
        return _drain(MANNA, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)
    return _drain(KMS, ws, h, offsets, u0, False, 0, 0, 0, 0, 1)


@njit(cache=True)
def relax_btw_first_wave(ws, h, offsets, u0):
    """BTW avalanche split into its first wave and the rest.

    u0 topples once and stays frozen while everything else relaxes, which yields the first
    wave; if u0 is unstable afterwards the remainder is relaxed normally.  By the Abelian
    property the final state equals that of `relax`.
    Returns (avalanche, wave area, wave topplings).
    """
    stamp = _start(ws, h, u0)
    av = _drain(BTW, ws, h, offsets, u0, True, 0, 0, 0, 0, 1)
    w1_area = av.area
    w1_S = av.S
    if h[u0] >= 4:
        ws.fifo[0] = u0
        ws.queued[u0] = stamp
        av = _drain(BTW, ws, h, offsets, u0, False, av.area, av.S, av.q, av.max_nu, av.n_seen)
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
    dist = 17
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
    """Height of u before avalanche `stamp`; stamp = -1 returns the current height."""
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
def run_scaling(L, rule, warmup, steps, rng, h, coarse_edges, fine_a_edges, fine_s_edges):
    """Avalanche moments and binned area/size statistics for core-triggered avalanches.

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
    h_hist = np.zeros(4, dtype=np.int64)
    coarse_a = np.zeros((len(coarse_edges) - 1, 5), dtype=np.float64)   # n, A, S, max_nu, q
    fine_a = np.zeros((len(fine_a_edges) - 1, 4), dtype=np.float64)     # n, A, S, max_nu
    fine_s = np.zeros((len(fine_s_edges) - 1, 2), dtype=np.float64)     # n, S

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
            h_hist[h0] += 1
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
        coarse_a[b, 3] += fM
        coarse_a[b, 4] += fq
        b = find_bin(av.area, fine_a_edges)
        fine_a[b, 0] += 1.0
        fine_a[b, 1] += fA
        fine_a[b, 2] += fS
        fine_a[b, 3] += fM
        b = find_bin(av.S, fine_s_edges)
        fine_s[b, 0] += 1.0
        fine_s[b, 1] += fS

    return scalars, h_hist, coarse_a, fine_a, fine_s


# ---------------------------------------------------------------------------
# Ensemble 2: static cluster-size distribution
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_static_csd(L, rule, warmup, sample_steps, n_snapshots, rng, h, csd_edges):
    """Cluster-size histogram summed over `n_snapshots` static snapshots."""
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
    return RimHist(
        np.zeros((4, 2), dtype=np.float64),
        np.zeros((4, 5, 2), dtype=np.float64),
        np.zeros((4, 13, 2), dtype=np.float64),
        np.zeros((4, N_H5_BINS, 2), dtype=np.float64),
    )


@njit(cache=True)
def _add_rim(hist, hu, n3, snn, h5_bin, in_s0):
    hist.h[hu, in_s0] += 1.0
    hist.hn3[hu, n3, in_s0] += 1.0
    hist.hsnn[hu, snn, in_s0] += 1.0
    hist.hh5[hu, h5_bin, in_s0] += 1.0


@njit(cache=True)
def _add_trigger(row, qgt1, fA):
    """row: [n, n(q > 1), sum A, n(q = 1), sum A(q = 1), sum A(q > 1), ...]"""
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
                  exact_burning, rng, h):
    """Local environment of drop sites, stopping rims and triggers, split by S_0 membership.

    Histograms are filled for every core drop (`base`) and for untoppled core rim sites of
    avalanches with A >= 100 (`rim100`) and A >= 0.01 N (`rimt`), before the avalanche.
    Trigger categories: 0 = S_0, 1 = cluster < 0.01 N, 2 = cluster >= 0.01 N.
    `probe_snaps` > 0 adds the paired S_0 height interventions (BTW only).

    counts: drops, triggers, #(A >= 100), #(A >= 0.01 N), #large-cluster triggers,
            #large-cluster triggers with A >= 0.01 N
    halves: (drops, sum h) in the first and the second half of the run
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    ws = uniform_workspace(L, rng)
    burned = np.zeros(stride * stride, dtype=np.uint8)
    deg = np.zeros(stride * stride, dtype=np.int32)

    counts = np.zeros(6, dtype=np.int64)
    halves = np.zeros(4, dtype=np.float64)
    base, rim100, rimt = _make_rim_hist(), _make_rim_hist(), _make_rim_hist()
    trig_n3 = np.zeros((3, 5, 7), dtype=np.float64)              # _add_trigger + sum H5/24
    trig_h5 = np.zeros((3, N_H5_BINS, 6), dtype=np.float64)      # _add_trigger
    trig_dist = np.zeros((N_DIST_BINS, 5, 4), dtype=np.float64)  # n, n(q>1), sum A, sum A(q=1)
    interv_sums = np.zeros((N_INTERV, 12), dtype=np.float64)
    interv_diag = np.zeros((N_INTERV, 7), dtype=np.float64)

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

        n3, h5_sum, h5_bin, d_bin, cat = 0, 0, 0, 0, 0
        if rec:
            counts[0] += 1
            half = 0 if step - warmup <= steps // 2 else 2
            halves[half] += 1.0
            halves[half + 1] += float(h0)
            in_s0 = 1 if ws.label[u0] == 0 else 0
            n3, snn = _nn_profile(ws, h, stride, u0, -1)
            h5_sum = _box5_sum(ws, h, L, u0, -1)
            h5_bin = min(h5_sum // 3, N_H5_BINS - 1)
            _add_rim(base, h0, n3, snn, h5_bin, in_s0)
            if h0 == 3:
                d_bin = _dist_to_s0_bin(r0, c0, L, ws.label)
                if in_s0 == 0:
                    cat = 2 if _host_size_capped(ws, stride, u0, tail_cut) >= tail_cut else 1

        if h0 < 3:
            h[u0] = h0 + 1
        else:
            av = relax(rule, ws, h, offsets, u0)
            stamp = ws.stamp[0]

            if rec:
                fA = float(av.area)
                is_100 = av.area >= 100
                is_tail = av.area >= tail_cut
                counts[1] += 1
                counts[2] += is_100
                counts[3] += is_tail
                if cat == 2:
                    counts[4] += 1
                    counts[5] += is_tail

                qgt1 = av.q > 1
                _add_trigger(trig_n3[cat, n3], qgt1, fA)
                trig_n3[cat, n3, 6] += float(h5_sum) / 24.0
                _add_trigger(trig_h5[cat, h5_bin], qgt1, fA)
                _add_distance(trig_dist[d_bin, n3], qgt1, fA)

                if is_100 or is_tail:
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
                        if is_100:
                            _add_rim(rim100, ws.h_pre[u], n3_u, snn, b5, in_s0)
                        if is_tail:
                            _add_rim(rimt, ws.h_pre[u], n3_u, snn, b5, in_s0)

            aval_id += 1
            _stamp_clusters(ws, h, av.area, aval_id)

        if next_snap < probe_snaps and step == snap_steps[next_snap]:
            _run_interventions(L, h, ws, probes_per_snap, max_burn_checks, exact_burning, rng,
                               burned, deg, interv_sums, interv_diag)
            next_snap += 1

    return counts, halves, base, rim100, rimt, trig_n3, trig_h5, trig_dist, interv_sums, interv_diag


@njit(cache=True)
def _add_distance(row, qgt1, fA):
    row[0] += 1.0
    row[2] += fA
    if qgt1:
        row[1] += 1.0
    else:
        row[3] += fA


@njit(cache=True)
def run_distance(L, warmup, steps, rng, h):
    """BTW trigger statistics by (distance to S_0, n_3) only; much cheaper than
    `run_rim_nulls`.  Same layout as its `trig_dist`."""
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
def _recurrent_swaps(L, h, ws, sites_a, sites_b, target, max_burn_checks, exact_burning, rng, burned, deg):
    """Random height swaps between sites_a and sites_b, keeping only batches that pass the
    burning test.  Failed batches are reverted and the batch size is halved.  Returns the
    number of burning tests."""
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
        if is_recurrent(L, h, ws.interior, burned, deg, ws.bfs, exact_burning):
            accepted += n
            batch = min(batch_max, batch * 2)
        else:
            for i in range(n - 1, -1, -1):
                _swap(h, buf_u[i], buf_v[i])
            batch = max(1, batch // 2)
    return checks


@njit(cache=True)
def _probe(L, h, ws, u0):
    """Launch an avalanche at u0, measure it, and restore `h` and the cluster field.
    Returns (area, S, q, core rim sites on S_0, core rim sites)."""
    stride = L + 2
    lo, hi = core_bounds(L)
    av = relax(BTW, ws, h, neighbor_offsets(L), u0)
    stamp = ws.stamp[0]
    rim, rim_s0 = 0, 0
    for i in range(av.n_seen):
        u = ws.seen_list[i]
        if ws.topp[u] != stamp:
            r = u // stride
            c = u - r * stride
            if lo <= r <= hi and lo <= c <= hi:
                rim += 1
                if ws.lab_pre[u] == 0:
                    rim_s0 += 1
        h[u] = ws.h_pre[u]
        ws.label[u] = ws.lab_pre[u]
    return av.area, av.S, av.q, rim_s0, rim


@njit(cache=True)
def _mean_height(h, sites):
    total = 0.0
    for u in sites:
        total += float(h[u])
    return total / float(len(sites))


@njit(cache=True)
def _changed_and_corr(h_old, h_new, sites):
    """Fraction of `sites` with a new height, and the old/new height correlation."""
    m = float(len(sites))
    n_changed = 0
    sx, sy, sxx, syy, sxy = 0.0, 0.0, 0.0, 0.0, 0.0
    for u in sites:
        x = float(h_old[u])
        y = float(h_new[u])
        if x != y:
            n_changed += 1
        sx += x
        sy += y
        sxx += x * x
        syy += y * y
        sxy += x * y
    vx = sxx / m - (sx / m) * (sx / m)
    vy = syy / m - (sy / m) * (sy / m)
    corr = 1.0
    if vx > 1e-12 and vy > 1e-12:
        corr = (sxy / m - (sx / m) * (sy / m)) / math.sqrt(vx * vy)
    return float(n_changed) / m, corr


@njit(cache=True)
def _run_interventions(L, h, ws, probes_per_snap, max_burn_checks, exact_burning, rng,
                       burned, deg, sums, diag):
    """Launch identical-trigger probe avalanches on the current state and six modified copies.

    Modifications (INTERV_NAMES[1:]): permute heights within S_0; the same on a cyclically
    shifted S_0 mask; both again with burning-tested swaps; exchange heights between S_0 and
    C, without and with burning tests.  Triggers are core cluster sites with h = 3; a probe
    is skipped where the modification changed the trigger height.

    sums[m]: probes, sum A, S, q, #(q > 1), rim S_0, rim, then the paired control values of
             A, S, #(q > 1), rim S_0, rim
    diag[m]: snapshots, #recurrent, changed fraction, height correlation, <h>_S0, <h>_C,
             burning tests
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
    ctrl = np.empty((n_p, 5), dtype=np.float64)

    for m in range(N_INTERV):
        hm = h.copy()
        sites = shifted if m in (2, 4) else s0_sites
        checks = 1
        if m == 0:
            checks = 0
        elif m <= 2:
            _permute_heights(hm, sites, rng)
        elif m <= 4:
            checks = _recurrent_swaps(L, hm, ws, sites, sites, min(2 * n_s0, 100_000),
                                      max_burn_checks, exact_burning, rng, burned, deg)
        elif m == 5:
            _exchange_heights(hm, s0_sites, c_sites, rng)
        else:
            checks = _recurrent_swaps(L, hm, ws, s0_sites, c_sites, min(n_s0, n_c, 50_000),
                                      max_burn_checks, exact_burning, rng, burned, deg)
        # Control and tested swaps are counted as recurrent; the rest is checked.
        recurrent = True
        if m in (1, 2, 5):
            recurrent = is_recurrent(L, hm, ws.interior, burned, deg, ws.bfs, exact_burning)

        changed, corr = 0.0, 1.0
        if m > 0:
            changed, corr = _changed_and_corr(h, hm, sites)
        diag[m, 0] += 1.0
        diag[m, 1] += 1.0 if recurrent else 0.0
        diag[m, 2] += changed
        diag[m, 3] += corr
        diag[m, 4] += _mean_height(hm, s0_sites)
        diag[m, 5] += _mean_height(hm, c_sites)
        diag[m, 6] += float(checks)

        for i in range(n_p):
            u0 = cand[i]
            if hm[u0] != 3:
                continue
            area, S, q, rim_s0, rim = _probe(L, hm, ws, u0)
            qgt1 = 1.0 if q > 1 else 0.0
            if m == 0:
                ctrl[i, 0] = float(area)
                ctrl[i, 1] = float(S)
                ctrl[i, 2] = qgt1
                ctrl[i, 3] = float(rim_s0)
                ctrl[i, 4] = float(rim)
            sums[m, 0] += 1.0
            sums[m, 1] += float(area)
            sums[m, 2] += float(S)
            sums[m, 3] += float(q)
            sums[m, 4] += qgt1
            sums[m, 5] += float(rim_s0)
            sums[m, 6] += float(rim)
            for k in range(5):
                sums[m, 7 + k] += ctrl[i, k]


# ---------------------------------------------------------------------------
# Ensemble 4: first-wave decomposition
# ---------------------------------------------------------------------------

@njit(cache=True)
def run_first_wave(L, warmup, steps, rng, h, w1_edges):
    """BTW avalanches and their first wave by host-cluster size, distance to S_0 and n_3.

    joint[size, distance, n_3]: n, n(q > 1), sum A, sum A(q = 1), sum A(q > 1), sum W1,
      sum W1(q > 1), sum S, sum q.  Size classes: S_0 and clusters split at 0.001, 0.01 and
      0.04 of the lattice.
    w1_hist[category, {all, q = 1, q > 1}] and w1_hist_n3[category, n_3]: histograms of |W1|
      for categories S_0, cluster < 0.01 N, cluster >= 0.01 N.
    audit: drops, triggers, #waves with a repeated toppling (must be 0), then (drops, sum h)
      for both halves of the run.
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    cut_1 = max(2, N // 1000)
    cut_2 = max(cut_1 + 1, N // 100)
    cut_3 = max(cut_2 + 1, (4 * N) // 100)
    ws = uniform_workspace(L, rng)
    n_bins = len(w1_edges) - 1
    joint = np.zeros((5, N_DIST_BINS, 5, 9), dtype=np.float64)
    w1_hist = np.zeros((3, 3, n_bins), dtype=np.float64)
    w1_hist_n3 = np.zeros((3, 5, n_bins), dtype=np.float64)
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
            cat = (size_cat + 1) // 2

            av, w1_area, w1_S = relax_btw_first_wave(ws, h, offsets, u0)

            fA, fW = float(av.area), float(w1_area)
            audit[1] += 1.0
            if w1_S != w1_area:
                audit[2] += 1.0
            cell = joint[size_cat, d_bin, n3]
            cell[0] += 1.0
            cell[2] += fA
            cell[5] += fW
            cell[7] += float(av.S)
            cell[8] += float(av.q)
            b = find_bin(w1_area, w1_edges)
            w1_hist[cat, 0, b] += 1.0
            w1_hist_n3[cat, n3, b] += 1.0
            if av.q > 1:
                cell[1] += 1.0
                cell[4] += fA
                cell[6] += fW
                w1_hist[cat, 2, b] += 1.0
            else:
                cell[3] += fA
                w1_hist[cat, 1, b] += 1.0
        else:
            av = relax(BTW, ws, h, offsets, u0)

        aval_id += 1
        _stamp_clusters(ws, h, av.area, aval_id)
    return audit, joint, w1_hist, w1_hist_n3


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
    base, rim100, rimt: histograms over slack H - h (`_sl`), (H, h) and (slack, n_crit).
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
            if w[u - stride, 1] + w[u + stride, 0] + w[u - 1, 3] + w[u + 1, 2] == H[u]:
                n_balanced += 1
    scalars[27] = float(n_balanced) / float(max((L - 2) * (L - 2), 1))

    coarse_a = np.zeros((len(coarse_edges) - 1, 5), dtype=np.float64)
    csd_counts = np.zeros(len(csd_edges) - 1, dtype=np.float64)
    snap_stats = np.zeros(8, dtype=np.float64)
    # leading axis: 0 = core drops, 1 = rims with A >= 100, 2 = rims with A >= 0.01 N
    hist_sl = np.zeros((3, H_max + 1, 2), dtype=np.float64)
    hist_Hh = np.zeros((3, H_max + 1, H_max, 2), dtype=np.float64)
    hist_slnc = np.zeros((3, H_max + 1, 5, 2), dtype=np.float64)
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
            hist_sl[0, H0 - h0, in_s0] += 1.0
            hist_Hh[0, H0, h0, in_s0] += 1.0
            hist_slnc[0, H0 - h0, nc, in_s0] += 1.0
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
                coarse_a[b, 3] += fM
                coarse_a[b, 4] += fq

                if is_100 or is_tail:
                    for i in range(av.n_seen):
                        u = ws.seen_list[i]
                        if ws.topp[u] == stamp:
                            continue
                        r = u // stride
                        c = u - r * stride
                        if r < lo or r > hi or c < lo or c > hi:
                            continue
                        hu = ws.h_pre[u]
                        slack = H[u] - hu
                        in_s0 = 1 if ws.lab_pre[u] == 0 else 0
                        nc_u = _n_crit(ws, h, offsets, u, w, H, stamp)
                        for j in range(1, 3):
                            if (j == 1 and is_100) or (j == 2 and is_tail):
                                hist_sl[j, slack, in_s0] += 1.0
                                hist_Hh[j, H[u], hu, in_s0] += 1.0
                                hist_slnc[j, slack, nc_u, in_s0] += 1.0

            aval_id += 1
            _stamp_clusters(ws, h, av.area, aval_id)

        while next_snap < len(snap_steps) and step == snap_steps[next_snap]:
            _add_cluster_snapshot(ws, L, csd_edges, csd_counts, snap_stats)
            next_snap += 1

    return scalars, coarse_a, csd_counts, snap_stats, hist_sl, hist_Hh, hist_slnc, trig_nc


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
    """Whether cluster `i` certainly stays connected after losing site u: its members among
    the four neighbors of u must be linked within the ring of eight surrounding sites."""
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

    # Fragments of re-segmented clusters always border a touched site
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


# Columns of blk_stats
(
    B_D_S0, B_H_S0, B_N3_S0,                    # drops, sum h, #(h = 3) on S_0
    B_D_C, B_H_C, B_N3_C,                       # ... on clusters
    B_D_LH, B_H_LH, B_N3_LH,                    # ... on clusters >= 0.01 N
    B_Q, B_S, B_T, B_A, B_M, B_M_GT_Q,          # sum q, S, triggers, sum A, max_nu, #(max_nu > q)
    B_N100, B_M_OVER_Q100,                      # A >= 100: count, sum max_nu/q
    B_RIM100, B_RIM100_S0, B_RIMT, B_RIMT_S0,   # core rim sites, those on S_0
    B_N_C100, B_CONT_C100, B_COLL_C100, B_ENR_C100,      # cluster-triggered, A >= 100
    B_N_LH100, B_CONT_LH100, B_COLL_LH100, B_ENR_LH100,  # large host, A >= 100
    B_N_LH_Q1, B_COLL_LH_Q1, B_N_LH_QM, B_COLL_LH_QM,    # ... split by q = 1 and q > 1
    B_N_LHT, B_CONT_LHT, B_COLL_LHT, B_ENR_LHT,          # large host, A >= 0.01 N
) = range(37)
N_BLOCK_COLS = 37


@njit(cache=True)
def run_mosaic(L, rule, warmup, steps, n_blocks, rng, h, area_edges):
    """Avalanche/host-cluster overlap and rim statistics in `n_blocks` consecutive blocks.

    Overlap with the host cluster C: containment |A n C|/|A|, collapse |A n C|/|C| and
    enrichment |A n C| N / (|A| |C|).  Requires `rng.seed_numba` (drop sites use Numba's
    generator); `rng` supplies the Manna directions.
    """
    stride = L + 2
    N = L * L
    lo, hi = core_bounds(L)
    offsets = neighbor_offsets(L)
    tail_cut = max(1, N // 100)
    cut_100 = min(100, max(10, N // 20))
    ws = uniform_workspace(L, rng)
    mos = make_mosaic(L)
    n_abins = len(area_edges) - 1

    blk = np.zeros((n_blocks, N_BLOCK_COLS), dtype=np.float64)
    drop_hs = np.zeros((n_blocks, 4, 2), dtype=np.float64)       # core drops by (h, in S_0)
    rim100_hs = np.zeros((n_blocks, 4, 2), dtype=np.float64)     # core rim sites, A >= 100
    rimt_hs = np.zeros((n_blocks, 4, 2), dtype=np.float64)       # core rim sites, A >= 0.01 N
    st_drop = np.zeros((5, 3), dtype=np.float64)                 # by host size: n, sum h, #(h = 3)
    abin_rim_hs = np.zeros((n_abins, 4, 2), dtype=np.float64)
    abin_misc = np.zeros((n_abins, 6), dtype=np.float64)         # n, rim, rim on host, S, A, max_nu

    for step in range(warmup + steps):
        r0 = np.random.randint(1, L + 1)
        c0 = np.random.randint(1, L + 1)
        u0 = r0 * stride + c0
        h0 = h[u0]
        host = ws.label[u0]
        s_host = mos.size[host] if host > 0 else 0
        rec = step >= warmup and lo <= r0 <= hi and lo <= c0 <= hi
        b = min(((step - warmup) * n_blocks) // steps, n_blocks - 1) if rec else 0
        B = blk[b]
        if rec:
            is_3 = 1.0 if h0 == 3 else 0.0
            drop_hs[b, h0, 1 if host == 0 else 0] += 1.0
            stratum = 0 if s_host == 0 else 1 + (s_host >= 100) + (s_host >= 1_000) + (s_host >= 10_000)
            st_drop[stratum, 0] += 1.0
            st_drop[stratum, 1] += float(h0)
            st_drop[stratum, 2] += is_3
            k = B_D_S0 if host == 0 else B_D_C
            B[k] += 1.0
            B[k + 1] += float(h0)
            B[k + 2] += is_3
            if s_host >= tail_cut:
                B[B_D_LH] += 1.0
                B[B_H_LH] += float(h0)
                B[B_N3_LH] += is_3

        if h0 < 3:
            h[u0] = h0 + 1
            continue
        av = relax(rule, ws, h, offsets, u0)
        stamp = ws.stamp[0]

        if rec:
            fA, fS, fq, fM = float(av.area), float(av.S), float(av.q), float(av.max_nu)
            is_100 = av.area >= cut_100
            is_tail = av.area >= tail_cut
            B[B_Q] += fq
            B[B_S] += fS
            B[B_T] += 1.0
            B[B_A] += fA
            B[B_M] += fM
            if av.max_nu > av.q:
                B[B_M_GT_Q] += 1.0
            if is_100:
                B[B_N100] += 1.0
                B[B_M_OVER_Q100] += fM / fq

            ab = find_bin(av.area, area_edges)
            overlap, rim, rim_s0, rim_host = 0, 0, 0, 0
            for i in range(av.n_seen):
                u = ws.seen_list[i]
                lab = ws.lab_pre[u]
                if ws.topp[u] == stamp:
                    if host > 0 and lab == host:
                        overlap += 1
                    continue
                r = u // stride
                c = u - r * stride
                if r < lo or r > hi or c < lo or c > hi:
                    continue
                in_s0 = 1 if lab == 0 else 0
                rim += 1
                rim_s0 += in_s0
                if host > 0 and lab == host:
                    rim_host += 1
                hp = ws.h_pre[u]
                abin_rim_hs[ab, hp, in_s0] += 1.0
                if is_100:
                    rim100_hs[b, hp, in_s0] += 1.0
                if is_tail:
                    rimt_hs[b, hp, in_s0] += 1.0
            abin_misc[ab, 0] += 1.0
            abin_misc[ab, 1] += float(rim)
            abin_misc[ab, 2] += float(rim_host)
            abin_misc[ab, 3] += fS
            abin_misc[ab, 4] += fA
            abin_misc[ab, 5] += fM
            if is_100:
                B[B_RIM100] += float(rim)
                B[B_RIM100_S0] += float(rim_s0)
            if is_tail:
                B[B_RIMT] += float(rim)
                B[B_RIMT_S0] += float(rim_s0)

            if host > 0:
                fs = float(s_host)
                cont = float(overlap) / fA
                coll = float(overlap) / fs
                enr = (float(overlap) * float(N)) / (fA * fs)
                large = s_host >= tail_cut
                if is_100:
                    _add_overlap(B, B_N_C100, cont, coll, enr)
                    if large:
                        _add_overlap(B, B_N_LH100, cont, coll, enr)
                        k = B_N_LH_Q1 if av.q == 1 else B_N_LH_QM
                        B[k] += 1.0
                        B[k + 1] += coll
                if is_tail and large:
                    _add_overlap(B, B_N_LHT, cont, coll, enr)

        _update_mosaic(ws, mos, h, offsets, av.n_seen)

    return blk, drop_hs, rim100_hs, rimt_hs, st_drop, abin_rim_hs, abin_misc


@njit(cache=True)
def _add_overlap(B, k, cont, coll, enr):
    B[k] += 1.0
    B[k + 1] += cont
    B[k + 2] += coll
    B[k + 3] += enr


@njit(cache=True)
def capture_snapshot(L, rule, warmup, max_search, min_host, min_area, max_area, min_q, event_index, rng, h):
    """Run until the `event_index`-th qualifying core avalanche after warmup and return the
    configuration just before it.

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
