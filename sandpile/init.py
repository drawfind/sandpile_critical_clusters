"""Initial configurations and the Dhar burning test.

Geometry convention used throughout the package: an open L x L lattice is stored in a
flat array of (L + 2)^2 entries with row stride L + 2.  Sites (r, c) with 1 <= r, c <= L
are interior; the surrounding frame is the sink.

Direction order is N, S, W, E, i.e. offsets (-stride, +stride, -1, +1).
"""

import numpy as np
from numba import njit

from .rng import rand_int, rand_u01, xorshift128, xoshiro256ss


@njit(cache=True)
def neighbor_offsets(L):
    stride = L + 2
    off = np.empty(4, dtype=np.int32)
    off[0] = -stride
    off[1] = stride
    off[2] = -1
    off[3] = 1
    return off


@njit(cache=True)
def interior_mask(L):
    stride = L + 2
    mask = np.zeros(stride * stride, dtype=np.uint8)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            mask[r * stride + c] = 1
    return mask


# ---------------------------------------------------------------------------
# Wilson's algorithm + Majumdar-Dhar burning bijection
# ---------------------------------------------------------------------------

@njit(cache=True)
def _freeze_branch(start, in_tree, parent_dir, offsets):
    """Attach the loop-erased walk stored in `parent_dir` from `start` to the tree."""
    u = start
    while in_tree[u] == 0:
        in_tree[u] = 1
        u = u + offsets[parent_dir[u]]


@njit(cache=True)
def _tree_to_heights(L, offsets, parent_dir, parent_sub, w, H):
    """Inverse Majumdar-Dhar bijection: spanning tree -> recurrent configuration.

    A bond of weight w counts as w parallel edges; `parent_sub` selects which of them the
    tree uses.  Unit weights with H = 4 give the standard BTW bijection.
    """
    stride = L + 2
    interior = interior_mask(L)
    dist = np.full(stride * stride, -1, dtype=np.int32)
    for u in range(stride * stride):
        if interior[u] == 0:
            dist[u] = 0

    path = np.empty(L * L, dtype=np.int32)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            cur = r * stride + c
            n = 0
            while dist[cur] < 0:
                path[n] = cur
                n += 1
                cur = cur + offsets[parent_dir[cur]]
            d_cur = dist[cur]
            for i in range(n - 1, -1, -1):
                d_cur += 1
                dist[path[i]] = d_cur

    h = np.zeros(stride * stride, dtype=np.int32)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u = r * stride + c
            burnt_earlier = 0     # edges to neighbors with dist <= dist[u] - 2
            burnt_last = 0        # edges to neighbors with dist == dist[u] - 1
            rank = parent_sub[u]  # rank of the tree edge among the latter
            for d in range(4):
                dv = dist[u + offsets[d]]
                if dv <= dist[u] - 2:
                    burnt_earlier += w[u, d]
                elif dv == dist[u] - 1:
                    if d < parent_dir[u]:
                        rank += w[u, d]
                    burnt_last += w[u, d]
            h[u] = H[u] - burnt_earlier - burnt_last + rank
    return h


@njit(cache=True)
def _unit_weights(L):
    n = (L + 2) * (L + 2)
    return np.zeros(n, dtype=np.int32), np.ones((n, 4), dtype=np.int32), np.full(n, 4, dtype=np.int32)


@njit(cache=True)
def sample_btw_recurrent(L, rng):
    """Exact uniform sample of the recurrent 2D BTW states (z_c = 4)."""
    offsets = neighbor_offsets(L)
    stride = L + 2
    in_tree = np.uint8(1) - interior_mask(L)
    parent_dir = np.full(stride * stride, -1, dtype=np.int8)

    for r in range(1, L + 1):
        for c in range(1, L + 1):
            start = r * stride + c
            if in_tree[start] == 1:
                continue
            u = start
            # 32 two-bit directions per word; a fresh word is drawn for every walk
            word = xoshiro256ss(rng)
            left = 32
            while in_tree[u] == 0:
                if left == 0:
                    word = xoshiro256ss(rng)
                    left = 32
                d = np.int64(word & np.uint64(3))
                word >>= np.uint64(2)
                left -= 1
                parent_dir[u] = d
                u = u + offsets[d]
            _freeze_branch(start, in_tree, parent_dir, offsets)

    sub, w, H = _unit_weights(L)
    return _tree_to_heights(L, offsets, parent_dir, sub, w, H)


@njit(cache=True)
def sample_kms_undir_recurrent(L, w, H, rng):
    """Exact uniform sample of the recurrent states of the undirected KMS sandpile."""
    offsets = neighbor_offsets(L)
    stride = L + 2
    in_tree = np.uint8(1) - interior_mask(L)
    parent_dir = np.full(stride * stride, -1, dtype=np.int8)
    parent_sub = np.zeros(stride * stride, dtype=np.int32)

    for r in range(1, L + 1):
        for c in range(1, L + 1):
            start = r * stride + c
            if in_tree[start] == 1:
                continue
            u = start
            while in_tree[u] == 0:
                pick = rand_int(rng, H[u])
                d = 0
                while pick >= w[u, d]:
                    pick -= w[u, d]
                    d += 1
                parent_dir[u] = d
                parent_sub[u] = np.int32(pick)
                u = u + offsets[d]
            _freeze_branch(start, in_tree, parent_dir, offsets)

    return _tree_to_heights(L, offsets, parent_dir, parent_sub, w, H)


@njit(cache=True)
def sample_btw_recurrent_legacy(L):
    """As `sample_btw_recurrent`, with Numba's Mersenne Twister and N, E, S, W ordering
    (Ensemble 6).  Call `rng.seed_numba` first."""
    stride = L + 2
    offsets = np.empty(4, dtype=np.int32)
    offsets[0] = -stride
    offsets[1] = 1
    offsets[2] = stride
    offsets[3] = -1
    in_tree = np.uint8(1) - interior_mask(L)
    parent_dir = np.full(stride * stride, -1, dtype=np.int8)

    for r in range(1, L + 1):
        for c in range(1, L + 1):
            start = r * stride + c
            u = start
            while in_tree[u] == 0:
                d = np.random.randint(0, 4)
                parent_dir[u] = d
                u = u + offsets[d]
            _freeze_branch(start, in_tree, parent_dir, offsets)

    sub, w, H = _unit_weights(L)
    return _tree_to_heights(L, offsets, parent_dir, sub, w, H)


# ---------------------------------------------------------------------------
# KMS quenched toppling matrix
# ---------------------------------------------------------------------------

@njit(cache=True)
def build_kms_matrix(L, m_max, directed, rng):
    """Quenched integer weights w[u, d] in {1..m_max} (d = N, S, W, E) and H[u] = sum_d w[u, d].

    Undirected: one weight per bond, shared by both ends (site-by-site balanced).
    Directed: four independent weights per site (balanced only on average).
    """
    stride = L + 2
    interior = interior_mask(L)
    w = np.zeros((stride * stride, 4), dtype=np.int32)

    if directed:
        for r in range(1, L + 1):
            for c in range(1, L + 1):
                for d in range(4):
                    w[r * stride + c, d] = np.int32(rand_int(rng, m_max) + 1)
    else:
        for r in range(0, L + 1):          # vertical bonds
            for c in range(1, L + 1):
                val = np.int32(rand_int(rng, m_max) + 1)
                top = r * stride + c
                bot = top + stride
                if interior[top] == 1:
                    w[top, 1] = val
                if interior[bot] == 1:
                    w[bot, 0] = val
        for r in range(1, L + 1):          # horizontal bonds
            for c in range(0, L + 1):
                val = np.int32(rand_int(rng, m_max) + 1)
                left = r * stride + c
                right = left + 1
                if interior[left] == 1:
                    w[left, 3] = val
                if interior[right] == 1:
                    w[right, 2] = val

    H = np.zeros(stride * stride, dtype=np.int32)
    for u in range(stride * stride):
        H[u] = w[u, 0] + w[u, 1] + w[u, 2] + w[u, 3]
    return w, H


# ---------------------------------------------------------------------------
# Product-measure initial states (models without a known stationary measure)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _manna_height(rv):
    """Inverse CDF of P(h) = (0.08, 0.19, 0.31, 0.42), near the stationary density."""
    if rv < 0.08:
        return 0
    if rv < 0.27:
        return 1
    if rv < 0.58:
        return 2
    return 3


@njit(cache=True)
def init_manna(L, rng):
    stride = L + 2
    h = np.zeros(stride * stride, dtype=np.int32)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            h[r * stride + c] = _manna_height(rand_u01(rng))
    return h


@njit(cache=True)
def init_manna_legacy(L, rng):
    """`init_manna` with 32-bit xorshift128+ uniforms (Ensemble 6)."""
    stride = L + 2
    h = np.zeros(stride * stride, dtype=np.int32)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            rv = float(xorshift128(rng) & np.uint64(0xFFFFFFFF)) / 4294967296.0
            h[r * stride + c] = _manna_height(rv)
    return h


@njit(cache=True)
def init_kms_dir(L, H, rng):
    """h_u = floor(max(U1, U2) * H_u), close to the stationary relative density."""
    stride = L + 2
    h = np.zeros(stride * stride, dtype=np.int32)
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u = r * stride + c
            u1 = rand_u01(rng)
            u2 = rand_u01(rng)
            val = np.int32((u1 if u1 > u2 else u2) * float(H[u]))
            h[u] = val if val < H[u] else H[u] - 1
    return h


# ---------------------------------------------------------------------------
# Dhar burning test
# ---------------------------------------------------------------------------

@njit(cache=True)
def is_recurrent(L, h, interior, burned, deg, fifo, exact):
    """Dhar's burning test: does every site of the BTW configuration `h` burn?

    A site burns once its height is at least its number of unburnt neighbors.
    `burned` (uint8), `deg` (int32) and `fifo` (int32) are caller-provided scratch arrays,
    so repeated checks do not allocate.

    exact=True is the correct test.  exact=False reproduces the implementation used for the
    archived interventions (Ensemble 3, Table VIII).  There, a site that ignites during the
    initial scan is subtracted twice from the unburnt-neighbor count of neighbors scanned
    after it, so some non-recurrent configurations are accepted.  Recurrent configurations
    are never rejected.  Use it only to reproduce the archive.
    """
    stride = L + 2
    for u in range(stride * stride):
        burned[u] = 1 - interior[u]

    tail = 0
    for r in range(1, L + 1):
        for c in range(1, L + 1):
            u = r * stride + c
            if exact:
                deg[u] = interior[u - stride] + interior[u + stride] + interior[u - 1] + interior[u + 1]
            else:
                deg[u] = 4 - (burned[u - stride] + burned[u + stride] + burned[u - 1] + burned[u + 1])
            if h[u] >= deg[u]:
                burned[u] = 1
                fifo[tail] = u
                tail += 1

    head = 0
    while head < tail:
        u = fifo[head]
        head += 1
        for v in (u - stride, u + stride, u - 1, u + 1):
            if burned[v] == 0:
                deg[v] -= 1
                if h[v] >= deg[v]:
                    burned[v] = 1
                    fifo[tail] = v
                    tail += 1
    return tail == L * L


def check_recurrent(L, h, exact=True):
    """Allocating convenience wrapper around `is_recurrent`."""
    n = (L + 2) ** 2
    return bool(is_recurrent(
        L, h, interior_mask(L), np.zeros(n, np.uint8), np.zeros(n, np.int32), np.empty(L * L, np.int32), exact
    ))


@njit(cache=True)
def check_recurrent_weighted(L, h, w, H):
    """Burning test for a symmetric weighted toppling matrix (undirected KMS)."""
    offsets = neighbor_offsets(L)
    stride = L + 2
    interior = interior_mask(L)
    burned = np.uint8(1) - interior
    n_burned = 0
    changed = True
    while changed:
        changed = False
        for r in range(1, L + 1):
            for c in range(1, L + 1):
                u = r * stride + c
                if burned[u] == 1:
                    continue
                unburnt = 0
                for d in range(4):
                    if burned[u + offsets[d]] == 0:
                        unburnt += w[u, d]
                if h[u] >= unburnt:
                    burned[u] = 1
                    n_burned += 1
                    changed = True
    return n_burned == L * L
