"""Numba-compatible pseudo-random generators.

Ensembles 1-5 and the auxiliary runs use xoshiro256** (state: 4 x uint64) seeded through splitmix64.
Ensemble 6 (persistent mosaics and snapshots) predates that choice.  It draws drop
sites and Wilson walks from Numba's own Mersenne Twister, and Manna initial heights and
grain directions from xorshift128+ (state: 2 x uint64).  Both are kept because changing a
generator would change every archived trajectory.

Do not modify the bit-level details here: archived seeds reproduce the archived
data only with exactly these sequences.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def splitmix64(state):
    """Advance the one-word splitmix64 `state` in place and return the next output."""
    z = state[0] + np.uint64(0x9E3779B97F4A7C15)
    state[0] = z
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def seed_xoshiro(seed):
    """Return a xoshiro256** state filled by four splitmix64 outputs."""
    sm = np.empty(1, dtype=np.uint64)
    sm[0] = np.uint64(seed)
    s = np.empty(4, dtype=np.uint64)
    for i in range(4):
        s[i] = splitmix64(sm)
    return s


@njit(cache=True)
def _rotl(x, k):
    """Rotate the 64-bit word `x` left by `k` bits."""
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(cache=True)
def xoshiro256ss(s):
    """Next 64-bit output of xoshiro256** (advances `s` in place)."""
    res = _rotl(s[1] * np.uint64(5), 7) * np.uint64(9)
    t = s[1] << np.uint64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return res


@njit(cache=True)
def rand_int(s, bound):
    """Integer in [0, bound) from the top 32 bits (bias < bound / 2^32)."""
    return np.int64((xoshiro256ss(s) >> np.uint64(32)) % np.uint64(bound))


@njit(cache=True)
def rand_u01(s):
    """Double in [0, 1) with 53 random bits."""
    return float(xoshiro256ss(s) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


# --- Legacy generators (Ensemble 6 only) -----------------------------------

@njit(cache=True)
def seed_numba(seed):
    """Seed Numba's internal Mersenne Twister (distinct from NumPy's global state)."""
    np.random.seed(seed)


def seed_xorshift(seed):
    """Two-word xorshift128+ state derived from `numpy.random.SeedSequence`."""
    words = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint64)
    if words[0] == 0 and words[1] == 0:
        words[0] = np.uint64(0x9E3779B97F4A7C15)
    return np.array([words[0], words[1]], dtype=np.uint64)


@njit(cache=True)
def xorshift128(s):
    """Next 64-bit output of xorshift128+ (advances `s` in place)."""
    s0 = s[0]
    s1 = s[1]
    t = s0
    t ^= t << np.uint64(23)
    t ^= t >> np.uint64(18)
    t ^= s1
    t ^= s1 >> np.uint64(5)
    s[0] = s1
    s[1] = t
    return t ^ s1


@njit(cache=True)
def next_word(s):
    """Next 64-bit word from either generator, selected by the state length."""
    if len(s) == 2:
        return xorshift128(s)
    return xoshiro256ss(s)
