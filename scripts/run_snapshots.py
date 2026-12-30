#!/usr/bin/env python3
"""Ensemble 6 (snapshots): lattice state just before one large core avalanche (Figs. 1, 2).

Takes the first core avalanche after warmup with 0.015 <= |A|/L^2 <= 0.22 and q >= 2.  BTW
also requires a host cluster of at least 0.02 L^2, Manna any host cluster.  See
run_mosaic.py for the random numbers: BTW is reproduced exactly, Manna yields another event.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive
from sandpile.dynamics import BTW, MANNA, capture_snapshot
from sandpile.init import init_manna_legacy, sample_btw_recurrent_legacy
from sandpile.rng import seed_numba, seed_xorshift


def simulate(model, L, warmup, max_search, seed):
    N, manna = L * L, model == "manna"
    seed_numba(seed)
    rng = seed_xorshift(seed)
    h = init_manna_legacy(L, rng) if manna else sample_btw_recurrent_legacy(L)
    min_host = 1 if manna else max(1, int(round(0.02 * N)))
    meta, cid, size, h_pre, nu, rim = capture_snapshot(
        L, MANNA if manna else BTW, warmup, max_search, min_host,
        max(1, int(round(0.015 * N))), int(round(0.22 * N)), 2, 1, rng, h)
    if not meta[0]:
        sys.exit(f"no qualifying {model} avalanche within {max_search} steps; increase --max-search")
    names = ("search_steps", "r0", "c0", "init_cid", "s_init", "area", "q_root", "S_tot", "max_nu")
    return {
        "L": L, "zc": 4, "seed": seed, "warmup": warmup, "event_index": 1,
        **{name: int(v) for name, v in zip(names, meta[1:])},
        "cid_pre": cid, "size_pre": size, "x_pre": h_pre, "nu_map": nu, "rim_mask": rim,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", default="data", help="directory of the .npz archives")
    p.add_argument("--models", nargs="+", choices=("btw", "manna"), default=["btw", "manna"])
    p.add_argument("--L", type=int, default=1024, help="lattice size")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default: max(50000, 200 L))")
    p.add_argument("--max-search", type=int, default=200_000, help="steps to search after warmup")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true", help="replace existing snapshots")
    args = p.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    warmup = archive.default_warmup(args.L) if args.warmup is None else args.warmup
    for model in args.models:
        path = os.path.join(args.data_dir, archive.SNAPSHOT[model].replace("1024", str(args.L)))
        if os.path.exists(path) and not args.overwrite:
            print(f"{path} exists; use --overwrite to replace it")
            continue
        d = simulate(model, args.L, warmup, args.max_search, args.seed)
        np.savez_compressed(path, **d)
        print(f"{path}: |A| = {d['area']}, q = {d['q_root']}, found after {d['search_steps']} steps", flush=True)


if __name__ == "__main__":
    main()
