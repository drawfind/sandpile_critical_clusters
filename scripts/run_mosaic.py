#!/usr/bin/env python3
"""Ensemble 6: one long trajectory per model and size with explicit cluster re-segmentation
(observed and single-site chance curves of Fig. 3c).

Uses the legacy generators (see sandpile/rng.py).  BTW runs reproduce the archive exactly.
Archived Manna runs can be matched only statistically: the original program discarded
unused direction bits at intervals set by wall-clock time.  New Manna runs are repeatable.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import BTW, MANNA, run_mosaic
from sandpile.init import init_manna_legacy, sample_btw_recurrent_legacy
from sandpile.rng import seed_numba, seed_xorshift

FIELDS = ("blk_stats", "blk_drop_hs", "blk_rim100_hs", "blk_rimtail_hs", "st_drop_stats", "abin_rim_hs", "abin_misc")


def simulate(cfg):
    L, manna = cfg["L"], cfg["model"] == "manna"
    seed_numba(cfg["seed"])
    rng = seed_xorshift(cfg["seed"])
    h = init_manna_legacy(L, rng) if manna else sample_btw_recurrent_legacy(L)
    out = run_mosaic(L, MANNA if manna else BTW, cfg["warmup"], cfg["steps"], cfg["n_blocks"], rng, h,
                     stats.COARSE_AREA_EDGES)
    return {"L": L, "N": L * L, "n_blocks": cfg["n_blocks"], **dict(zip(FIELDS, out))}


def make_task(model, L, args):
    manna = model == "manna"
    ascending = sorted(archive.SIZES)
    run_index = ascending.index(L) + 5 * manna if L in ascending else 10 * L + manna
    warmup = archive.default_warmup(L, 100 if manna else 200) if args.warmup is None else args.warmup
    return archive.MOSAIC, (model, L, 0), {
        "model": model, "L": L, "warmup": warmup, "steps": args.steps, "n_blocks": args.blocks,
        "seed": 42 + 1_000 * run_index}


def main():
    parser = archive.runner_parser(__doc__, steps=300_000, reps=None, models=("btw", "manna"))
    parser.add_argument("--blocks", type=int, default=20, help="blocks for the error bars")
    args = parser.parse_args()
    tasks = [make_task(m, L, args) for L in sorted(args.L, reverse=True) for m in args.models]
    archive.run_tasks(simulate, tasks, args, with_rep=False, warm_up=lambda: [
        simulate({"model": m, "L": 12, "warmup": 20, "steps": 40, "n_blocks": 2, "seed": 1}) for m in args.models])


if __name__ == "__main__":
    main()
