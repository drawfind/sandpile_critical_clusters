#!/usr/bin/env python3
"""Border runs: which S_0 sites stop avalanches, and how long sites stay untouched (Table V).

Splits S_0 into sites that lost and sites that gained grains in the last avalanche that touched
them, and records stopping rims, the stopping of reached sites, the exact heights of the 3 x 3
neighborhood (BTW and Manna) and the time since each site was last touched.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import BTW, KMS, MANNA, make_workspace, run_borders
from sandpile.init import build_kms_matrix, init_kms_dir, init_manna, sample_btw_recurrent, sample_kms_undir_recurrent
from sandpile.rng import seed_xoshiro

MODELS = ("btw", "manna", "kms_undir", "kms_dir")
FIELDS = ("base", "rim", "reached", "base_box", "rim_box", "ages", "tail")


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L, model = cfg["L"], cfg["model"]
    if model in ("btw", "manna"):
        n = (L + 2) ** 2
        w, H = np.ones((n, 4), dtype=np.int32), np.full(n, 4, dtype=np.int32)
        rule = BTW if model == "btw" else MANNA
        h = sample_btw_recurrent(L, rng) if model == "btw" else init_manna(L, rng)
    else:
        w, H = build_kms_matrix(L, 4, model == "kms_dir", rng)
        rule = KMS
        h = init_kms_dir(L, H, rng) if model == "kms_dir" else sample_kms_undir_recurrent(L, w, H, rng)
    out = run_borders(L, rule, cfg["warmup"], cfg["steps"], cfg["n_snapshots"], rng, h,
                      make_workspace(L, rng, w, H), H, stats.AGE_EDGES)
    return {k: v for k, v in zip(FIELDS, out) if np.size(v)}


def make_task(model, L, rep, args):
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202680 + 100_003 * MODELS.index(model) + 1_009 * L + 223 * rep
    n_snapshots = max(200, 200 * 1024 // L)      # more on small lattices, to fill the 3 x 3 strata
    return archive.BORDERS, (model, L, rep), {
        "model": model, "L": L, "warmup": warmup, "steps": args.steps, "n_snapshots": n_snapshots, "seed": seed}


def main():
    args = archive.runner_parser(__doc__, steps=200_000, models=MODELS).parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args, shared={archive.BORDERS: {"age_edges": stats.AGE_EDGES}}, warm_up=lambda: [
        simulate({"model": m, "L": 12, "warmup": 20, "steps": 40, "n_snapshots": 2, "seed": 1}) for m in args.models])


if __name__ == "__main__":
    main()
