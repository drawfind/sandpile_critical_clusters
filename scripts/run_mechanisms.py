#!/usr/bin/env python3
"""Auxiliary runs: unchanged heights, local balance and merged clusters (Secs. II B, IV B, IV D; App. B).

Measures the share of toppled sites that keep their height in Manna and directed KMS and, in
directed KMS, whether clusters and the most-toppled sites prefer sites that receive less than,
as much as, or more than they release.  Also records cluster sizes with and without merging
touching clusters of different avalanches.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import KMS, MANNA, make_workspace, run_mechanisms, uniform_workspace
from sandpile.init import build_kms_matrix, init_kms_dir, init_manna
from sandpile.rng import seed_xoshiro

FIELDS = ("unchanged", "top_site", "cluster_sites", "all_sites", "csd_counts", "csd_merged", "snap_stats")


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L = cfg["L"]
    if cfg["model"] == "manna":
        h = init_manna(L, rng)
        H = np.full(h.size, 4, dtype=np.int32)
        rule, ws = MANNA, uniform_workspace(L, rng)
    else:
        w, H = build_kms_matrix(L, 4, True, rng)
        h = init_kms_dir(L, H, rng)
        rule, ws = KMS, make_workspace(L, rng, w, H)
    out = run_mechanisms(L, rule, cfg["warmup"], cfg["steps"], cfg["n_snapshots"], rng, h, ws, H, stats.CSD_EDGES)
    return dict(zip(FIELDS, out))


def make_task(model, L, rep, args):
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202670 + 100_003 * (model == "kms_dir") + 1_009 * L + 211 * rep
    return archive.MECHANISMS, (model, L, rep), {
        "model": model, "L": L, "warmup": warmup, "steps": args.steps, "n_snapshots": 20, "seed": seed}


def main():
    models = ("manna", "kms_dir")
    args = archive.runner_parser(__doc__, steps=50_000, sizes=(128, 256, 512), models=models).parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args, shared={archive.MECHANISMS: {"csd_edges": stats.CSD_EDGES}}, warm_up=lambda: [
        simulate({"model": m, "L": 12, "warmup": 20, "steps": 40, "n_snapshots": 2, "seed": 1}) for m in args.models])


if __name__ == "__main__":
    main()
