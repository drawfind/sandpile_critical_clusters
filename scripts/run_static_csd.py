#!/usr/bin/env python3
"""Ensemble 2: static cluster-size distributions of BTW and Manna (Table IV; Fig. 3b)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import BTW, MANNA, run_static_csd
from sandpile.init import init_manna, sample_btw_recurrent
from sandpile.rng import seed_xoshiro


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L, manna = cfg["L"], cfg["model"] == "manna"
    h = init_manna(L, rng) if manna else sample_btw_recurrent(L, rng)
    counts, snap_stats = run_static_csd(L, MANNA if manna else BTW, cfg["warmup"], cfg["sample_steps"],
                                        cfg["n_snapshots"], rng, h, stats.CSD_EDGES)
    return {"L": L, "rep": cfg["rep"], "csd_counts": counts, "snap_stats": snap_stats}


def make_task(model, L, rep, args):
    run_index = 10 * archive.grid_index(L) + 5 * (model == "btw") + rep
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202604 + 10_007 * run_index + 131 * rep + 17 * L
    return archive.STATIC_CSD, (model, L, rep), {
        "model": model, "L": L, "rep": rep, "warmup": warmup, "sample_steps": args.steps,
        "n_snapshots": args.snapshots, "seed": seed}


def main():
    parser = archive.runner_parser(__doc__, steps=100_000, models=("btw", "manna"))
    parser.add_argument("--snapshots", type=int, default=20, help="snapshots per run")
    args = parser.parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args, {archive.STATIC_CSD: {"csd_edges": stats.CSD_EDGES}},
                      warm_up=lambda: [simulate({"model": m, "L": 8, "rep": 0, "warmup": 5, "sample_steps": 10,
                                                 "n_snapshots": 2, "seed": 1}) for m in args.models])


if __name__ == "__main__":
    main()
