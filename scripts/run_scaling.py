#!/usr/bin/env python3
"""Ensemble 1: avalanche scaling of BTW and Manna (Tables I, III, IV, VI; Figs. 3a, 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import BTW, MANNA, run_scaling
from sandpile.init import init_manna, sample_btw_recurrent
from sandpile.rng import seed_xoshiro


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L, manna = cfg["L"], cfg["model"] == "manna"
    h = init_manna(L, rng) if manna else sample_btw_recurrent(L, rng)
    out = run_scaling(L, MANNA if manna else BTW, cfg["warmup"], cfg["steps"], rng, h,
                      stats.COARSE_AREA_EDGES, stats.FINE_AREA_EDGES, stats.FINE_S_EDGES)
    record = dict(zip(("scalars", "core_h_hist", "coarse_a", "fine_a", "fine_s"), out))
    return {"L": L, "rep": cfg["rep"], **record}


def make_task(model, L, rep, args):
    run_index = 10 * archive.grid_index(L) + 5 * (model == "btw") + rep
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202601 + 10_007 * run_index + 97 * rep + 13 * L
    return archive.SCALING, (model, L, rep), {
        "model": model, "L": L, "rep": rep, "warmup": warmup, "steps": args.steps, "seed": seed}


def main():
    args = archive.runner_parser(__doc__, steps=300_000, models=("btw", "manna")).parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    shared = {archive.SCALING: {
        "coarse_area_edges": stats.COARSE_AREA_EDGES,
        "fine_area_edges": stats.FINE_AREA_EDGES,
        "fine_s_edges": stats.FINE_S_EDGES,
    }}
    archive.run_tasks(simulate, tasks, args, shared, warm_up=lambda: [
        simulate({"model": m, "L": 8, "rep": 0, "warmup": 5, "steps": 10, "seed": 1}) for m in args.models])


if __name__ == "__main__":
    main()
