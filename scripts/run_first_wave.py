#!/usr/bin/env python3
"""Ensemble 4: Abelian first waves of BTW avalanches at L = 1024 (Table VII, Appendix D)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import run_first_wave
from sandpile.init import sample_btw_recurrent
from sandpile.rng import seed_xoshiro


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    h = sample_btw_recurrent(cfg["L"], rng)
    out = run_first_wave(cfg["L"], cfg["warmup"], cfg["steps"], rng, h, stats.CSD_EDGES)
    return dict(zip(("audit", "joint_s_d_n3", "w1_hist", "w1_hist_n3"), out))


def make_task(L, rep, args):
    # The archived runs followed the 20 Manna runs of Ensemble 3 in one task list.
    run_index = 20 + 5 * archive.grid_index(L, (1024,)) + rep
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202640 + 10_007 * run_index + 173 * rep + 29 * L
    return archive.RIM_MANNA_WAVE, ("btw", L, rep), {"L": L, "warmup": warmup, "steps": args.steps, "seed": seed}


def main():
    args = archive.runner_parser(__doc__, steps=200_000, sizes=(1024,)).parse_args()
    tasks = [make_task(L, rep, args) for L in sorted(args.L, reverse=True) for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args, {archive.RIM_MANNA_WAVE: {"w1_edges": stats.CSD_EDGES}},
                      warm_up=lambda: simulate({"L": 12, "warmup": 20, "steps": 40, "seed": 1}))


if __name__ == "__main__":
    main()
