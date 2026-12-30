#!/usr/bin/env python3
"""Ensemble 3 (distance runs): BTW triggers by distance to the nearest S_0 site (Fig. 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive
from sandpile.dynamics import run_distance
from sandpile.init import sample_btw_recurrent
from sandpile.rng import seed_xoshiro


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    h = sample_btw_recurrent(cfg["L"], rng)
    return {"trig_dist": run_distance(cfg["L"], cfg["warmup"], cfg["steps"], rng, h)}


def make_task(L, rep, args):
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202612 + 1_009 * L + 173 * rep
    return archive.DISTANCE, ("btw", L, rep), {"L": L, "warmup": warmup, "steps": args.steps, "seed": seed}


def main():
    args = archive.runner_parser(__doc__, steps=200_000).parse_args()
    tasks = [make_task(L, rep, args) for L in sorted(args.L, reverse=True) for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args,
                      warm_up=lambda: simulate({"L": 12, "warmup": 20, "steps": 40, "seed": 1}))


if __name__ == "__main__":
    main()
