#!/usr/bin/env python3
"""Ensemble 5: KMS sandpiles with balanced (undirected) and unbalanced (directed) quenched
toppling matrices (Tables III, IV, VI; Fig. 5)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.dynamics import run_kms
from sandpile.init import build_kms_matrix, init_kms_dir, sample_kms_undir_recurrent
from sandpile.rng import seed_xoshiro


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L, directed = cfg["L"], cfg["model"] == "kms_dir"
    w, H = build_kms_matrix(L, cfg["m_max"], directed, rng)
    h = init_kms_dir(L, H, rng) if directed else sample_kms_undir_recurrent(L, w, H, rng)
    scalars, coarse_a, counts, snap_stats, hist_sl, hist_Hh, hist_slnc, trig_nc = run_kms(
        L, cfg["m_max"], cfg["warmup"], cfg["steps"], cfg["n_snapshots"], rng, w, H, h,
        stats.COARSE_AREA_EDGES, stats.CSD_EDGES)
    record = {"scalars": scalars, "coarse_a": coarse_a, "csd_counts": counts, "snap_stats": snap_stats,
              "trig_nc": trig_nc}
    for i, name in enumerate(("base", "rim100", "rimt")):
        record.update({f"{name}_sl": hist_sl[i], f"{name}_Hh": hist_Hh[i], f"{name}_slnc": hist_slnc[i]})
    return record


def make_task(model, L, rep, args):
    warmup = archive.default_warmup(L) if args.warmup is None else args.warmup
    seed = 202620 + 100_003 * (model == "kms_undir") + 1_009 * L + 199 * rep
    return archive.KMS, (model, L, rep), {
        "model": model, "L": L, "m_max": args.m, "warmup": warmup, "steps": args.steps,
        "n_snapshots": args.snapshots, "seed": seed}


def main():
    parser = archive.runner_parser(__doc__, steps=200_000, models=("kms_undir", "kms_dir"))
    parser.add_argument("--m", type=int, default=4, help="largest bond weight")
    parser.add_argument("--snapshots", type=int, default=20, help="static snapshots per run")
    args = parser.parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    shared = {archive.KMS: {"coarse_area_edges": stats.COARSE_AREA_EDGES, "csd_edges": stats.CSD_EDGES}}
    archive.run_tasks(simulate, tasks, args, shared, warm_up=lambda: [
        simulate({"model": m, "L": 10, "m_max": args.m, "warmup": 10, "steps": 20, "n_snapshots": 2, "seed": 1})
        for m in args.models])


if __name__ == "__main__":
    main()
