#!/usr/bin/env python3
"""Ensemble 3: stopping-rim nulls, trigger conditioning and S_0 height interventions for BTW
and Manna (Tables II, III, IV, VIII; Figs. 3c, 3d).

Runs are stored where the archived ones are: BTW up to L = 1024 in collar_null_interv.npz,
Manna up to L = 1024 in review_step2.npz, and L = 2048 in nbhd_null_L2048.npz.
Interventions run for BTW with L <= 512.

The interventions in collar_null_interv.npz used a faulty burning test (see README).  With
--exact-burning the BTW runs up to L = 512 are repeated with the correct test and stored in
interventions_exact.npz, from which Table VIII is computed.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive
from sandpile.dynamics import BTW, MANNA, run_rim_nulls
from sandpile.init import init_manna, sample_btw_recurrent
from sandpile.rng import seed_xoshiro

PROBE_SNAPSHOTS = 5
PROBES_PER_SNAPSHOT = 200
INTERVENTION_MAX_L = 512


def simulate(cfg):
    rng = seed_xoshiro(cfg["seed"])
    L, manna = cfg["L"], cfg["model"] == "manna"
    h = init_manna(L, rng) if manna else sample_btw_recurrent(L, rng)
    counts, halves, base, rim100, rimt, trig_n3, trig_h5, trig_dist, sums, diag = run_rim_nulls(
        L, MANNA if manna else BTW, cfg["warmup"], cfg["steps"],
        PROBE_SNAPSHOTS if cfg["interventions"] else 0, PROBES_PER_SNAPSHOT, 400 if L <= 256 else 200,
        cfg.get("exact_burning", False), rng, h)
    record = {"trig_n3": trig_n3, "trig_h5": trig_h5}
    for name, hist in (("base", base), ("rim100", rim100), ("rimt", rimt)):
        record.update({f"{name}_{field}": getattr(hist, field) for field in hist._fields})
    if cfg["file"] == archive.RIM_MANNA_WAVE:
        record["audit"] = np.concatenate([counts[:4], halves])
    else:
        record.update(event_counts=counts, trig_dist=trig_dist, do_interventions=cfg["interventions"],
                      interv_sums=sums, interv_diag=diag)
    return record


def make_task(model, L, rep, args):
    small = archive.SIZES[:-1]
    if L == 2048:
        name, base_seed, run_index = archive.RIM_2048, 202612, 5 * (model == "manna") + rep
    elif model == "btw":
        name, base_seed, run_index = archive.RIM_BTW, 202612, 5 * archive.grid_index(L, small) + rep
    else:
        name, base_seed, run_index = archive.RIM_MANNA_WAVE, 202640, 5 * archive.grid_index(L, small) + rep
    cfg = {
        "file": name, "model": model, "L": L, "rep": rep, "steps": args.steps,
        "warmup": archive.default_warmup(L) if args.warmup is None else args.warmup,
        "seed": base_seed + 10_007 * run_index + 173 * rep + 19 * L,
        "interventions": model == "btw" and L <= INTERVENTION_MAX_L,
    }
    if args.exact_burning:
        name = cfg["file"] = archive.INTERVENTIONS
        cfg["exact_burning"] = True
    return name, (model, L, rep), cfg


def main():
    parser = archive.runner_parser(__doc__, steps=200_000, models=("btw", "manna"))
    parser.add_argument("--exact-burning", action="store_true",
                        help="only the BTW interventions, with the correct burning test")
    args = parser.parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)
             if not args.exact_burning or (m == "btw" and L <= INTERVENTION_MAX_L)]
    archive.run_tasks(simulate, tasks, args, warm_up=lambda: [
        simulate({"file": "", "model": m, "L": 12, "rep": 0, "warmup": 20, "steps": 40, "seed": 1,
                  "interventions": m == "btw"}) for m in args.models])


if __name__ == "__main__":
    main()
