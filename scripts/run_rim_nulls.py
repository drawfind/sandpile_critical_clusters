#!/usr/bin/env python3
"""Ensemble 3: stopping rims, triggers and interventions (Tables II, III, IV; Figs. 3c, 3d).

Records stopping-rim nulls and trigger conditioning for BTW and Manna, and S_0 height
interventions for BTW.
Runs are stored where the archived ones are: BTW up to L = 1024 in collar_null_interv.npz,
Manna up to L = 1024 in review_step2.npz, and L = 2048 in nbhd_null_L2048.npz.
The article does not use the interventions.  They run for BTW with L <= 512 because they draw
random numbers: without them these runs would take another course.
"""

import sys
from pathlib import Path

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
    # The two numbers before `rng` are probes per snapshot and burning tests per modified state.
    base, rimt, trig_n3, trig_h5, interv_area, interv_diag = run_rim_nulls(
        L, MANNA if manna else BTW, cfg["warmup"], cfg["steps"],
        PROBE_SNAPSHOTS if cfg["interventions"] else 0, PROBES_PER_SNAPSHOT, 400 if L <= 256 else 200, rng, h)
    record = {"trig_n3": trig_n3, "trig_h5": trig_h5}
    for name, hist in (("base", base), ("rimt", rimt)):
        record.update({f"{name}_{field}": getattr(hist, field) for field in hist._fields})
    if cfg["interventions"]:
        record.update(interv_area=interv_area, interv_diag=interv_diag)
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
    return name, (model, L, rep), cfg


def main():
    args = archive.runner_parser(__doc__, steps=200_000, models=("btw", "manna")).parse_args()
    tasks = [make_task(m, L, rep, args)
             for L in sorted(args.L, reverse=True) for m in args.models for rep in range(args.reps)]
    archive.run_tasks(simulate, tasks, args, warm_up=lambda: [
        simulate({"file": "", "model": m, "L": 12, "rep": 0, "warmup": 20, "steps": 40, "seed": 1,
                  "interventions": m == "btw"}) for m in args.models])


if __name__ == "__main__":
    main()
