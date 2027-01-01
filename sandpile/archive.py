"""Reading and writing `.npz` ensemble archives, and running replicate tasks in parallel.

An archive stores each array under `{model}_L{L}_r{rep}_{field}`, plus a few global arrays
such as bin edges.  The mosaic archive has one run per (model, L) and omits `_r{rep}`.
Records are found from these key names, so no pickled data is ever loaded.
"""

import argparse
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager

import numpy as np

try:
    import fcntl
except ImportError:          # Windows: do not run two programs on one archive at a time
    fcntl = None

SIZES = (128, 256, 512, 1024, 2048)
N_REPS = 5

SCALING = "table1_scaling_ensemble.npz"
STATIC_CSD = "fig4_static_csd.npz"
RIM_BTW = "collar_null_interv.npz"           # BTW, L <= 1024, with interventions
RIM_2048 = "nbhd_null_L2048.npz"             # BTW and Manna, L = 2048
RIM_MANNA_WAVE = "review_step2.npz"          # Manna, L <= 1024; BTW first waves, L = 1024
DISTANCE = "fig_beta_dS0.npz"
KMS = "kms_balance_control.npz"
MOSAIC = "realspace_ensemble.npz"
MECHANISMS = "mechanism_checks.npz"          # auxiliary runs of Manna and directed KMS
BORDERS = "border_sites.npz"                # S_0 split by lost and gained grains, ages
SNAPSHOT = {"btw": "btw_snapshot_L1024.npz", "manna": "manna_snapshot_L1024.npz"}

_KEY = re.compile(r"^(btw|manna|kms_undir|kms_dir)_L(\d+)(?:_r(\d+))?_(.+)$")


def load_archive(path):
    """Return (global arrays, {(model, L, rep): {field: value}}).  0-d arrays become scalars."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"archive not found: {path} (set --data-dir)")
    shared, records = {}, {}
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            if key == "records_index":       # redundant; pickled strings in older files
                continue
            value = z[key]
            m = _KEY.match(key)
            if m is None:
                shared[key] = value
                continue
            model, L, rep, field = m.groups()
            records.setdefault((model, int(L), int(rep or 0)), {})[field] = value.item() if value.ndim == 0 else value
    return shared, records


# Archives of the manuscript runs hold these values as columns of larger arrays.
_OLD_LAYOUT = {"interv_area": ("interv_sums", [0, 1, 7]), "blk_host": ("blk_stats", [0, 1, 3, 4, 33, 35])}


def current_layout(record):
    """Copy of `record` with the fields written by the current runners."""
    return {**record, **{new: record[old][:, columns] for new, (old, columns) in _OLD_LAYOUT.items() if old in record}}


def select(records, model, field=None):
    """{L: {rep: record}} for one model, or {L: {rep: record[field]}} where the field exists."""
    out = {}
    for (m, L, rep), rec in sorted(records.items()):
        if m == model and (field is None or field in rec):
            out.setdefault(L, {})[rep] = rec if field is None else rec[field]
    return out


def save_archive(path, shared, records, with_rep=True):
    """Write an archive atomically."""
    arrays = dict(shared)
    index = []
    for (model, L, rep), rec in sorted(records.items()):
        tag = f"{model}_L{L}_r{rep}_" if with_rep else f"{model}_L{L}_"
        index.append(f"{model}:{L}:{rep}" if with_rep else f"{model}:{L}")
        for field, value in rec.items():
            arrays[tag + field] = value
    arrays["records_index"] = np.array(index)
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


@contextmanager
def _locked(path):
    """Hold an exclusive lock on `path`; released even if the program is killed."""
    with open(path + ".lock", "w") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def add_record(path, shared, key, record, with_rep=True):
    """Add one record to the archive on disk.

    The file is read again under a lock, so runners that share an archive can work at the
    same time.
    """
    with _locked(path):
        old_shared, records = load_archive(path) if os.path.exists(path) else ({}, {})
        records[key] = record
        save_archive(path, {**old_shared, **shared}, records, with_rep)


def grid_index(L, sizes=SIZES):
    """Position of L in the manuscript run order (largest first).

    Other sizes get distinct positions far outside the grid, which keeps their seeds apart
    from the archived ones.
    """
    order = sorted(sizes, reverse=True)
    return order.index(L) if L in order else 1000 + L


def default_warmup(L, per_site_row=200):
    """Manuscript warmup in driving steps: max(50 000, per_site_row * L)."""
    return max(50_000, per_site_row * L)


def fmt_time(seconds):
    """Seconds as a short text such as 12.3s, 4m05s or 1h20m."""
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    if seconds < 3600.0:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int(seconds % 3600 // 60):02d}m"


# ---------------------------------------------------------------------------
# Simulation runners
# ---------------------------------------------------------------------------

def runner_parser(description, steps, sizes=SIZES, reps=N_REPS, models=None):
    """Command line shared by all simulation runners."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", default="data", help="directory of the .npz archives")
    p.add_argument("--L", type=int, nargs="+", default=list(sizes), help="lattice sizes")
    if reps is not None:
        p.add_argument("--reps", type=int, default=reps, help="replicates per model and size")
    if models is not None:
        p.add_argument("--models", nargs="+", choices=models, default=list(models))
    p.add_argument("--steps", type=int, default=steps, help="recorded driving steps")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default: manuscript value)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel processes")
    p.add_argument("--overwrite", action="store_true", help="recompute records that already exist")
    return p


CONFIG_FIELDS = ("warmup", "steps", "sample_steps", "n_snapshots", "m_max", "seed")


def run_tasks(worker, tasks, args, shared=None, warm_up=None, with_rep=True):
    """Run `worker(config) -> record` for tasks [(file name, (model, L, rep), config), ...].

    Records are added to the archives in `--data-dir` after each finished run, so an
    interrupted ensemble resumes where it stopped.  Existing records are kept unless
    --overwrite is given; a record with different settings is an error.
    `shared` maps file names to global arrays and `warm_up` compiles the kernels once
    before the worker processes start.
    """
    os.makedirs(args.data_dir, exist_ok=True)
    archives = {}
    pending = []
    for name, key, config in tasks:
        if name not in archives:
            path = os.path.join(args.data_dir, name)
            archives[name] = load_archive(path)[1] if os.path.exists(path) else {}
        old = archives[name].get(key)
        if old is None or args.overwrite:
            pending.append((name, key, config))
            continue
        diff = [f"{f} = {old.get(f, False)} (requested {config.get(f, False)})"
                for f in CONFIG_FIELDS if old.get(f, False) != config.get(f, False)]
        if diff:
            sys.exit(f"{os.path.join(args.data_dir, name)} already holds {key} with {', '.join(diff)}.\n"
                     "Use another --data-dir, or --overwrite to replace it.")

    print(f"{len(tasks)} runs requested, {len(tasks) - len(pending)} already in {args.data_dir}/", flush=True)
    if not pending:
        return
    if warm_up is not None:
        warm_up()

    t0 = time.perf_counter()

    def finish(n, name, key, record):
        add_record(os.path.join(args.data_dir, name), (shared or {}).get(name, {}), key, record, with_rep)
        model, L, rep = key
        print(f"  [{n}/{len(pending)}] {model} L={L} rep={rep}: {fmt_time(record['elapsed'])} "
              f"(total {fmt_time(time.perf_counter() - t0)}) -> {name}", flush=True)

    if args.workers <= 1 or len(pending) == 1:
        for n, (name, key, config) in enumerate(pending, 1):
            finish(n, name, key, timed(worker, config))
        return
    with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as pool:
        futures = {pool.submit(timed, worker, config): (name, key) for name, key, config in pending}
        for n, future in enumerate(as_completed(futures), 1):
            finish(n, *futures[future], future.result())


def timed(worker, config):
    """Run one task and add its settings and wall-clock time to the record."""
    t0 = time.perf_counter()
    record = worker(config)
    stored = {f: config[f] for f in CONFIG_FIELDS if f in config}
    return {**stored, **record, "elapsed": time.perf_counter() - t0}


def fmt(pair, spec=".3f", scale=1.0):
    """Format (mean, Std) as 'mean ± Std', or '--' if undefined."""
    m, s = pair
    if not math.isfinite(m):
        return "--"
    return f"{m * scale:{spec}} ± {s * scale:{spec.lstrip('+')}}"
