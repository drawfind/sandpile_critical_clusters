# Persistent critical clusters in two-dimensional sandpiles

Simulation and analysis code for

> H. Hoffmann, *Persistent critical clusters, toppling balance, and avalanche scaling in
> two-dimensional sandpiles* (submitted to Physical Review E).

The code drives four sandpile models on open L × L lattices up to L = 2048 and tracks their
persistent critical clusters, the connected regions that toppled in the same avalanche and
returned to their previous heights. Sites outside every cluster form the set S₀.

| Model | Toppling rule |
|---|---|
| `btw` | uniform Bak–Tang–Wiesenfeld, deterministic, balanced |
| `manna` | Manna with z_c = 4, stochastic, unbalanced |
| `kms_undir` | quenched symmetric bond weights, deterministic, balanced |
| `kms_dir` | quenched directed bond weights, deterministic, unbalanced |

```
sandpile/   rng.py       random number generators
            init.py      initial states (Wilson trees, burning bijection), recurrence tests
            dynamics.py  relaxation kernels, cluster tracking, recording loops
            stats.py     binning, fits, conditioned nulls, significance tests
            plotting.py  figure styling and panels
            archive.py   .npz archives and parallel task runner
scripts/    run_*.py     simulations
            analyze_tables.py, make_figures.py
tests/      figures/      paper/ (LaTeX sources)
data/       simulation output (.npz archives, not included)
```

## Installation

Python 3.12 (tested with 3.12.13 on macOS arm64):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

Run all commands from the repository root. The first run of a simulation compiles its kernels,
which takes up to a minute. After editing `rng.py` or `init.py`, delete the `__pycache__`
directories: Numba does not notice changes in imported modules.

## Tables and figures

The simulation archives (`.npz`) behind the manuscript are not distributed with the code. Create them with the
commands under [Simulations from scratch](#simulations-from-scratch). The scripts below read them from
`data/`, or from the directory given with `--data-dir`. All ensembles together take more than 90 core hours.

```bash
python scripts/analyze_tables.py        # all tables
python scripts/make_figures.py          # all figures, to figures/ (add --pdf for PDF files)
```

One at a time:

```bash
python scripts/analyze_tables.py --table I
python scripts/analyze_tables.py --table II
python scripts/analyze_tables.py --table III
python scripts/analyze_tables.py --table IV
python scripts/analyze_tables.py --table VI
python scripts/analyze_tables.py --table VII
python scripts/analyze_tables.py --table VIII
python scripts/make_figures.py --fig 1
python scripts/make_figures.py --fig 2
python scripts/make_figures.py --fig 3
python scripts/make_figures.py --fig 4
python scripts/make_figures.py --fig 5
```

`--table V` prints the exact weight counts and needs no archive. `--table audit` compares the mean topplings of
the drop site with the Dirichlet Green's function.

| Item | Archives | Command |
|---|---|---|
| Table I | `table1_scaling_ensemble` | `analyze_tables.py --table I` |
| Table II | `collar_null_interv`, `nbhd_null_L2048` | `analyze_tables.py --table II` |
| Table III | `collar_null_interv`, `nbhd_null_L2048`, `kms_balance_control`, `table1_scaling_ensemble` | `analyze_tables.py --table III` |
| Table IV | `table1_scaling_ensemble`, `fig4_static_csd`, `nbhd_null_L2048`, `kms_balance_control` (also reads `collar_null_interv`, `review_step2`) | `analyze_tables.py --table IV` |
| Table V | none | `analyze_tables.py --table V` |
| Table VI | `table1_scaling_ensemble`, `kms_balance_control` | `analyze_tables.py --table VI` |
| Table VII | `review_step2` | `analyze_tables.py --table VII` |
| Table VIII | `interventions_exact` | `analyze_tables.py --table VIII` |
| Fig. 1 | `btw_snapshot_L1024` | `make_figures.py --fig 1` |
| Fig. 2 | `manna_snapshot_L1024` | `make_figures.py --fig 2` |
| Fig. 3 | `table1_scaling_ensemble`, `fig4_static_csd`, `realspace_ensemble`, `collar_null_interv`, `review_step2`, `nbhd_null_L2048` | `make_figures.py --fig 3` |
| Fig. 4 | `fig_beta_dS0`, `table1_scaling_ensemble` | `make_figures.py --fig 4` |
| Fig. 5 | `kms_balance_control` | `make_figures.py --fig 5` |

## Simulations from scratch

The defaults are the manuscript settings (Sec. III A). They are written out here for reference:
five replicates, L = 128–2048, warmup max(50 000, 200 L).

```bash
# Ensemble 1: scaling (table1_scaling_ensemble.npz)
python scripts/run_scaling.py --data-dir data_fresh --L 128 256 512 1024 2048 --reps 5 --steps 300000

# Ensemble 2: static clusters, 20 snapshots per run (fig4_static_csd.npz)
python scripts/run_static_csd.py --data-dir data_fresh --L 128 256 512 1024 2048 --reps 5 --steps 100000 --snapshots 20

# Ensemble 3: stopping-rim nulls, trigger conditioning, interventions
# (collar_null_interv.npz, nbhd_null_L2048.npz, review_step2.npz; interventions with the correct burning test:
# interventions_exact.npz) and distance runs (fig_beta_dS0.npz)
python scripts/run_rim_nulls.py --data-dir data_fresh --L 128 256 512 1024 2048 --reps 5 --steps 200000
python scripts/run_rim_nulls.py --data-dir data_fresh --models btw --L 128 256 512 --reps 5 --steps 200000 --exact-burning
python scripts/run_distance.py --data-dir data_fresh --L 128 256 512 1024 2048 --reps 5 --steps 200000

# Ensemble 4: first waves (review_step2.npz)
python scripts/run_first_wave.py --data-dir data_fresh --L 1024 --reps 5 --steps 200000

# Ensemble 5: KMS balance control (kms_balance_control.npz)
python scripts/run_kms.py --data-dir data_fresh --L 128 256 512 1024 2048 --reps 5 --steps 200000 --m 4 --snapshots 20

# Ensemble 6: mosaic trajectories (realspace_ensemble.npz; Manna warmup max(50 000, 100 L))
# and snapshots ({btw,manna}_snapshot_L1024.npz)
python scripts/run_mosaic.py --data-dir data_fresh --L 128 256 512 1024 2048 --steps 300000 --blocks 20
python scripts/run_snapshots.py --data-dir data_fresh --L 1024 --warmup 204800

python scripts/analyze_tables.py --data-dir data_fresh
python scripts/make_figures.py --data-dir data_fresh --out-dir figures_fresh
```

Finished runs are saved immediately. Repeating a command resumes it, and existing records are
kept unless `--overwrite` is given. For a quick trial use, for example,
`--L 64 128 --reps 2 --steps 20000`.

**Runtime.** Hours per run at L = 2048 (Apple silicon laptop, several runs in parallel), and core
hours for the whole ensemble, as recorded in the manuscript runs:

| Runner | Hours per run, L = 2048 | Core hours, all runs |
|---|---|---|
| `run_scaling.py` | 1.7 (BTW), 2.5 (Manna) | 26 |
| `run_static_csd.py` | 1.1, 1.4 | 14 |
| `run_rim_nulls.py` | 1.5, 1.8 | 20 |
| `run_distance.py` | 0.9 | 5 |
| `run_first_wave.py` | 0.2 (L = 1024) | 1 |
| `run_kms.py` | 1.9 (undirected), 2.1–2.6 (directed) | 25 |
| `run_mosaic.py`, `run_snapshots.py` | not recorded | not recorded |

**Memory.** About 0.5 GB per process at L = 2048. `--workers` sets the number of processes and
defaults to the number of CPU cores, so allow 0.5 GB per core or lower it.

## Reproducibility

- Seeds are fixed by model, L and replicate, so a partial run (say `--L 128`) gives the same records as
  the full grid.
- Tests that compare with the manuscript's archives (every table cell, and bitwise equality of rerun
  L = 128 replicates) are skipped when the archives are not in `data/`. All other tests run without them.
- Ensembles 1–5 use xoshiro256** seeded by splitmix64. Ensemble 6 uses NumPy/Numba generators and
  xorshift128+.
- The manuscript's Manna runs of Ensemble 6 (`realspace_ensemble`, `manna_snapshot_L1024`) can be reproduced only
  statistically: the original program dropped unused random bits at intervals that depended on
  wall-clock time. New Manna runs are repeatable, but `run_snapshots.py` finds a different Manna avalanche
  than Fig. 2.

## Known issues

**Interventions in `collar_null_interv`.** By default `run_rim_nulls.py` uses the burning test of the
original runs. It skips sites that ignite in its first scan when it counts burnt neighbors, and so accepts
forbidden configurations: almost none of the "recurrent" swaps stored there (`interv_*` arrays) are recurrent.
Table VIII is therefore computed from `interventions_exact`, which repeats the runs with the same seeds and a
correct test (`--exact-burning`). The default keeps the old test so that the original runs can be reproduced
bit for bit.
No other table or figure uses the test.

## License and citation

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): it may be used, changed and
shared for noncommercial purposes. Copies must include the license terms (or their URL) and the notice in
[NOTICE](NOTICE). The license does not cover the manuscript in `paper/` or the images in `figures/`.

Required Notice: Copyright 2026 Heiko Hoffmann

```bibtex
@article{Hoffmann_sandpiles,
  author  = {Hoffmann, Heiko},
  title   = {Persistent critical clusters, toppling balance, and avalanche scaling in two-dimensional sandpiles},
  journal = {Physical Review E},
  year    = {to be added},
  doi     = {to be added}
}
```
