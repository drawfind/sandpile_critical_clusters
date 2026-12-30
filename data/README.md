# Simulation data

Output of the runs used in the manuscript. The table under "Tables and figures" in the main
[README](../README.md) lists which archive each table and figure uses, and "Simulations from scratch" gives the
command that creates each one.

Every file is a NumPy `.npz` archive. In the ensemble archives each array is named
`{model}_L{L}_r{replicate}_{field}`; `realspace_ensemble.npz` has one run per model and L and omits
`_r{replicate}`. Arrays without a model prefix, such as bin edges, apply to the whole file. The snapshot files hold
one lattice each, with plain field names.

```python
from sandpile.archive import load_archive

shared, records = load_archive("data/table1_scaling_ensemble.npz")
record = records["btw", 2048, 0]      # model, L, replicate
```

No pickled data is needed. Some files contain a pickled array `records_index`, which only repeats the record names;
`load_archive` ignores it.

## License

Copyright 2026 Heiko Hoffmann. The data files in this directory are licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/)
(CC BY-NC 4.0; [legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode)). Please cite the article when
you use them.
