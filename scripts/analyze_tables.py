#!/usr/bin/env python3
"""Compute the manuscript tables from the archives; nothing is simulated.

  I     trigger-conditioned averages       V     weight counts c_k (exact)
  II    stopping-rim nulls, triggers       VI    conditional exponent gamma(L)
  III   counterfactuals of beta_A          VII   first waves
  IV    four-model comparison              VIII  S_0 height interventions
  audit  measured topplings of the drop site against the exact Green's function
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.archive import fmt, select
from sandpile.dynamics import INTERV_NAMES
from sandpile.stats import mean_std, replicate_exponent

DASH = "—"


class Data:
    """Archives of one directory, read on first use."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self._loaded = {}

    def _load(self, name):
        if name not in self._loaded:
            self._loaded[name] = archive.load_archive(os.path.join(self.data_dir, name))
        return self._loaded[name]

    def records(self, name):
        return self._load(name)[1]

    def shared(self, name):
        return self._load(name)[0]

    def rim_records(self, model):
        """Neighborhood-null records {L: {rep: record}} of BTW or Manna at all sizes."""
        first = archive.RIM_BTW if model == "btw" else archive.RIM_MANNA_WAVE
        records = dict(self.records(first))
        if os.path.exists(os.path.join(self.data_dir, archive.RIM_2048)):
            records.update(self.records(archive.RIM_2048))
        return select({k: r for k, r in records.items() if "base_h" in r}, model)

    def scalars(self, model):
        name = archive.KMS if model.startswith("kms") else archive.SCALING
        return select(self.records(name), model, "scalars")


def ratio(by_L, num, den):
    """{L: {rep: s[num] / s[den]}} from scalar arrays."""
    return {L: {r: s[num] / max(s[den], 1.0) for r, s in reps.items()} for L, reps in by_L.items()}


def exponent(values):
    return mean_std(replicate_exponent(values)[0])


def percent(pair, spec):
    text = fmt(pair, spec)
    return text if text == "--" else text + "%"


def pooled(records, field):
    return np.sum([r[field] for r in records.values()], axis=0)


def dashes(text):
    return DASH if text == "--" else text


# ---------------------------------------------------------------------------
# Tables.  Each returns (title, [(header, rows), ...]).
# ---------------------------------------------------------------------------

def table_1(data):
    rows, Ls = [], []
    for model, name in (("btw", "BTW"), ("manna", "Manna")):
        sc = data.scalars(model)
        Ls = sorted(set(Ls) | set(sc))
        for i, (label, num, den, spec) in enumerate((
            ("<S|trig>", 2, 1, ",.0f"), ("<|A||trig>", 3, 1, ",.0f"), ("<S>/<|A|>", 2, 3, ".2f"), ("<q|trig>", 4, 1, ".3f"),
        )):
            values = ratio(sc, num, den)
            rows.append([name if i == 0 else "", label] + [fmt(mean_std(values[L].values()), spec) for L in sorted(sc)])
    return "Averages over core triggers", [(["Model", "Quantity"] + [f"L = {L}" for L in Ls], rows)]


def table_2(data):
    by_L = data.rim_records("btw")
    L_max = max(by_L)
    labels = {"h": "h", "hn3": "(h, n3)", "hsnn": "(h, Snn)", "hh5": "(h, H5x5)"}
    rows = []
    for L, reps in by_L.items():
        for null in labels if L == L_max else ("h", "hh5"):
            r = stats.summarize_nulls([(d[f"base_{null}"], d[f"rimt_{null}"]) for d in reps.values()])
            rows.append([str(L) if null == "h" else "", labels[null], fmt(r.phi_obs, ".2f"), fmt(r.phi_null, ".2f"),
                         fmt(r.E_rim), fmt(r.delta_phi, "+.2f"), fmt(r.eta_rim), fmt(r.or_mh, ".2f"),
                         f"{r.coverage[0]:.1f}"])
    part_a = (["L", "Null", "phi_obs (%)", "phi_null (%)", "E_rim", "dphi (pp)", "eta_rim", "OR_MH", "coverage (%)"], rows)

    n3, h5 = pooled(by_L[L_max], "trig_n3"), pooled(by_L[L_max], "trig_h5")

    def cells(t):
        """P(q > 1) and mean area of the three categories; t[category] = (n, n(q > 1), sum A)."""
        some = [t[c, 0] > 0 for c in range(3)]
        return ([f"{100 * t[c, 1] / t[c, 0]:.1f}%" if some[c] else DASH for c in range(3)]
                + [f"{t[c, 2] / t[c, 0]:,.0f}" if some[c] else DASH for c in range(3)])

    rows = [["All", "Uncond."] + cells(np.sum(n3[:, :, :3], axis=1))]
    # S_0 averages reweighted to the H5x5 distribution of large-cluster triggers
    ok = (h5[0, :, 0] >= 50) & (h5[2, :, 0] >= 50)
    if np.any(ok):
        w = h5[2, ok, 0]
        std = [[np.sum(w * h5[c, ok, k] / h5[c, ok, 0]) / np.sum(w) for c in (0, 2)] for k in (1, 2)]
        rows.append(["H5x5-std.", "Shared", f"{100 * std[0][0]:.1f}%", DASH, f"{100 * std[0][1]:.1f}%",
                     f"{std[1][0]:,.0f}", DASH, f"{std[1][1]:,.0f}"])
    for k in range(1, 5):
        rows.append(["Matched n3" if k == 1 else "", f"n3 = {k}"] + cells(n3[:, k, :3]))
    part_b = (["Stratum", "Group", "P S_0", "P C_sm", "P C_lg", "<|A|> S_0", "<|A|> C_sm", "<|A|> C_lg"], rows)
    n = int(np.sum(n3[:, :, 0]))
    return (f"BTW stopping-rim nulls (|A| >= 0.01 L^2) and trigger conditioning (L = {L_max}, {n:,} triggers)",
            [part_a, part_b])


def table_3(data):
    manna = exponent(ratio(data.scalars("manna"), 3, 1))
    kms_dir = exponent(ratio(data.scalars("kms_dir"), 3, 1))
    kms = data.records(archive.KMS)
    results = {}
    for model, trig, ref in (
        ("btw", {L: {r: d["trig_n3"] for r, d in reps.items()} for L, reps in data.rim_records("btw").items()}, manna),
        ("kms_undir", select(kms, "kms_undir", "trig_nc"), kms_dir),
        ("kms_dir", select(kms, "kms_dir", "trig_nc"), kms_dir),
    ):
        results[model] = stats.beta_decomposition(trig, ref)[0]
    rows = []
    for key, label in (
        ("all", "Observed (all triggers)"), ("c", "C-triggered (all C)"), ("s0", "S_0-triggered"),
        ("s0_reweighted", "S_0 reweighted by n3 / n_crit"), ("cf1", "CF-1: replace P(q > 1 | C)"),
        ("cf2", "CF-2: replace <|A| | q, C>"),
    ):
        row = [label]
        for model in ("btw", "kms_undir"):
            beta, gap = results[model][key]
            row += [fmt(beta), "100%" if key == "all" else DASH if key == "c" else dashes(percent(gap, ".0f"))]
        rows.append(row + [fmt(results["kms_dir"][key][0])])
    return (f"Counterfactuals of beta_A (references: Manna {fmt(manna)}, kms_dir {fmt(kms_dir)})",
            [(["Stratum", "BTW beta_A", "BTW gap", "undir beta_A", "undir gap", "dir beta_A"], rows)])


def table_4(data):
    models = ("btw", "kms_undir", "kms_dir", "manna")
    columns = []
    for model in models:
        kms, balanced = model.startswith("kms"), model in ("btw", "kms_undir")
        sc = data.scalars(model)
        # Scalar columns: triggers with |A| >= 100, those violating max nu <= q, and sums of A^2.
        n100, viol, A2 = (9, 10, 17) if kms else (10, 11, 20)
        L = max(sc)
        violations = mean_std([100.0 * s[viol] / max(s[n100], 1.0) for s in sc[L].values()])
        if kms:
            bal = f"{100.0 * np.mean([s[27] for s in sc[L].values()]):.{0 if balanced else 1}f}%"
        else:
            bal = "100%" if balanced else "0% (annealed)"

        static = select(data.records(archive.KMS if kms else archive.STATIC_CSD), model)
        reps = static[max(static)].values()
        if balanced:
            edges = data.shared(archive.KMS if kms else archive.STATIC_CSD)["csd_edges"]
            tau = mean_std([stats.fit_powerlaw_tau(edges, r["csd_counts"], 10.0, max(50.0, 0.01 * max(static) ** 2))[0]
                            for r in reps])[0]
            static_cell = f"PL (tau_c = {tau:.2f})"
        else:
            s_max = np.mean([r["snap_stats"][4] / max(r["snap_stats"][0], 1.0) for r in reps])
            static_cell = f"Perc. (<s_max> = {s_max:.0f})"

        rim = select(data.records(archive.KMS), model) if kms else data.rim_records(model)
        null = "slnc" if kms else "hn3"
        reps = rim[max(rim)]
        r = stats.summarize_nulls([(d[f"base_{null}"], d[f"rimt_{null}"]) for d in reps.values()])
        trig = np.sum(pooled(reps, "trig_nc" if kms else "trig_n3")[:, :, :2], axis=1)
        p_s0, p_c = (100.0 * trig[c, 1] / max(trig[c, 0], 1.0) for c in (0, 2 if balanced else 1))
        columns.append([
            bal, fmt(exponent(ratio(sc, 2, 3))), fmt(exponent(ratio(sc, 3, 1))), fmt(exponent(ratio(sc, 2, 1))),
            fmt(exponent(ratio(sc, A2, 3))),
            f"{violations[0]:.2f}%" if balanced else percent(violations, ".1f"),
            static_cell, percent(r.phi_obs, ".2f"), fmt(r.E_rim, ".2f" if balanced else ".3f") + "×",
            fmt(r.or_mh, ".2f"), f"{p_c:.1f}% vs. {p_s0:.1f}%",
        ])
    names = ("Balanced sites", "alpha", "beta_A", "beta_S", "D_a", "P(max nu > q | |A| >= 100)", "Static P(s)",
             "Rim phi_obs", "Nbhd E_rim", "Nbhd OR_MH", "P(q > 1): C vs. S_0")
    rows = [[name, *(c[i] for c in columns)] for i, name in enumerate(names)]
    return "Four-model comparison", [(["Observable", "BTW", "kms_undir", "kms_dir", "Manna"], rows)]


def table_5(_data):
    counts = np.ones(1, dtype=np.int64)
    for _ in range(4):                                   # four weights, uniform on {1, 2, 3, 4}
        counts = np.convolve(counts, [0, 1, 1, 1, 1])
    ks = range(4, 17)
    return "Weight configurations giving H = k", [(["k"] + [str(k) for k in ks], [["c_k"] + [str(counts[k]) for k in ks]])]


def table_6(data):
    rows, Ls, notes = [], [], []
    for model in ("btw", "kms_undir", "kms_dir", "manna"):
        kms = model.startswith("kms")
        records = select(data.records(archive.KMS if kms else archive.SCALING), model)
        Ls = sorted(set(Ls) | set(records))
        tau = exponent(ratio(data.scalars(model), 3, 1))

        def gamma(field, lo, hi):
            cells = []
            for L, reps in records.items():
                fits = [stats.fit_conditional_SA(r[field], lo(L * L), hi(L * L), 10 if kms else 20)[0]
                        for r in reps.values()]
                cells.append(dashes(fmt(mean_std(fits))))
            return cells

        def upper(field):
            return gamma(field, lambda N: 0.01 * N, lambda N: 0.25 * N)

        bulk = gamma("coarse_a", lambda N: min(100.0, 0.01 * N), lambda N: max(500.0, 0.05 * N))
        # tau_a = 2 - beta_A / 2 for each replicate
        rows.append([model, "Bulk", *bulk, fmt((2.0 - 0.5 * tau[0], 0.5 * tau[1]))])
        rows.append(["", "Upper", *upper("coarse_a" if kms else "fine_a"), ""])
        if not kms:
            notes.append([model, "Upper, coarse bins", *upper("coarse_a"), ""])
    header = ["Model", "Window"] + [f"L = {L}" for L in Ls] + ["tau_a (mom)"]
    return "Conditional exponent gamma(L)", [(header, rows), (header, notes)]


def table_7(data):
    waves = {L: reps for L, reps in select(data.records(archive.RIM_MANNA_WAVE), "btw").items()
             if all("joint_s_d_n3" in r for r in reps.values())}
    if not waves:
        raise FileNotFoundError(f"no first-wave runs in {archive.RIM_MANNA_WAVE}")
    L = max(waves)
    J = np.sum(pooled(waves[L], "joint_s_d_n3"), axis=(1, 2))    # by host size: S_0, two small, two large
    by_cat = np.array([J[0], J[1] + J[2], J[3] + J[4]])
    n, n_multi, A_q1, W1 = by_cat[:, 0], by_cat[:, 1], by_cat[:, 3], by_cat[:, 5]
    mean = W1 / np.maximum(n, 1.0)
    single = A_q1 / np.maximum(n - n_multi, 1.0)
    audit = pooled(waves[L], "audit")
    rows = [["Unconditional <|W1|>", f"{mean[0]:,.0f}"] + [f"{m:,.0f} ({m / mean[0]:.1f}×)" for m in mean[1:]],
            ["Single wave <|W1| | q = 1>"] + [f"{s:,.0f}" for s in single]]
    return (f"First waves in BTW (L = {L}, {int(audit[1]):,} triggers, {int(audit[2])} rigidity violations)",
            [(["Condition", "S_0", "C_sm", "C_lg"], rows)])


def table_8(data):
    swap, shifted = INTERV_NAMES.index("shuf_S0_rec"), INTERV_NAMES.index("shuf_S0_shift_rec")
    rows = []
    for L, reps in select(data.records(archive.INTERVENTIONS), "btw").items():
        reps = [r for r in reps.values() if r["interv_diag"][0, 0] > 0]
        if not reps:
            continue
        changed = np.mean([100.0 * r["interv_diag"][swap, 2] / r["interv_diag"][swap, 0] for r in reps])
        A = np.array([[r["interv_sums"][m, 1] / r["interv_sums"][m, 7] for r in reps] for m in (swap, shifted)])
        diff = A[0] - A[1]
        t, p = stats.paired_ttest(diff)
        rows.append([
            str(L), f"{changed:.1f}%", f"{fmt(mean_std(A[0]), '.2f')} (±{stats.sem(A[0]):.2f})",
            fmt(mean_std(A[1]), ".2f"), f"{np.mean(diff):+.2f} ± {stats.sem(diff):.2f} (±{mean_std(diff)[1]:.2f})",
            f"{t:+.2f} ({p:.3f})", f"{stats.sign_flip_p(diff):.4f}"])
    return ("S_0 height interventions in BTW",
            [(["L", "S_0 changed", "S_0 swap A/A_ctrl", "Shifted A/A_ctrl", "Difference", "t (p_t)", "p_perm"], rows)])


def table_audit(data):
    rows = []
    for model in ("btw", "manna"):
        for L, reps in data.scalars(model).items():
            nu = mean_std([s[4] / max(s[0], 1.0) for s in reps.values()])
            rows.append([model, str(L), fmt(nu, ".4f"), f"{stats.dirichlet_green_core(L):.4f}"])
    return ("Mean topplings of the drop site against the Dirichlet Green's function",
            [(["Model", "L", "<nu_i0>", "G(core)"], rows)])


TABLES = {"I": table_1, "II": table_2, "III": table_3, "IV": table_4, "V": table_5, "VI": table_6, "VII": table_7,
          "VIII": table_8, "audit": table_audit}


def print_table(name, title, parts):
    heading = title if name == "audit" else f"Table {name}. {title}"
    print("\n" + heading + "\n" + "=" * len(heading))
    for header, rows in parts:
        widths = [max(len(r[i]) for r in [header, *rows] if i < len(r)) for i in range(len(header))]
        for row in [header, ["-" * w for w in widths], *rows]:
            print("  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))).rstrip())
        print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", nargs="+", choices=list(TABLES), default=list(TABLES), help="tables (default: all)")
    p.add_argument("--data-dir", default="data", help="directory of the .npz archives (default: data)")
    args = p.parse_args()
    data = Data(args.data_dir)
    missing = 0
    for name in args.table:
        try:
            result = TABLES[name](data)
        except FileNotFoundError as err:
            print(f"\nTable {name} skipped: {err}", file=sys.stderr)
            missing += 1
            continue
        print_table(name, *result)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
