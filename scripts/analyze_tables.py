#!/usr/bin/env python3
"""Compute the manuscript tables from the archives; nothing is simulated.

  I     trigger-conditioned averages       V     border sites that lost or gained grains
  II    stopping-rim nulls, triggers       VI    conditional exponent gamma(L)
  III   trigger-conditioned beta_A         VII   first waves
  IV    four-model comparison
  audit  measured topplings of the drop site against the exact Green's function
  text   most numbers quoted in the text and captions but not in a table
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile.archive import fmt, select
from sandpile.stats import mean_std, replicate_exponent

DASH = "—"


class Data:
    """Archives of one directory, read on first use."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self._loaded = {}

    def _load(self, name):
        if name not in self._loaded:
            shared, records = archive.load_archive(os.path.join(self.data_dir, name))
            self._loaded[name] = shared, {k: archive.current_layout(r) for k, r in records.items()}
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
        """{L: {rep: scalar array}}; columns are listed in `run_scaling` and `run_kms`."""
        name = archive.KMS if model.startswith("kms") else archive.SCALING
        return select(self.records(name), model, "scalars")


def ratio(by_L, num, den):
    """{L: {rep: s[num] / s[den]}} from scalar arrays.

    The column numbers are listed in the docstrings of `run_scaling` and `run_kms`.
    """
    return {L: {r: s[num] / max(s[den], 1.0) for r, s in reps.items()} for L, reps in by_L.items()}


def exponent(values):
    """(mean, Std) over replicates of the scaling exponent in L."""
    return mean_std(replicate_exponent(values)[0])


def percent(pair, spec):
    """`fmt` with a percent sign, unless the value is undefined."""
    text = fmt(pair, spec)
    return text if text == "--" else text + "%"


def pooled(records, field):
    """Sum of one field over replicates."""
    return np.sum([r[field] for r in records.values()], axis=0)


def dashes(text):
    """Replace the '--' of an undefined value by a dash."""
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
    kms = data.records(archive.KMS)
    beta = [stats.trigger_conditioned_beta(trig) for trig in (
        {L: {r: d["trig_n3"] for r, d in reps.items()} for L, reps in data.rim_records("btw").items()},
        select(kms, "kms_undir", "trig_nc"), select(kms, "kms_dir", "trig_nc"))]
    rows = [[label] + [fmt(b[key]) for b in beta] for key, label in (
        ("all", "All"), ("c", "C"), ("s0", "S_0"), ("s0_reweighted", "S_0, reweighted"))]
    return "Trigger-conditioned beta_A", [(["Triggers", "BTW", "kms_undir", "kms_dir"], rows)]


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
            static_cell = f"Broad (tau_c = {tau:.2f})"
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
            static_cell, percent(r.phi_obs, ".2f"), fmt(r.eta_rim),
            fmt(r.or_mh, ".2f"), f"{p_c:.1f}% vs. {p_s0:.1f}%",
        ])
    names = ("Balanced sites", "alpha", "beta_A", "beta_S", "D_a", "P(max nu > q | |A| >= 100)", "Static P(s)",
             "Rim phi_obs", "Nbhd eta_rim", "Nbhd OR_MH", "P(q > 1): C vs. S_0")
    rows = [[name, *(c[i] for c in columns)] for i, name in enumerate(names)]
    return "Four-model comparison", [(["Observable", "BTW", "kms_undir", "kms_dir", "Manna"], rows)]


def border_shares(reps, kind, base="base", rim="rim"):
    """Observed and matched shares of one border type on the stopping rim in percent, as (mean, Std)."""
    nulls = [stats.border_null(r[base], r[rim], kind) for r in reps]
    return [mean_std([100 * getattr(x, field) for x in nulls]) for field in ("phi_obs", "phi_null")]


def table_5(data):
    """Site types of `run_borders`: 0 = cluster, 1 = S_0 that lost grains, 2 = S_0 that gained grains."""
    rows = []
    for model in ("btw", "kms_undir"):
        for i, (L, reps) in enumerate(select(data.records(archive.BORDERS), model).items()):
            reps = list(reps.values())
            p = 100 * np.array([stats.stopping_probabilities(r["reached"], 1) for r in reps])
            rows.append([model if i == 0 else "", str(L)]
                        + [fmt(x, ".2f") for kind in (1, 2) for x in border_shares(reps, kind)]
                        + [fmt(mean_std(x), ".2f") for x in (p[:, 0], p[:, 1], p[:, 0] / p[:, 1])])
    return ("Stopping on S_0 sites that lost or gained grains",
            [(["Model", "L", "lost: phi_obs (%)", "phi_null (%)", "gained: phi_obs (%)", "phi_null (%)",
               "P_stop lost (%)", "P_stop C (%)", "ratio"], rows)])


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


DISTANCES = ("0 (S_0)", "1", "2", "3–4", "5–8", "9–16", "> 16")     # Manhattan distance to S_0


def table_7(data):
    waves = {L: reps for L, reps in select(data.records(archive.RIM_MANNA_WAVE), "btw").items()
             if all("joint_s_d_n3" in r for r in reps.values())}
    if not waves:
        raise FileNotFoundError(f"no first-wave runs in {archive.RIM_MANNA_WAVE}")
    L = max(waves)
    joint = pooled(waves[L], "joint_s_d_n3")                     # host size, distance, n_3, quantity
    part_a = [[d] for d in DISTANCES]
    for k in (2, 3):
        n = joint[:, :, k, 0]
        P, A = 100 * divide(joint[:, :, k, 1], n, 100), divide(joint[:, :, k, 2], n, 100) / 1e3
        part_a[0] += [f"{P[0, 0]:.0f}", f"{A[0, 0]:.0f}", "", ""]
        for d in range(1, len(DISTANCES)):
            part_a[d] += [span(P[1:, d], ".0f")] + [f"{a:.0f}" for a in A[2:, d]]
    J = np.sum(joint, axis=(1, 2))                               # by host size: S_0, two small, two large
    by_cat = np.array([J[0], J[1] + J[2], J[3] + J[4]])
    n, n_multi, A_q1, W1 = by_cat[:, 0], by_cat[:, 1], by_cat[:, 3], by_cat[:, 5]
    mean = W1 / np.maximum(n, 1.0)
    single = A_q1 / np.maximum(n - n_multi, 1.0)
    audit = pooled(waves[L], "audit")
    rows = [["Unconditional <|W1|>", f"{mean[0]:,.0f}"] + [f"{m:,.0f} ({m / mean[0]:.1f}×)" for m in mean[1:]],
            ["Single wave <|W1| | q = 1>"] + [f"{s:,.0f}" for s in single]]
    header = ["d"] + [f"{x}, n3 = {k}" for k in (2, 3) for x in ("P (%)", "A/1000 C_2", "C_3", "C_4")]
    return (f"Host size, distance and first waves in BTW (L = {L}, {int(audit[1]):,} triggers, "
            f"{int(audit[2])} rigidity violations)", [(header, part_a), (["Condition", "S_0", "C_sm", "C_lg"], rows)])


def table_audit(data):
    rows = []
    for model in ("btw", "manna"):
        for L, reps in data.scalars(model).items():
            nu = mean_std([s[4] / max(s[0], 1.0) for s in reps.values()])
            rows.append([model, str(L), fmt(nu, ".4f"), f"{stats.dirichlet_green_core(L):.4f}"])
    return ("Mean topplings of the drop site against the Dirichlet Green's function",
            [(["Model", "L", "<nu_i0>", "G(core)"], rows)])


# ---------------------------------------------------------------------------
# Numbers quoted in the text and captions but not in a table.  Each function returns
# [(quantity, value), ...] for the largest lattice unless the quantity names another.
# ---------------------------------------------------------------------------

def span(values, spec=".2f", scale=1.0):
    """'min–max' of the finite values."""
    v = np.asarray(values, dtype=float) * scale
    v = v[np.isfinite(v)]
    return f"{v.min():{spec}}–{v.max():{spec}}" if v.size else "--"


def divide(a, b, min_count=1):
    """a / b, undefined where b < min_count."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b >= min_count)


def local_slopes(edges, reps):
    """Slopes -d ln P(s) / d ln s of replicate cluster-size histograms, in the first and last fitted decade."""
    return "; ".join(fmt(mean_std([stats.fit_powerlaw_tau(edges, r["csd_counts"], lo, 10 * lo)[0] for r in reps]), ".2f")
                     for lo in (10, 10_000))


def percolation_ratio(edges, reps, seed, s_max, field="csd_counts", L_perc=1024):
    """Cluster-size density over that of site percolation at the same occupation, for s <= s_max.

    Returns {bin center: ratio}; empty if there is no percolation reference.
    """
    centers, widths = stats.bin_centers_and_widths(edges)
    p = np.mean([1.0 - r["snap_stats"][6] / r["snap_stats"][0] for r in reps])
    density = np.mean([r[field] / (np.sum(r[field]) * widths) for r in reps], axis=0)
    x, y = stats.site_percolation_csd(p, edges, seed, L_perc)
    if x is None:
        return {}
    return {v: density[np.argmin(np.abs(centers - v))] / d for v, d in zip(x, y) if v <= s_max}


def matched_odds_ratio(reps, field):
    """(mean, Std) of the odds ratio of q > 1, small/mid clusters against S_0, at matched neighbor count."""
    out = []
    for r in reps:
        s0, c = r[field][0], r[field][1]
        ok = (s0[:, 0] > 0) & (c[:, 0] > 0)
        s0, c = s0[ok], c[ok]
        out.append(stats.mantel_haenszel_or(c[:, 1], c[:, 0] - c[:, 1], s0[:, 1], s0[:, 0] - s0[:, 1]))
    return mean_std(out)


def topplings_per_site(reps):
    """Pooled <S>/<A> of the avalanches with 100 <= A < 300."""
    b = int(np.searchsorted(stats.COARSE_AREA_EDGES, 100))
    t = np.sum([r["coarse_a"] for r in reps], axis=0)[b]
    return f"{divide(t[2], t[1]):.2f}"


def text_scaling(data):
    rows, last = [], {}
    edges = data.shared(archive.SCALING)["fine_area_edges"]
    for model in ("btw", "manna"):
        by_L = data.scalars(model)
        L = max(by_L)
        s = last[model] = np.array(list(by_L[L].values()))
        nu = {k: mean_std([x[4] / x[0] for x in reps.values()])[0] for k, reps in by_L.items()}
        drift = [abs(mean_std([x[29] / x[28] - x[25] / x[24] for x in reps.values()])[0]) for reps in by_L.values()]
        A = select(data.records(archive.SCALING), model, "fine_a")[L]
        tau = [stats.fit_powerlaw_tau(edges, a[:, 0], 100, 0.05 * L * L)[0] for a in A.values()]
        steep = replicate_exponent({k: v for k, v in ratio(by_L, 2, 3).items() if k >= 1024})[0] \
            if sum(k >= 1024 for k in by_L) > 1 else [np.nan]
        rows += [
            (f"{model}: core triggers per run, all L", span([x[1] for r in by_L.values() for x in r.values()], ",.0f")),
            (f"{model}: largest |<nu_i0> / G - 1|, all L",
             f"{100 * max(abs(v / stats.dirichlet_green_core(k) - 1) for k, v in nu.items()):.2f}%"),
            (f"{model}: largest mean half-run height drift", f"{max(drift):.4f}"),
            *((f"{model}: p_trig, L = {k}", fmt(mean_std([x[1] / x[0] for x in by_L[k].values()])))
              for k in sorted({1024, L} & by_L.keys())),
            (f"{model}: P(q > 1)", percent(mean_std(100 * s[:, 17] / s[:, 1]), ".1f")),
            (f"{model}: <A | q = 1>", fmt(mean_std(s[:, 15] / s[:, 14]), ",.0f")),
            (f"{model}: <A | q > 1>", fmt(mean_std(divide(s[:, 18], s[:, 17])), ",.0f")),
            (f"{model}: max nu > q, all avalanches", percent(mean_std(100 * s[:, 7] / s[:, 1]), ".1f")),
            (f"{model}: <max nu / q>, A >= 100", fmt(mean_std(divide(s[:, 12], s[:, 10])), ".2f")),
            (f"{model}: tau_a on [100, 0.05 N]", fmt(mean_std(tau))),
            (f"{model}: <S>/<A> at A = 100–300",
             topplings_per_site(select(data.records(archive.SCALING), model)[L].values())),
            (f"{model}: D_s", fmt(exponent(ratio(by_L, 22, 2)))),
            (f"{model}: alpha, L >= 1024", fmt(mean_std(steep))),
        ]
    s = last["btw"]
    rows.append(("btw: <h>", fmt(mean_std((s[:, 25] + s[:, 29]) / s[:, 0]))))
    b, m = last["btw"].mean(axis=0), last["manna"].mean(axis=0)
    sc = {model: data.scalars(model) for model in last}
    means = {(model, n): {L: mean_std(v.values())[0] for L, v in ratio(sc[model], n, 1).items()}
             for model in last for n in (2, 4)}
    rows += [("Manna / BTW: " + label, span([means["manna", n][L] / means["btw", n][L] for L in means["btw", n]]))
             for label, n in (("<q>, all L", 4), ("<S>, all L", 2))]
    rows += [("BTW / Manna: <A>", f"{b[3] / b[1] / (m[3] / m[1]):.1f}"),
             ("Manna / BTW: <S>/<A>", f"{m[2] / m[3] / (b[2] / b[3]):.1f}")]
    return rows


def text_static(data):
    records, edges = data.records(archive.STATIC_CSD), data.shared(archive.STATIC_CSD)["csd_edges"]
    btw, manna = select(records, "btw"), select(records, "manna")
    L = max(btw)
    rows = [("btw: tau_c on [10, 0.01 N]", fmt(mean_std(
        [stats.fit_powerlaw_tau(edges, r["csd_counts"], 10, 0.01 * L * L)[0] for r in btw[L].values()])))]
    p = np.mean([1.0 - r["snap_stats"][6] / r["snap_stats"][0] for r in manna[L].values()])
    ratio_s = percolation_ratio(edges, list(manna[L].values()), 202699, 45)
    return rows + [
        ("btw: tau_c, s = 10–100; 10^4–10^5", local_slopes(edges, btw[L].values())),
        ("largest cluster in any snapshot: btw; manna, all L", "; ".join(
            f"{max(r['snap_stats'][5] for reps in by_L.values() for r in reps.values()):,.0f}" for by_L in (btw, manna))),
        ("manna: cluster-site density p", f"{p:.3f}"),
        ("manna / percolation, s = 23–33; 34–49", "; ".join(f"{v:.2f}" for s, v in ratio_s.items() if s > 23)),
        ("manna / percolation, s = 1–10", span([v for s, v in ratio_s.items() if s <= 10])),
    ]


def text_rims(data):
    rows = []
    nulls = ("h", "hn3", "hsnn", "hh5")
    for model in ("btw", "manna"):
        by_L = data.rim_records(model)
        rows += [
            (f"{model}: core triggers per run, all L",
             span([np.sum(r["trig_n3"][:, :, 0]) for reps in by_L.values() for r in reps.values()], ",.0f")),
        ]
        t = pooled(by_L[max(by_L)], "trig_n3")
        P, n = divide(t[..., 1], t[..., 0]), t[..., 0]
        rows += [(f"{model}: P(q > 1) at n_3 = {k}", f"{100 * t[:, k, 1].sum() / max(n[:, k].sum(), 1):.1f}%") for k in (0, 4)]
        if model == "btw":
            rows += [("btw: P(q > 1), clusters / S_0 at n_3 = 1–3", span(divide(P[1:], P[0], 1e-9)[:, 1:4], ".1f")),
                     ("btw: triggers on S_0 at n_3 = 4", f"{n[0, 4]:,.0f}")]
        else:
            res = [stats.summarize_nulls([(r[f"base_{m}"], r[f"rimt_{m}"]) for r in reps.values()])
                   for reps in by_L.values() for m in nulls]
            rows += [("manna: E_rim, all nulls and L", span([r.E_rim[0] for r in res])),
                     ("manna: eta_rim, all nulls and L", span([r.eta_rim[0] for r in res], ".3f")),
                     ("manna: OR, all nulls and L", span([r.or_mh[0] for r in res])),
                     ("manna: <A> by trigger category", span(divide(t[..., 2].sum(1), n.sum(1)), ",.0f")),
                     ("manna: odds ratio of q > 1, C_sm / S_0 at matched n_3, each L", "; ".join(
                         fmt(matched_odds_ratio(reps.values(), "trig_n3"), ".2f") for reps in by_L.values()))]
    return rows


def text_distance(data):
    by_L = select(data.records(archive.DISTANCE), "btw", "trig_dist")
    overall = {L: {r: t[..., 2].sum() / t[..., 0].sum() for r, t in reps.items()} for L, reps in by_L.items()}
    rows = [("beta_A, all triggers", fmt(exponent(overall), ".2f")),
            ("beta_A at d = 0", fmt(stats.distance_exponent(by_L, 0), ".2f"))]
    rows += [(f"beta_A at d = {d}, L <= 512; L >= 512", "; ".join(
        fmt(stats.distance_exponent(by_L, column, *sizes), ".2f") for sizes in ((0, 512), (512,))))
        for column, d in ((1, "1"), (5, "9–16"))]
    for n3, label in ((None, "all triggers"), (2, "n_3 = 2"), (3, "n_3 = 3")):
        c = stats.distance_collapse(by_L, n3)
        rows += [(f"collapse, {label}: x", fmt(c["x"], ".2f")),
                 (f"collapse, {label}: chi^2 / dof; scatter; scatter at x = 0",
                  f"{c['chi2']:.0f} / {c['dof']}; {100 * c['scatter']:.0f}%; {100 * c['scatter_0']:.0f}%")]
    for L in (min(by_L), max(by_L)):
        n = np.sum(list(by_L[L].values()), axis=0)[..., 0].sum(axis=1)
        rows.append((f"L = {L}: share of triggers at d = 0; d > 16", f"{100 * n[0] / n.sum():.1f}%; {100 * n[-1] / n.sum():.1f}%"))
    return rows


def text_first_wave(data):
    waves = select(data.records(archive.RIM_MANNA_WAVE), "btw", "joint_s_d_n3")
    if not waves:
        raise FileNotFoundError(f"no first-wave runs in {archive.RIM_MANNA_WAVE}")
    J = np.sum(list(waves[max(waves)].values()), axis=0)
    N = J[2:, :, 3, 0]
    rows = [("n_3 = 3, d = 1–2: N, C_2–C_4", span(N[:, 1:3], ",.0f"))]
    c = np.array([J[0], J[1] + J[2], J[3] + J[4]]).sum(axis=1)
    W = divide(c[..., 5], c[..., 0])
    rows += [(f"<|W1|>, {name} / S_0 at n_3 = 1–3", span((W[i] / W[0])[1:4], ".1f")) for i, name in ((1, "C_sm"), (2, "C_lg"))]
    rows.append(("<|W1| | q > 1> in C_lg", f"{divide(c[2, :, 6].sum(), c[2, :, 1].sum()):,.0f}"))
    return rows


def text_kms(data):
    rows, means = [], {}
    edges = data.shared(archive.KMS)["csd_edges"]
    for model in ("kms_undir", "kms_dir"):
        by_L = select(data.records(archive.KMS), model)
        L = max(by_L)
        reps = list(by_L[L].values())
        s, snap = np.array([r["scalars"] for r in reps]), np.array([r["snap_stats"] for r in reps])
        core = {k: mean_std([r["snap_stats"][7] / r["snap_stats"][0] for r in v.values()]) for k, v in by_L.items()}
        spread = {k: {r: d["snap_stats"][3] / max(d["snap_stats"][2], 1) for r, d in v.items()} for k, v in by_L.items()}
        nulls = [stats.summarize_nulls([(r["base_slnc"], r["rimt_slnc"]) for r in v.values()]) for v in by_L.values()]
        drift = [mean_std([d["scalars"][22] / d["scalars"][21] - d["scalars"][20] / d["scalars"][19] for d in v.values()])[0]
                 for v in by_L.values()]
        t = pooled(by_L[L], "trig_nc")
        P, A = divide(t[..., 1], t[..., 0]), divide(t[..., 2], t[..., 0])
        rows += [
            (f"{model}: <S>", fmt(mean_std(s[:, 2] / s[:, 1]), ",.0f")),
            (f"{model}: <q>", fmt(mean_std(s[:, 4] / s[:, 1]))),
            (f"{model}: <max nu / q>, A >= 100", fmt(mean_std(divide(s[:, 11], s[:, 9])), ".1f")),
            (f"{model}: E_rim; eta_rim; OR; coverage in %, all L", "; ".join(
                (span([r.E_rim[0] for r in nulls]), span([r.eta_rim[0] for r in nulls], ".3f"),
                 span([r.or_mh[0] for r in nulls]),
                 span([r.coverage[0] for r in nulls], ".1f")))),
            (f"{model}: largest mean half-run drift of <h/H>", f"{np.max(np.abs(drift)):.4f}"),
            (f"{model}: <S>/<A> at A = 100–300", topplings_per_site(reps)),
        ]
        if model == "kms_undir":             # the directed model has no power-law clusters
            tau = [stats.fit_powerlaw_tau(edges, r["csd_counts"], 10, 0.01 * L * L)[0] for r in reps]
            rows += [(f"{model}: tau_c on [10, 0.01 N]", fmt(mean_std(tau))), (f"{model}: D_c", fmt(exponent(spread))),
                     (f"{model}: tau_c, s = 10–100; 10^4–10^5", local_slopes(edges, reps)),
                     (f"{model}: <h/H> on clusters; on S_0", "; ".join(fmt(mean_std(s[:, i + 1] / s[:, i])) for i in (23, 25))),
                     (f"{model}: core S_0 fraction, L = {min(by_L)}; {L}", f"{fmt(core[min(by_L)])}; {fmt(core[L])}")]
            rows += [(f"{model}: {label}, clusters / S_0 at n_crit = 1–3", span(divide(x[1:], x[0], 1e-9)[:, 1:4], ".1f"))
                     for label, x in (("P(q > 1)", P), ("<A>", A))]
        else:
            single = [stats.eval_conditioned_null(r["base_slnc"], r["rimt_slnc"]).or_mh for v in by_L.values() for r in v.values()]
            rows += [
                (f"{model}: cluster-site density p", fmt(mean_std(1 - snap[:, 6] / snap[:, 0]))),
                (f"{model}: odds ratio of q > 1, C_sm / S_0 at matched n_crit, each L", "; ".join(
                    fmt(matched_odds_ratio(v.values(), "trig_nc"), ".2f") for v in by_L.values())),
                (f"{model}: runs with rim OR > 1", f"{np.sum(np.array(single) > 1)} of {len(single)}"),
                (f"{model} / percolation, s = 1–10", span(list(percolation_ratio(edges, reps, 98765, 10).values()))),
            ]
        means[model] = s[:, 1:4].mean(axis=0)            # triggers, S, A
    u, d = means["kms_undir"], means["kms_dir"]
    rows += [("kms_undir / kms_dir: <A>", f"{u[2] / u[0] / (d[2] / d[0]):.1f}"),
             ("kms_dir / kms_undir: <S>/<A>", f"{d[1] / d[2] / (u[1] / u[2]):.1f}")]
    return rows


def text_mosaic(data):
    blocks = {L: np.sum(reps[0], axis=0) for L, reps in select(data.records(archive.MOSAIC), "btw", "blk_host").items()}
    b = np.array(list(blocks.values()))
    return [("btw: <h> on clusters, all L", span(b[:, 3] / b[:, 2])), ("btw: <h> on S_0, all L", span(b[:, 1] / b[:, 0])),
            ("btw: |A n C| / |C|, A and |C| >= 0.01 N, all L", span(100 * divide(b[:, 5], b[:, 4]), ".0f") + "%")]


def text_snapshots(data):
    rows = []
    for model in ("btw", "manna"):
        z = data.shared(archive.SNAPSHOT[model])
        size, toppled = z["size_pre"], z["nu_map"] > 0
        L = size.shape[0]
        host = (z["cid_pre"] == z["init_cid"]) & (z["init_cid"] > 0)
        s0, core = size == 0, slice(L // 4, 3 * L // 4)
        rim = np.sum(z["rim_mask"].astype(bool) & s0) / np.sum(z["rim_mask"])
        # S_0 share expected from the rim heights and the S_0 fraction of core sites at each height
        on_rim, h = z["rim_mask"].astype(bool), z["x_pre"]
        chance = sum(np.sum(on_rim & (h == k)) * np.mean(s0[core, core][h[core, core] == k])
                     for k in range(4) if np.any(on_rim & (h == k))) / np.sum(on_rim)
        rows += [(f"{model}: L; |C_host|; |A|; q", f"{L}; {int(z['s_init']):,}; {int(z['area']):,}; {int(z['q_root'])}"),
                 (f"{model}: largest cluster", f"{size.max():,}"),
                 (f"{model}: |A n C_host| / |A|", f"{100 * np.sum(toppled & host) / np.sum(toppled):.1f}%"),
                 (f"{model}: S_0 share of the rim; ratio to the core", f"{100 * rim:.1f}%; {rim / np.mean(s0[core, core]):.2f}"),
                 (f"{model}: S_0 share of the rim over height-matched chance", f"{rim / chance:.2f}")]
    return rows


def text_borders(data):
    rows, edges = [], data.shared(archive.BORDERS)["age_edges"]
    for model in ("btw", "kms_undir"):
        by_L = {L: list(reps.values()) for L, reps in select(data.records(archive.BORDERS), model).items()}
        for L in (min(by_L), max(by_L)):
            reps = by_L[L]
            share = [100 * np.sum(r["base"][:, :, 2]) / np.sum(r["base"][:, :, 1:3]) for r in reps]
            rows.append((f"{model}, L = {L}: S_0 sites that gained grains", percent(mean_std(share), ".1f")))
            for label, kinds in (("clusters", [0]), ("S_0", [1, 2])):
                age = [stats.median_age(np.sum(r["ages"][kinds], axis=0), edges) for r in reps]
                rows.append((f"{model}, L = {L}: median age, {label}", fmt(mean_std(age), ".1f")))
        gained = [np.divide(*stats.stopping_probabilities(r["reached"], 2)) for L in by_L for r in by_L[L]]
        by_size = np.mean(np.reshape(gained, (len(by_L), -1)), axis=1)
        rows.append((f"{model}: P_stop, S_0 that gained grains / clusters, all L", span(by_size, ".1f")))
        for label, kinds in (("clusters", [0]), ("S_0", [1, 2])):
            ages = {L: {i: stats.median_age(np.sum(r["ages"][kinds], axis=0), edges) for i, r in enumerate(reps)}
                    for L, reps in by_L.items()}
            rows.append((f"{model}: exponent of the median age in L, {label}", fmt(exponent(ages), ".2f")))
        if model == "btw":
            share, coverage = [], []
            for L, reps in by_L.items():
                site = [stats.border_null(np.sum(r["base"], axis=1), np.sum(r["rim"], axis=1), 1) for r in reps]
                box = [stats.border_null(r["base_box"], r["rim_box"], 1) for r in reps]
                share.append(100 * (1 - np.mean([x.delta_phi for x in box]) / np.mean([x.delta_phi for x in site])))
                coverage.append(100 * np.mean([x.coverage for x in box]))
                rows.append((f"btw, L = {L}: lost grains, E_rim at matched 3 x 3 heights",
                             fmt(mean_std([x.E_rim for x in box]), ".2f")))
            rows += [("btw: excess of lost-grain sites explained by 3 x 3 heights, by L", "; ".join(f"{x:.0f}%" for x in share)),
                     ("btw: rim sites covered by the 3 x 3 strata, all L", span(coverage, ".1f") + "%")]
    return rows


def text_mechanisms(data):
    # Exact probability that two independent sums of four weights, uniform on {1, 2, 3, 4}, are equal
    counts = np.ones(1, dtype=np.int64)
    for _ in range(4):
        counts = np.convolve(counts, [0, 1, 1, 1, 1])
    rows = [("kms_dir: P(H = H'), exact", f"{np.sum(counts ** 2):,} / {np.sum(counts) ** 2:,}")]
    for model in ("manna", "kms_dir"):
        by_L = select(data.records(archive.MECHANISMS), model)
        for L in by_L if model == "manna" else (max(by_L),):
            reps = list(by_L[L].values())
            rows.append((f"{model}, L = {L}: toppled sites with unchanged height", percent(
                mean_std([100 * r["unchanged"][1] / r["unchanged"][0] for r in reps]), ".1f")))
    # Tracked clusters of different avalanches may touch in Manna; merging them gives the clusters of all C sites.
    edges, manna = data.shared(archive.MECHANISMS)["csd_edges"], select(data.records(archive.MECHANISMS), "manna")
    M = max(manna)
    manna = list(manna[M].values())
    for label, field in (("clusters as tracked", "csd_counts"), ("touching clusters merged", "csd_merged")):
        ratio_s = percolation_ratio(edges, manna, 202670, 10, field, M)
        rows.append((f"manna, L = {M}, {label}: ratio to percolation, s = 1–10", span(list(ratio_s.values()))))
    tracked, merged = (np.sum([r[field] for r in manna], axis=0) for field in ("csd_counts", "csd_merged"))
    kept = np.sum(merged) / np.sum(tracked)
    large = (edges[:-1] > 10) & (edges[:-1] < 50)
    rows += [(f"manna, L = {M}: clusters lost by merging", f"{100 * (1 - kept):.1f}%"),
             (f"manna, L = {M}: increase of P(s) by merging, s = 11–49",
              span(100 * (divide(merged, tracked)[large] / kept - 1), ".0f") + "%")]
    for label, field, k in (("cluster sites that are balanced", "cluster_sites", 1),
                            ("all sites that are balanced", "all_sites", 1),
                            ("most-toppled sites with H' > H", "top_site", 2),
                            ("all sites with H' > H", "all_sites", 2)):
        rows.append((f"kms_dir, L = {L}: {label}", percent(
            mean_std([100 * divide(r[field][k], r[field].sum()) for r in reps]), ".1f")))
    return rows


TEXT = {"Scaling (ensemble 1)": text_scaling, "Static clusters (ensemble 2)": text_static,
        "Rims and triggers (ensemble 3)": text_rims, "Distance to S_0 (ensemble 3)": text_distance,
        "Host size, distance and first waves (ensemble 4)": text_first_wave, "KMS (ensemble 5)": text_kms,
        "Mosaic (ensemble 6)": text_mosaic, "Snapshots (ensemble 6)": text_snapshots,
        "Mechanisms (auxiliary runs)": text_mechanisms, "Borders (border runs)": text_borders}


def table_text(data):
    parts = []
    for title, section in TEXT.items():
        try:
            parts.append(([title, "Value"], section(data)))
        except FileNotFoundError as err:
            print(f"\n{title} skipped: {err}", file=sys.stderr)
    return "Numbers quoted in the text and captions", parts


TABLES = {"I": table_1, "II": table_2, "III": table_3, "IV": table_4, "V": table_5, "VI": table_6, "VII": table_7,
          "audit": table_audit, "text": table_text}


def print_table(name, title, parts):
    heading = title if name in ("audit", "text") else f"Table {name}. {title}"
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
