#!/usr/bin/env python3
"""Draw the manuscript figures from the archives; nothing is simulated.

  1  btw_snapshot_L1024        2  manna_snapshot_L1024     3  btw_vs_manna_4panel
  4  fig_beta_dS0              5  kms_balance_control
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandpile import archive, stats
from sandpile import plotting as pl
from sandpile.archive import load_archive, select

TAU_FIT_MIN = 10.0             # cluster-size fit window [10, 0.01 L^2]
TAU_FIT_FRACTION = 0.01


# ---------------------------------------------------------------------------
# Figs. 1, 2: snapshots
# ---------------------------------------------------------------------------

def snapshot_figure(data_dir, model):
    with np.load(os.path.join(data_dir, archive.SNAPSHOT[model])) as z:
        snap = {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files}
    L, size, area = snap["L"], snap["size_pre"], int(np.sum(snap["nu_map"] > 0))
    host = (snap["cid_pre"] == snap["init_cid"]) & (snap["init_cid"] > 0)
    s_init = int(np.sum(host))
    contained = 100.0 * int(np.sum((snap["nu_map"] > 0) & host)) / area
    core = slice(L // 4, 3 * L // 4)
    f0 = float(np.mean(size[core, core] == 0))
    rim = snap["rim_mask"].astype(bool)
    rim_s0 = int(np.sum(rim & (size == 0))) / int(np.sum(rim))
    s_max = int(np.max(size))
    counts = rf"$|A_t|={area:,}$, $q={snap['q_root']}$"
    log_max = math.log10(max(s_max, 10))

    if model == "btw":
        titles = (
            rf"(a) Pre-Avalanche Cluster Mosaic & Footprint $A_t$ ($L={L}$)" + "\n"
            + rf"$s_{{\mathrm{{init}}}}={s_init:,}$, {counts}",
            "(b) Zoomed Collapse & Border Stopping\n"
            + rf"$|A_t \cap C_{{\mathrm{{host}}}}|/|A_t|={contained:.1f}\%$, "
            + rf"Rim on $S_0$: ${100 * rim_s0:.1f}\%$ (${rim_s0 / f0:.1f}\times$ core $f_0$)",
        )
        return pl.plot_snapshot(snap, titles, r"Unclustered scars $S_0$", log_max, zoom_pad=0.08)
    titles = (
        rf"(a) 2D Manna ($z_c={snap['zc']}$): Cluster Mosaic & Footprint $A_t$ ($L={L}$)" + "\n"
        + rf"$s_{{\max}}={s_max:,}$, $s_{{\mathrm{{init}}}}={s_init:,}$, {counts}",
        "(b) Zoomed View: Sub-Percolating Clusters & Footprint $A_t$\n"
        + rf"$|A_t \cap C_{{\mathrm{{host}}}}|/|A_t|={contained:.2f}\%$, "
        + rf"Rim on $S_0$: ${100 * rim_s0:.1f}\%$ (${rim_s0 / f0:.2f}\times$ core $f_0$)",
    )
    # Color scale of a BTW lattice, whose largest clusters reach about 0.1 L^2.
    log_max = max(log_max, math.log10(max(10.0, 0.1 * L * L)))
    return pl.plot_snapshot(snap, titles, r"Unclustered background $S_0$", log_max, zoom_pad=0.18)


# ---------------------------------------------------------------------------
# Shared panel contents of Figs. 3, 5
# ---------------------------------------------------------------------------

def depth_panel(ax, records, specs, **style):
    """<S>/<|A|> against L; `specs` lists (model, color, marker, label)."""
    all_Ls = []
    for model, color, marker, label in specs:
        depth = {L: {r: s[2] / max(s[3], 1.0) for r, s in reps.items()}
                 for L, reps in select(records, model, "scalars").items()}
        alphas, intercepts, Ls = stats.replicate_exponent(depth)
        mean, std = zip(*(stats.mean_std(depth[L].values()) for L in Ls))
        pl.draw_depth(ax, np.asarray(Ls, dtype=np.float64), mean, std, stats.mean_std(alphas),
                      stats.mean_std(intercepts)[0], color, marker, rf"{label} ($n={len(alphas)}$)", **style)
        all_Ls += Ls
    pl.format_L_axis(ax, all_Ls)
    ax.set_xlabel(r"Lattice size $L$")
    ax.set_ylabel(r"Area-weighted topplings/site $\langle S \rangle / \langle |A_t| \rangle$")
    ax.grid(True, which="major", ls=":", alpha=0.45)


def density_panel(ax, edges, records, balanced, unbalanced, labels, perc_seed):
    """P(s) of the balanced model at all L, and of the unbalanced one against percolation.

    The unbalanced model is shown at its largest L, with site percolation at the same
    occupation.  `labels` holds the balanced name, a function (L, tau, Std) -> fit label, and
    the unbalanced name.
    """
    by_L = select(records, balanced)
    for (L, reps), (color, marker) in zip(by_L.items(), pl.SIZE_STYLES):
        pl.draw_cluster_density(ax, edges, [r["csd_counts"] for r in reps.values()], color, marker,
                                rf"{labels[0]}, $L={L}$", ms=3.8, lw=1.25, capsize=2.0)
    L = max(by_L)
    hi = max(5.0 * TAU_FIT_MIN, TAU_FIT_FRACTION * L * L)
    fits = [stats.fit_powerlaw_tau(edges, r["csd_counts"], TAU_FIT_MIN, hi) for r in by_L[L].values()]
    tau, std = stats.mean_std([f[0] for f in fits])
    if math.isfinite(tau):
        pl.draw_powerlaw_fit(ax, TAU_FIT_MIN, hi, tau, stats.mean_std([f[1] for f in fits])[0],
                             labels[1](L, tau, std))

    by_L = select(records, unbalanced)
    L = max(by_L)
    reps = list(by_L[L].values())
    pl.draw_cluster_density(ax, edges, [r["csd_counts"] for r in reps], pl.RED, "s", rf"{labels[2]}, $L={L}$",
                            ms=4.5, lw=1.7, capsize=2.4, zorder=11)
    p_occ = float(np.mean([1.0 - r["snap_stats"][6] / max(r["snap_stats"][0], 1.0) for r in reps]))
    x, y = stats.site_percolation_csd(p_occ, edges, perc_seed)
    if x is not None:
        ax.plot(x, y, ":", color=pl.DARK_RED, lw=1.65, zorder=12, label=rf"2D percolation ($p={p_occ:.3f}$)")
    pl.finish_density_axis(ax)


def rim_series(records, model, null):
    """Sizes and per-size NullResult of (mean, Std) pairs for the tail rim |A| >= 0.01 L^2."""
    by_L = select(records, model)
    out = {L: stats.summarize_nulls([(r[f"base_{null}"], r[f"rimt_{null}"]) for r in reps.values()])
           for L, reps in by_L.items() if all(f"base_{null}" in r for r in reps.values())}
    return list(out), list(out.values())


def trigger_panel(ax, specs, xlabel):
    """P(q > 1) against the critical-neighbor count.

    `specs` lists (trigger arrays, category, color, format, label, zorder).
    """
    for trig, category, color, fmt, label, zorder in specs:
        x, mean, std = stats.multiwave_probability(trig, category)
        if len(x):
            ax.errorbar(x, mean, yerr=std, fmt=fmt, color=color, ms=5.0, lw=1.6, capsize=2.4, elinewidth=1.0,
                        zorder=zorder, label=label)
    pl.finish_trigger_axis(ax, xlabel)


# ---------------------------------------------------------------------------
# Fig. 3: BTW against Manna
# ---------------------------------------------------------------------------

def load_rim_records(data_dir):
    """Stopping-rim records of BTW and Manna at all sizes, merged from their three archives.

    The first-wave records in review_step2.npz have no rim data and are left out.
    """
    records = {}
    for name in (archive.RIM_BTW, archive.RIM_MANNA_WAVE, archive.RIM_2048):
        path = os.path.join(data_dir, name)
        if name != archive.RIM_BTW and not os.path.exists(path):
            continue                     # partial data sets may lack Manna or L = 2048
        records.update({k: r for k, r in load_archive(path)[1].items() if "base_h" in r})
    return records


def btw_vs_manna_figure(data_dir):
    _, scaling = load_archive(os.path.join(data_dir, archive.SCALING))
    shared, static = load_archive(os.path.join(data_dir, archive.STATIC_CSD))
    _, mosaic = load_archive(os.path.join(data_dir, archive.MOSAIC))
    rim = load_rim_records(data_dir)
    fig, (ax_a, ax_b, ax_c, ax_d) = pl.four_panels()

    depth_panel(ax_a, scaling, (
        ("manna", pl.RED, "s", r"2D Manna ($z_c = 4$, unbalanced)"),
        ("btw", pl.BLUE, "o", r"2D BTW ($z_c = 4$, balanced)"),
    ), lw=1.2)
    pl.format_log_yaxis_125(ax_a)
    ax_a.set_title(r"(a) Area-Weighted Topplings/Site: 2D BTW vs. 2D Manna")
    ax_a.legend(fontsize=7.8, loc="upper left")
    ax_a.grid(True, axis="y", which="minor", ls=":", alpha=0.22)

    def tau_label(L, tau, std):
        value = rf"{tau:.2f}$ ($\mathrm{{Std}} < 0.005$)" if std < 0.005 else rf"{tau:.2f} \pm {std:.2f}$"
        return rf"BTW fit ($L={L}$): $\tau_c = " + value

    density_panel(ax_b, shared["csd_edges"], static, "btw", "manna", ("BTW", tau_label, "Manna"), 202699)

    # (c) Long-run shares with block SEMs, and the five-replicate neighborhood chance.
    all_Ls = []
    for model, color, dark, marker, z, nbhd in (
        ("manna", pl.RED, pl.DARK_RED, "s", 3, dict(ms=3.8, lw=1.3, capsize=2.5, zorder=4)),
        ("btw", pl.BLUE, pl.NAVY, "o", 4, dict(ms=4.3, lw=1.55, capsize=2.8, zorder=5)),
    ):
        name = "BTW" if model == "btw" else "Manna"
        runs = {L: reps[0] for L, reps in select(mosaic, model).items()}
        Ls = np.array(list(runs), dtype=np.float64)
        rows = np.array([stats.mosaic_rim_obs_and_null_stats(r["blk_drop_hs"], r["blk_rimtail_hs"])
                         for r in runs.values()])
        obs, obs_se, null, null_se = (100.0 * rows[:, i] for i in range(4))
        if model == "btw":
            ax_c.fill_between(Ls, null, obs, color=color, alpha=0.14, zorder=1)
        ax_c.errorbar(Ls, obs, yerr=obs_se, fmt=f"{marker}-", color=color, ms=4.5, lw=1.7, capsize=3.0, zorder=z,
                      label=rf"{name}: observed $\phi_{{\mathrm{{rim}}, S_0}}^{{\mathrm{{core}}}}$")
        ax_c.errorbar(Ls, null, yerr=null_se, fmt=f"{marker}--", color=color, mfc="white", ms=4.5, lw=1.35,
                      capsize=3.0, zorder=z - 1, label=rf"{name}: single-site $h$ chance")
        Ls5, nulls = rim_series(rim, model, "hh5")
        if Ls5:
            mean, std = zip(*(n.phi_null for n in nulls))
            ax_c.errorbar(np.asarray(Ls5, dtype=np.float64), mean, yerr=std, fmt="D:", color=dark, mfc="white",
                          label=rf"{name}: $(h, H_{{5\times 5}}^{{\mathrm{{excl}}}})$ chance ($n=5$)", **nbhd)
        all_Ls += list(runs) + Ls5
    # `Ls`, `null`, `obs`, `rows` now belong to BTW
    pl.draw_enrichment_arrow(ax_c, Ls[-1], null[-1], obs[-1], rf"${rows[-1, 4]:.1f}\times$", pl.BLUE, pl.BLUE, 8.4)
    pl.finish_rim_axis(
        ax_c, all_Ls, r"(c) Stopping Perimeter on $S_0$ vs. Chance ($|A_t| \geq 0.01 L^2$)",
        fontsize=6.9, bbox_to_anchor=(0.50, 0.695), ncol=2, columnspacing=0.9, handletextpad=0.5, borderpad=0.35,
        framealpha=0.92)

    # (d) Trigger conditioning at the largest size
    btw, manna = select(rim, "btw", "trig_n3"), select(rim, "manna", "trig_n3")
    specs = []
    if btw:
        L, trig = max(btw), list(btw[max(btw)].values())
        specs += [(trig, 0, pl.GRAY, "o-", rf"BTW ($L={L}$): $S_0$", 4),
                  (trig, 2, pl.BLUE, "s-", rf"BTW ($L={L}$): Large $C$", 5)]
    if manna:
        L, trig = max(manna), list(manna[max(manna)].values())
        specs += [(trig, 0, pl.RED, "^:", rf"Manna ($L={L}$): $S_0$", 6),
                  (trig, 1, pl.PINK, "v:", rf"Manna ($L={L}$): Small/mid $C$", 7)]
    trigger_panel(ax_d, specs, r"Immediate $h = 3$ neighbor count $n_3(i_0)$")
    return fig


# ---------------------------------------------------------------------------
# Fig. 4: scaling at fixed distance to S_0
# ---------------------------------------------------------------------------

def distance_figure(data_dir):
    _, runs = load_archive(os.path.join(data_dir, archive.DISTANCE))
    _, scaling = load_archive(os.path.join(data_dir, archive.SCALING))
    dist = select(runs, "btw", "trig_dist")
    if len(dist) < 2:
        raise SystemExit("Fig. 4 needs at least two lattice sizes in " + archive.DISTANCE)
    res = stats.distance_scaling(dist)
    manna = {L: {r: s[3] / max(s[1], 1.0) for r, s in reps.items()}
             for L, reps in select(scaling, "manna", "scalars").items()}
    ref = stats.mean_std(stats.replicate_exponent(manna)[0])

    fig, ax = pl.plt.subplots(figsize=(6.4, 4.7), constrained_layout=True)
    for (mean, std), color, ls, lw, name in (
        (res["overall"], pl.BLUE, "--", 1.35, "2D BTW overall"),
        (ref, pl.RED, ":", 1.55, "2D Manna"),
    ):
        ax.axhspan(mean - std, mean + std, color=color, alpha=0.12, zorder=1)
        ax.axhline(mean, color=color, ls=ls, lw=lw, zorder=2,
                   label=rf"{name} ($\beta_A = {mean:.2f} \pm {std:.2f}$)")

    x = np.arange(len(res["bins"]), dtype=np.float64)
    series = {k: np.array([b[k] for b in res["bins"]]) for k in ("all", "n2", "n3")}
    faint = dict(mfc="white", lw=1.2, capsize=2.4, elinewidth=1.0, alpha=0.85, zorder=4)
    ax.errorbar(x - 0.14, series["n2"][:, 0], yerr=series["n2"][:, 1], fmt="s--", color="#ff7f0e", ms=4.3,
                label=r"2D BTW ($n_3 = 2$)", **faint)
    ax.errorbar(x + 0.14, series["n3"][:, 0], yerr=series["n3"][:, 1], fmt="^:", color="#2ca02c", ms=4.6,
                label=r"2D BTW ($n_3 = 3$)", **faint)
    n_rep = min(len(reps) for reps in dist.values())
    ax.errorbar(x, series["all"][:, 0], yerr=series["all"][:, 1], fmt="o-", color=pl.BLACK, ms=5.4, lw=1.85,
                capsize=3.2, elinewidth=1.3, zorder=6, label=rf"2D BTW, all $n_3$ (Mean $\pm$ Std, $n={n_rep}$)")

    ax.set_xticks(x)
    ax.set_xticklabels((r"$0$ ($S_0$)", "1", "2", "3–4", "5–8", "9–16", ">16"), fontsize=9.0)
    ax.set_xlim(-0.45, len(x) - 0.55)
    lows = [float(np.nanmin(series[k][:, 0] - series[k][:, 1])) for k in ("all", "n3")]
    ax.set_ylim(min(1.06, lows[0] - 0.08, lows[1] - 0.06), max(1.68, sum(res["overall"]) + 0.05))
    ax.set_xlabel(r"Manhattan distance to nearest $S_0$ scar $d_{S_0}(i_0)$")
    ax.set_ylabel(r"Area-scaling exponent $\beta_A(d_{S_0})$")
    ax.set_title(rf"2D BTW ($L = {min(dist)}$–${max(dist)}$): Fixed-Distance Scaling $\beta_A(d_{{S_0}})$")
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.94)
    ax.grid(True, ls=":", alpha=0.45)
    return fig


# ---------------------------------------------------------------------------
# Fig. 5: balanced against unbalanced KMS
# ---------------------------------------------------------------------------

def kms_figure(data_dir):
    shared, records = load_archive(os.path.join(data_dir, archive.KMS))
    m = next(iter(records.values()))["m_max"]
    fig, (ax_a, ax_b, ax_c, ax_d) = pl.four_panels()

    depth_panel(ax_a, records, (
        ("kms_dir", pl.RED, "s", rf"KMS directed (unbalanced, $m={m}$)"),
        ("kms_undir", pl.BLUE, "o", rf"KMS undirected (balanced, $m={m}$)"),
    ), capthick=1.0, elinewidth=1.2, zorder=3)
    pl.format_log_yaxis_346(ax_a)
    ax_a.set_title(r"(a) Area-Weighted Topplings/Site: Balanced vs. Unbalanced KMS")
    ax_a.legend(fontsize=7.8, loc="upper left", framealpha=0.94)

    def tau_label(L, tau, std):
        value = rf"{tau:.2f}$ ($\mathrm{{Std}} < 0.005$)" if std < 0.005 else rf"{tau:.2f}\pm{std:.2f}$"
        return rf"Undir fit ($L={L}$): $\tau_c=" + value

    density_panel(ax_b, shared["csd_edges"], records, "kms_undir", "kms_dir",
                  ("KMS undir", tau_label, "KMS dir"), 98765)

    all_Ls = []
    for model, color, marker, name in (("kms_dir", pl.RED, "s", "KMS dir (unbalanced)"),
                                       ("kms_undir", pl.BLUE, "o", "KMS undir (balanced)")):
        Ls, nulls = rim_series(records, model, "slnc")
        obs, obs_std = (np.array(v) for v in zip(*(n.phi_obs for n in nulls)))
        null, null_std = (np.array(v) for v in zip(*(n.phi_null for n in nulls)))
        if model == "kms_undir":
            ax_c.fill_between(Ls, null, obs, color=color, alpha=0.14, zorder=1)
            pl.draw_enrichment_arrow(ax_c, Ls[-1], null[-1], obs[-1], rf"${nulls[-1].E_rim[0]:.2f}\times$",
                                     color, "#0b4f8a", 8.6)
        ax_c.errorbar(Ls, obs, yerr=obs_std, fmt=f"{marker}-", color=color, ms=4.5, lw=1.7, capsize=3.0,
                      label=f"{name}: observed")
        ax_c.errorbar(Ls, null, yerr=null_std, fmt=f"{marker}--", color=color, mfc="white", ms=4.5, lw=1.4,
                      capsize=3.0, label=rf"{name}: $(H-h, n_{{\mathrm{{crit}}}})$ chance")
        all_Ls += Ls
    pl.finish_rim_axis(
        ax_c, all_Ls,
        r"(c) Stopping Perimeter on $S_0$ vs. $(H - h, n_{\mathrm{crit}})$ Chance ($|A_t| \geq 0.01 L^2$)",
        fontsize=7.3, bbox_to_anchor=(0.50, 0.74), framealpha=0.94)

    undir, directed = select(records, "kms_undir", "trig_nc"), select(records, "kms_dir", "trig_nc")
    Lu, Ld = max(undir), max(directed)
    trig_u, trig_d = list(undir[Lu].values()), list(directed[Ld].values())
    trigger_panel(ax_d, (
        (trig_u, 0, pl.GRAY, "o-", rf"Undir ($L={Lu}$): $S_0$", None),
        (trig_u, 2, pl.BLUE, "s-", rf"Undir ($L={Lu}$): Large $C$", None),
        (trig_d, 0, pl.RED, "^:", rf"Dir ($L={Ld}$): $S_0$", None),
        (trig_d, 1, pl.PINK, "v:", rf"Dir ($L={Ld}$): Small/mid $C$", None),
    ), r"Critical neighbor count $n_{\mathrm{crit}}(i_0)$")
    return fig


TIGHT = dict(bbox_inches="tight", pad_inches=0.05)
FIGURES = {
    1: ("btw_snapshot_L1024", lambda d: snapshot_figure(d, "btw"), {}),
    2: ("manna_snapshot_L1024", lambda d: snapshot_figure(d, "manna"), {}),
    3: ("btw_vs_manna_4panel", btw_vs_manna_figure, TIGHT),
    4: ("fig_beta_dS0", distance_figure, TIGHT),
    5: ("kms_balance_control", kms_figure, TIGHT),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fig", type=int, nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES),
                   help="figure numbers (default: all)")
    p.add_argument("--data-dir", default="data", help="directory of the .npz archives (default: data)")
    p.add_argument("--out-dir", default="figures", help="output directory (default: figures)")
    p.add_argument("--pdf", action="store_true", help="also write PDF files")
    args = p.parse_args()
    for number in args.fig:
        name, draw, options = FIGURES[number]
        try:
            fig = draw(args.data_dir)
        except FileNotFoundError as err:
            raise SystemExit(f"{name}: {err}")
        pl.save_figure(fig, args.out_dir, name, args.pdf, **options)


if __name__ == "__main__":
    main()
