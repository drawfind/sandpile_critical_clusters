"""Matplotlib styling and panels shared by the manuscript figures."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

from .stats import bin_centers_and_widths

RED, DARK_RED, PINK = "#d62728", "#8c1515", "#ff9896"          # unbalanced models
BLUE, NAVY = "#1f77b4", "#08306b"                              # balanced models
GRAY, BLACK = "#555555", "#111111"
SIZE_STYLES = (("#7570b3", "v"), ("#1b9e77", "D"), ("#d95f02", "^"), (BLUE, "s"), (BLACK, "o"))


def save_figure(fig, out_dir, name, pdf=False, **kwargs):
    """Write {name}.png at 300 dpi and optionally {name}.pdf, then close the figure."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path + ".png", dpi=300, **kwargs)
    print(f"Saved {path}.png", flush=True)
    if pdf:
        fig.savefig(path + ".pdf", **kwargs)
        print(f"Saved {path}.pdf", flush=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Axes and error bars
# ---------------------------------------------------------------------------

def format_L_axis(ax, Ls):
    """Logarithmic lattice-size axis labeled only at the simulated sizes."""
    ticks = sorted(set(int(v) for v in Ls))
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False, top=False, labelbottom=False)
    ax.set_xlim(ticks[0] * 0.85, ticks[-1] * 1.18)


def format_log_yaxis_plain(ax, ticks):
    """Plain labels at `ticks` on an already logarithmic y axis."""
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())


def format_log_yaxis_125(ax):
    """Logarithmic y axis with plain labels at 1, 2, 5 x 10^n and unlabeled minor ticks."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    if 32.0 < hi < 46.0:                 # leave room for a label at 40
        hi = 46.0
        ax.set_ylim(lo, hi)
    decades = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    ticks = [m * 10.0 ** e for e in decades for m in (1.0, 2.0, 5.0)]
    if 40.0 <= hi < 52.0:
        ticks.append(40.0)
    ax.yaxis.set_major_locator(FixedLocator(sorted(t for t in ticks if lo <= t <= hi)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())


def format_log_yaxis_346(ax):
    """Logarithmic y axis with plain labels at 3, 4, 6, 10, 20, ... and no minor ticks."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ticks = [t for t in (3, 4, 6, 10, 20, 30, 40, 60, 100) if lo <= t <= hi]
    if len(ticks) < 2:
        ticks = [t for t in (1, 2, 3, 4, 6, 10, 20, 30, 40, 60, 100) if lo <= t <= hi]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", left=False, right=False, labelleft=False)


def clamp_log_yerr(mean, std):
    """Asymmetric error bars whose lower end stays positive on a logarithmic axis."""
    return np.vstack([np.minimum(std, 0.92 * mean), std])


# ---------------------------------------------------------------------------
# Panels of the four-panel figures (BTW vs. Manna, balanced vs. unbalanced KMS)
# ---------------------------------------------------------------------------

def four_panels():
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), constrained_layout=True)
    return fig, axes.ravel()


def draw_depth(ax, Ls, mean, std, alpha, intercept, color, marker, label, **style):
    """<S>/<|A|> against L with its power-law fit."""
    x = np.geomspace(Ls[0], Ls[-1], 80)
    ax.plot(x, np.exp(intercept) * x ** alpha[0], "--", color=color, lw=1.35, alpha=0.85,
            label=rf"Fit $\propto L^{{{alpha[0]:.3f} \pm {alpha[1]:.3f}}}$")
    ax.errorbar(Ls, mean, yerr=std, fmt=marker, color=color, ms=3.6, capsize=3.2, label=label, **style)


def draw_cluster_density(ax, edges, counts_reps, color, marker, label, min_count=3.0, **style):
    """Replicate mean of the cluster-size density P(s)."""
    centers, widths = bin_centers_and_widths(edges)
    density = np.array([c / (max(float(np.sum(c)), 1.0) * widths) for c in counts_reps])
    mean = np.mean(density, axis=0)
    std = np.std(density, axis=0, ddof=1) if len(density) > 1 else np.zeros_like(mean)
    keep = (np.mean(counts_reps, axis=0) >= min_count) & (mean > 0.0)
    ax.errorbar(centers[keep], mean[keep], yerr=clamp_log_yerr(mean[keep], std[keep]), fmt=f"{marker}-",
                color=color, label=label, **style)


def draw_powerlaw_fit(ax, x_lo, x_hi, tau, intercept, label):
    """Dashed line exp(intercept) * x^-tau from x_lo to x_hi."""
    x = np.geomspace(x_lo, x_hi, 80)
    ax.plot(x, np.exp(intercept) * x ** (-tau), "--", color=BLACK, lw=1.7, zorder=10, label=label)


def finish_density_axis(ax):
    """Axes, title and legend of panel (b)."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Cluster size $s$")
    ax.set_ylabel(r"Cluster size density $P(s)$")
    ax.set_title(r"(b) Static Cluster Size Distribution $P(s)$")
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.94)
    ax.grid(True, which="both", ls=":", alpha=0.38)


def draw_enrichment_arrow(ax, x, y_lo, y_hi, text, color, text_color, fontsize):
    """Vertical double arrow between chance and observation, labeled with their ratio."""
    ax.annotate("", xy=(x * 1.04, y_hi), xytext=(x * 1.04, y_lo),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.1))
    ax.text(x * 0.96, 0.5 * (y_lo + y_hi), text, color=text_color, fontsize=fontsize,
            ha="right", va="center", fontweight="bold")


def finish_rim_axis(ax, Ls, title, **legend):
    """Axes, title and legend of panel (c); `legend` is passed to `ax.legend`."""
    format_L_axis(ax, Ls)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel(r"Lattice size $L$")
    ax.set_ylabel(r"Stopping rim on $S_0$ (%)")
    ax.set_title(title)
    ax.legend(loc="center", **legend)
    ax.grid(True, which="major", ls=":", alpha=0.45)


def finish_trigger_axis(ax, xlabel):
    """Axes, title and legend of panel (d)."""
    ax.set_xticks(np.arange(5))
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(-3.0, 105.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Multi-wave probability $P(q > 1)$ (%)")
    ax.set_title(r"(d) Trigger-Neighborhood Conditioning ($S_0$ vs. $C$)")
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.94)
    ax.grid(True, ls=":", alpha=0.45)


# ---------------------------------------------------------------------------
# Lattice snapshot (Figs. 1, 2)
# ---------------------------------------------------------------------------

def _mosaic_rgb(size, host, log_max, cmap):
    """Clusters colored by log10(size), host cluster in amber, S_0 in charcoal."""
    log_s = np.zeros_like(size, dtype=np.float32)
    in_cluster = size > 0
    log_s[in_cluster] = np.log10(size[in_cluster].astype(np.float32))
    norm = np.clip(log_s / max(log_max, 1.0), 0.0, 1.0)
    rgb = cmap(0.14 + 0.72 * norm)[..., :3].astype(np.float32)
    rgb[host] = np.array([0.99, 0.88, 0.56], dtype=np.float32)
    rgb[~in_cluster] = np.array([0.11, 0.12, 0.15], dtype=np.float32)
    return rgb


def _zoom_box(mask, pad_fraction):
    """Square window (x0, x1, y0, y1) around the True sites, kept inside the lattice."""
    L = mask.shape[0]
    ys, xs = np.where(mask)
    span = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    half = min(L // 2, int(span) // 2 + max(12, int(round(pad_fraction * int(span)))))
    start = [max(0, min(L - 2 * half, (int(v.min()) + int(v.max())) // 2 - half)) for v in (xs, ys)]
    x0, y0 = start
    return x0, min(L, x0 + 2 * half), y0, min(L, y0 + 2 * half)


def plot_snapshot(snap, titles, s0_label, log_max, zoom_pad):
    """Two-panel view of an avalanche on the cluster mosaic that preceded it."""
    L, size, rim = snap["L"], snap["size_pre"], snap["rim_mask"].astype(bool)
    r0, c0 = snap["r0"], snap["c0"]
    toppled = snap["nu_map"] > 0
    host = snap["cid_pre"] == snap["init_cid"] if snap["init_cid"] > 0 else np.zeros((L, L), dtype=bool)
    cmap = plt.get_cmap("GnBu")
    rgb = _mosaic_rgb(size, host, log_max, cmap)
    rgb_tinted = rgb.copy()
    rgb_tinted[toppled] = 0.72 * rgb_tinted[toppled] + 0.28 * np.array([0.92, 0.24, 0.22], dtype=np.float32)
    x0, x1, y0, y1 = _zoom_box(toppled, zoom_pad)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.0), constrained_layout=True)

    ax1.imshow(rgb, origin="lower", interpolation="nearest")
    ax1.contour(toppled.astype(np.float32), levels=[0.5], colors=["#e61919"], linewidths=1.35, origin="lower")
    ax1.plot(c0, r0, marker="*", ms=10.0, color="#fff200", mec=BLACK, mew=0.9, zorder=6)
    ax1.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor="#ffffff",
                            linewidth=1.4, linestyle="--", zorder=5))
    ax1.set_xlim(0, L - 1)
    ax1.set_ylim(0, L - 1)
    ax1.set_title(titles[0], fontsize=10.5)
    sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0.0, vmax=log_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, fraction=0.044, pad=0.025, shrink=0.86)
    cbar.set_label(r"Pre-avalanche cluster size $\log_{10}(s)$", fontsize=9.2)

    window = (slice(y0, y1), slice(x0, x1))
    ax2.imshow(rgb_tinted[window], origin="lower", interpolation="nearest",
               extent=[x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5])
    ax2.contour(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32),
                toppled[window].astype(np.float32), levels=[0.5], colors=["#d90429"], linewidths=1.55)
    ry, rx = np.where(rim[window] & (size[window] == 0))
    ms = max(0.8, min(3.2, 220.0 / max(float(x1 - x0), 1.0)))
    ax2.scatter(x0 + rx, y0 + ry, s=ms * ms, c="#00f5d4", marker="s", linewidths=0.0, alpha=0.88, zorder=5)
    ax2.plot(c0, r0, marker="*", ms=11.5, color="#fff200", mec=BLACK, mew=0.9, zorder=7)
    ax2.set_xlim(x0 - 0.5, x1 - 0.5)
    ax2.set_ylim(y0 - 0.5, y1 - 0.5)
    ax2.set_title(titles[1], fontsize=10.5)
    for ax in (ax1, ax2):
        ax.set_xlabel(r"Lattice coordinate $x$")
        ax.set_ylabel(r"Lattice coordinate $y$")
    ax2.legend(
        handles=[
            Patch(facecolor="#fce08f", edgecolor="#666666", lw=0.6, label=r"Host cluster $C_{\mathrm{host}}$"),
            Patch(facecolor="#4eb3d3", edgecolor="#666666", lw=0.6, label=r"Other clusters ($s \geq 1$)"),
            Patch(facecolor="#1c1f26", edgecolor="#666666", lw=0.6, label=s0_label),
            Line2D([0], [0], color="#d90429", lw=1.8, label=r"Avalanche boundary $\partial A_t$"),
            Line2D([0], [0], marker="s", color="w", mfc="#00f5d4", mec=BLACK, mew=0.4, ms=5.5,
                   label=r"Stopping rim on $S_0$"),
            Line2D([0], [0], marker="*", color="w", mfc="#fff200", mec=BLACK, mew=0.7, ms=9.0,
                   label=r"Trigger site $i_0$"),
        ],
        loc="lower right", fontsize=8.2, framealpha=0.93, edgecolor="#cccccc",
    )
    return fig
