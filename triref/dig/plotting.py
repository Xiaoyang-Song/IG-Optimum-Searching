"""Shared figure style (static matplotlib).

Colour roles follow the validated reference palette: fixed-order categorical slots,
a blue<->red diverging map with a neutral grey midpoint for signed attributions, and a
single-hue blue ramp for magnitudes.  Comparison bars highlight the proposed
knowledge-aware references (slot-1 blue) against baselines (neutral grey) so identity
never depends on cycling through many hues.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OURS = "#257de0"
BASE = "#9a9a9a"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div_br", ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0b5", "#ec4647", "#a8201f"])


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 5,
    })


def hbar(ax, labels, means, cis, ours_mask, xlabel, title=None, ref=None):
    """Horizontal bar chart with CI whiskers; proposed methods in blue, baselines grey."""
    y = range(len(labels))
    cols = [OURS if o else BASE for o in ours_mask]
    ax.barh(list(y), means, xerr=cis, color=cols, height=0.7, edgecolor="white", linewidth=2,
            error_kw=dict(ecolor="#444444", elinewidth=1, capsize=2))
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if ref is not None:
        ax.axvline(ref, color=TEXT2, lw=1, ls=":")
    if title:
        ax.set_title(title)


def signed_imshow(ax, A, title=None, vmax=None):
    import numpy as np
    vmax = vmax or float(np.abs(A).max()) + 1e-12
    im = ax.imshow(A, cmap=DIV, vmin=-vmax, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=8)
    return im


def mag_imshow(ax, A, title=None, vmax=None):
    im = ax.imshow(A, cmap=SEQ, vmin=0, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=8)
    return im
