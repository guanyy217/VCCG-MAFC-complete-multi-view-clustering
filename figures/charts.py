"""Figures 2 and 3. Recreate the manuscript layouts from paired differences."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from results import DATASETS, LABELS, METRICS


def label(value):
    return f"{value:+.2f}".replace("-", "−")


def series(values, mode, metric):
    return [values[mode, metric, dataset] for dataset in DATASETS]


def axes(ax, ticks, limits, names=True):
    y = np.arange(len(DATASETS))
    ax.set_ylim(len(y) - 0.44, -0.56)
    ax.set_xlim(*limits)
    ax.set_yticks(y, [LABELS[d] if names else "" for d in DATASETS], fontsize=8.2)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", length=2, width=0.5, pad=1.4, labelsize=7.7)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.axvline(0, color="k", lw=0.6, zorder=1)
    ax.set_axisbelow(True)


def draw_gaps(values):
    """Independently chosen settings. Keep the original three black-and-white panels."""
    fig, panels = plt.subplots(1, 3, figsize=(3.49, 1.92), sharey=False)
    fig.subplots_adjust(left=0.17, right=0.997, top=0.875, bottom=0.118, wspace=0.045)
    for i, (ax, metric) in enumerate(zip(panels, METRICS)):
        axes(ax, [0, 10, 20, 30], (-3.0, 43), names=(i == 0))
        ax.set_title(metric, weight="bold", pad=3)
        for j, gap in enumerate(series(values, "own", metric)):
            ax.barh(j, gap, height=0.34, facecolor="k" if gap > 0 else "white",
                    edgecolor="k", linewidth=0.55, hatch="" if gap > 0 else "////",
                    zorder=2)
            ax.text(max(0, gap) + 1, j, label(gap), va="center", ha="left", fontsize=7.4)
    return fig


def draw_settings(values):
    """Both models use the same setting. Alternate which model chooses that setting."""
    fig, ax = plt.subplots(figsize=(3.49, 2.45))
    fig.subplots_adjust(left=0.176, right=0.987, top=0.889, bottom=0.097)
    axes(ax, [-20, -10, 0, 10, 20, 30, 40], (-25, 46))
    ax.grid(axis="x", color=".88", lw=0.4)
    colors = mpl.colormaps["tab10"].colors
    groups = (("atV", "V settings", colors[0], "////"),
              ("atT", "T settings", colors[1], "..."))
    handles = []
    for i, (mode, legend, color, hatch) in enumerate(groups):
        handles.append(Patch(facecolor=color, edgecolor="k", linewidth=0.45,
                             hatch=hatch, label=legend))
        for j, gap in enumerate(series(values, mode, "ACC")):
            y = j + (0.202 if i else -0.202)
            ax.barh(y, gap, height=0.338, facecolor=color, edgecolor="k",
                    linewidth=0.45, hatch=hatch, zorder=2)
            sign = 1 if gap > 0 else -1
            ax.text(gap + sign * 0.85, y, label(gap), va="center",
                    ha="left" if gap >= 0 else "right", fontsize=7.3)
    fig.legend(handles=handles, loc="upper center", ncols=2, frameon=False,
               bbox_to_anchor=(0.51, 1.02), handlelength=1.65, handletextpad=0.5,
               columnspacing=2.3)
    return fig

