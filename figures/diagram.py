"""Figure 1. Two normalized anchor weights per sample. No photos or external artwork."""
from __future__ import annotations

import csv
from itertools import product
from math import isclose

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.patches import Circle, PathPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path

# Layout in PDF points, with y increasing downwards. Same aspect as the paper figure.
WIDTH = 250.0
HEIGHT = WIDTH * 172.406 / 218.303
LEFT_COLUMN = 65
VIEW_X = {"shape": 110.5, "color": 203.5}
ROW_Y = {"tied": 49, "by_view": 96}
FLOWERS = ("blue", "red")
OFFSET = (-10.3, 10.3)
INK = "#18212a"
RULE = "#9faeb9"
NAVY = "#16466b"
PALE = "#eff5fa"
TAB = colormaps["tab10"].colors
BLOOM = {"blue": TAB[0], "red": TAB[3]}
POLLEN = colormaps["Set1"].colors[4]
PETALS = 8


def read_example(data_file):
    """Rows are samples. Transpose a two-row block to obtain anchors x samples."""
    weights = {}
    with data_file.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["model"], r["view"], r["flower"]
            pair = float(r["anchor_1"]), float(r["anchor_2"])
            if key in weights or not all(v in (0.0, 0.5, 1.0) for v in pair):
                raise ValueError(f"Invalid or repeated illustration entry {key}")
            if not isclose(sum(pair), 1.0, abs_tol=1e-14):
                raise ValueError(f"Anchor weights for {key} must sum to 1")
            weights[key] = pair
    if set(weights) != set(product(ROW_Y, VIEW_X, FLOWERS)):
        raise ValueError("Expected two common graphs, two views and two flowers")
    for flower in FLOWERS:
        if weights["tied", "shape", flower] != weights["tied", "color", flower]:
            raise ValueError("Tied weights must agree across views")
    if weights["by_view", "shape", "blue"] != weights["by_view", "shape", "red"]:
        raise ValueError("The two outlines in this example must share an anchor")
    if weights["by_view", "color", "blue"] == weights["by_view", "color", "red"]:
        raise ValueError("The two colors in this example must favor different anchors")
    return weights


def flower(ax, x, y, color, radius=7.7):
    """A periodic radial curve creates the same outline at every position."""
    angle = np.linspace(0, np.pi * 2, 241)
    r = radius * (0.795 + 0.205 * np.cos(PETALS * angle))
    xy = np.column_stack((x + r * np.cos(angle), y + r * np.sin(angle)))
    outline = Path(xy, closed=True)
    ax.add_patch(PathPatch(outline, facecolor=BLOOM[color], edgecolor=INK,
                           linewidth=0.42, joinstyle="round", zorder=4))
    ax.add_patch(Circle((x, y), 0.315 * radius, facecolor=POLLEN,
                        edgecolor=INK, linewidth=0.38, zorder=5))


def draw_diagram(weights):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.axis("off")

    def text(x, y, value, size=8.5, bold=False, align="center", color=INK, **kw):
        ax.text(x, y, value, color=color, fontsize=size, va="center", ha=align,
                weight="bold" if bold else "normal", zorder=6, **kw)

    def line(x0, y0, x1, y1, width=0.5, color=RULE, style="-"):
        ax.plot((x0, x1), (y0, y1), color=color, linewidth=width, linestyle=style,
                solid_capstyle="butt", dash_capstyle="butt", zorder=2)

    def edge(x0, y0, x1, y1, value):
        if value == 1:
            line(x0, y0, x1, y1, 1.6, NAVY)
        elif value == 0.5:
            line(x0, y0, x1, y1, 1, INK, (0, (3.4, 1.8)))

    def box(x, y, w, h, fill, stroke, lw=0.62):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fill,
                               edgecolor=stroke, linewidth=lw, zorder=3))

    def pair(model, view):
        x, y = VIEW_X[view], ROW_Y[model]
        left, right = x - 32.5, x + 19.5
        for name, dy in zip(FLOWERS, OFFSET):
            for target, value in zip(OFFSET, weights[model, view, name]):
                edge(left, y + dy, right - 19.3, y + target, value)
            flower(ax, left, y + dy, name)
        for i, dy in enumerate(OFFSET, start=1):
            box(right, y + dy, 38.5, 14.2, PALE, NAVY)
            text(right, y + dy, f"Anchor {i}", 8.3, color=NAVY)

    text(1, 6.2, "Common graph", 8.8, True, "left")
    text(1, 17.1, "Illustration", 8.2, False, "left", fontstyle="italic")
    for key, title, subtitle in (("shape", "Shape view", "Same outline"),
                                 ("color", "Color view", "Different colors")):
        text(VIEW_X[key], 6.2, title, 9.6, True)
        text(VIEW_X[key], 17.1, subtitle, 8.4)
    line(0, 24, WIDTH, 24, 0.8, INK)
    line(0, 72.5, WIDTH, 72.5)
    line(0, 119, WIDTH, 119, 0.62, INK)
    line(LEFT_COLUMN - 3, 24, LEFT_COLUMN - 3, 119, 0.35)
    line(157, 24, 157, 119, 0.35)
    for model, title, subtitle in (("tied", "(a) Tied", "Same links in\nboth views"),
                                    ("by_view", "(b) By view", "Links can differ\nacross views")):
        y = ROW_Y[model]
        text(1, y - 11, title, 9.1, True, "left")
        text(1, y + 6.6, subtitle, 8.25, False, "left", linespacing=1.08)
        for view in VIEW_X:
            pair(model, view)

    edge(4, 128, 19, 128, 1)
    text(22, 128, "Full weight", 8.1, align="left")
    edge(71, 128, 86, 128, 0.5)
    text(89, 128, "Half weight", 8.1, align="left")
    text(246, 128, "Same two anchors in all panels", 8.1, align="right")
    line(0, 136.5, WIDTH, 136.5, 0.8, INK)
    text(125, 144.5, "Both models keep a private graph for each view", 9, True)

    for x, caption in ((58, "Shape view"), (192, "Color view")):
        box(x, 163.8, 112, 22.3, "#f7f8fa", RULE)
        text(x, 158.9, caption, 8.4, True)
        text(x, 168.7, "Common and private graphs", 8)
        end = 81 if x < 125 else 169
        ax.add_patch(FancyArrowPatch((x, 175.4), (end, 187.6), arrowstyle="-|>",
                                     mutation_scale=8, color=INK, lw=0.75,
                                     shrinkA=0, shrinkB=0, zorder=4))
    box(125, 188, 84, 14.7, PALE, NAVY, 0.72)
    text(125, 188, "One fuzzy partition", 8.8, True, color=NAVY)
    return fig
