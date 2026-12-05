"""Illustrate the load pairings in the 3D novel-family study from cohort 353101."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "results/novel"
SOURCE = HERE.parent / "experiments/structural_generalization/graph_map_exploration/extended_study/novel_families"
sys.path.insert(0, str(SOURCE))
from episodes import meta_examples, permutation

sys.path.insert(0, str(HERE.parent / "experiments/reach3d_structure"))
from physics import HANDLE_MASS, LAWS

SEED = 353101
RUN = STUDY / "runs/final" / f"r{SEED}"
COLORS = ("#076d67", "#d07a34", "#5e70a2", "#734267")
INK = "#17373b"


def kg(level):
    midpoint, scale = LAWS["inertia"]
    return HANDLE_MASS + midpoint + scale * level


def axes_style(ax):
    ticks = [.1, .3, .5]
    ax.set(xlim=(.055, .545), ylim=(.055, .545), aspect="equal", xticks=ticks, yticks=ticks)
    ax.tick_params(length=3, colors=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#99aaac")
    ax.grid(color="#e4eaea", linewidth=.7)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def training(r):
    courses = [
        ("independent", "Independent", "Unpaired loads"),
        ("signed", "Two lines", "Rising or falling"),
        ("four", "Four functions", "Four recurring curves¹"),
        ("diverse", "Many smooth", "A fresh smooth curve"),
        ("mixed", "Smooth + rough", "Alternating curve types"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(13.8, 4.0))
    fig.subplots_adjust(left=.06, right=.99, bottom=.22, top=.79, wspace=.24)
    fig.text(.06, .93, "Which load relationships did the model encounter during training?",
             fontsize=18, weight="bold", color=INK)
    levels = r["meta_levels"]
    for ax, (course, title, sub) in zip(axes, courses):
        axes_style(ax)
        ax.set_title(title + "\n" + sub, loc="left", fontsize=11, color=INK)
        laws, rows = [], []
        meta_examples(r, SEED, 4, 16, False, course, row_log=rows, law_log=laws)
        if course == "independent":
            ids = np.concatenate(rows)
            ax.scatter(kg(levels[r["meta_xi"][ids]]), kg(levels[r["meta_yi"][ids]]),
                       s=13, alpha=.6, color=COLORS[0], linewidth=0)
        else:
            # Both fixed signs define the signed curriculum, regardless of the first four draws.
            if course == "signed":
                verticals = (levels, levels[::-1])
            else:
                verticals = [levels[permutation(levels, a)] for a in laws]
            for y, color in zip(verticals, COLORS):
                ax.plot(kg(levels), kg(y), color=color, lw=1.55, alpha=.9)
    axes[0].set_ylabel("Vertical load inertia (kg)")
    fig.text(.525, .147, "Horizontal load inertia (kg)", ha="center", fontsize=11)
    fig.text(.06, .038, "Each line is one family rule. In a structured episode, each world follows its rule with 75% probability.   "
             "¹The four fixed curves also occur reflected.", fontsize=9, color=INK)
    save(fig, "novel_family_training_rules")


def evaluation(r, h):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.55))
    fig.subplots_adjust(left=.08, right=.99, top=.78, bottom=.23, wspace=.26)
    fig.text(.08, .935, "What does the history tell us about an unfamiliar family?",
             weight="bold", fontsize=18, color=INK)
    levels = r["context_levels"]
    indices = r["context_xi"][0, :16]
    for ax, (law_idx, role, title) in zip(axes, (
            (1, "matching", "New smooth family\nIntact pairings"),
            (1, "permuted", "Same smooth family\nPermuted pairings"),
            (5, "matching", "New higher-frequency family\nIntact pairings"))):
        axes_style(ax)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ranks = permutation(levels, h["functions"][law_idx])
        panel = 2 * law_idx  # First orientation of each function, unreflected.
        yidx = h["context_y"][panel, 0, list(h["stage"]).index(16), list(h["role"]).index(role), :16]
        ax.plot(kg(levels), kg(levels[ranks]), color="#4c687b", lw=2)
        ax.scatter(kg(levels[indices]), kg(levels[yidx]), s=38, color=COLORS[1],
                   linewidth=.7, edgecolor="white", zorder=3)
    axes[0].set_ylabel("Vertical load inertia (kg)")
    fig.text(.53, .16, "Horizontal load inertia (kg)", ha="center", fontsize=11)
    fig.text(.08, .074, "Line = simulator’s family rule. Dots = the 16 earlier worlds (some overlap). "
             "The first two panels have identical sets of loads on each axis.", fontsize=10, color=INK)
    fig.text(.08, .027, "The model receives movement records from these worlds. The physical load values are shown here for interpretation.", fontsize=10, color=INK)
    save(fig, "novel_family_test_histories")


def waveform_components(levels, coefficients):
    phases = np.pi * levels[:, None] * np.arange(1, 7)
    return np.sin(phases) * coefficients[1:, 0] + np.cos(phases) * coefficients[1:, 1]


def waveforms(r, h):
    grid = r["target_levels"][0]
    dense = np.linspace(grid.min(), grid.max(), 1000)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.0), sharex=True)
    fig.subplots_adjust(left=.11, right=.975, bottom=.11, top=.78, hspace=.23, wspace=.26)
    fig.text(.11, .925, "What gives a load relationship its shape?", fontsize=20, weight="bold", color=INK)
    for column, (index, title, lowest) in enumerate(((1, "Smooth family", 1), (5, "Higher-frequency family", 3))):
        coeff = h["functions"][index]
        trend = coeff[0, 0] * dense
        parts = waveform_components(dense, coeff)
        top, bottom = axes[:, column]
        top.plot(kg(dense), trend + parts[:, lowest - 1], color="#889294", ls="--", lw=1.6)
        top.plot(kg(dense), trend + parts.sum(axis=1), color=COLORS[0], lw=2.3)
        top.set_title(title, loc="left", fontsize=14, weight="bold", color=INK)
        top.axhline(0, color="#dae1e1", lw=.7, zorder=0)
        ranks = h["target_index"][2 * index, 0]
        scores = coeff[0, 0] * grid + waveform_components(grid, coeff).sum(axis=1)
        np.testing.assert_array_equal(np.argsort(np.argsort(scores)), ranks)
        bottom.scatter(kg(grid), kg(grid[ranks]), s=23, color="#18678a", linewidth=0)
        bottom.set(xlabel="Horizontal load inertia (kg)", ylim=(.05, .55), yticks=[.1, .2, .3, .4, .5])
        for ax in (top, bottom):
            ax.set_xlim(.055, .545)
            ax.set_xticks([.1, .2, .3, .4, .5])
            ax.tick_params(length=3, colors=INK)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#99aaac")
            ax.grid(axis="y", color="#e4eaea", linewidth=.7)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Generating score\n(arbitrary units)")
    axes[1, 0].set_ylabel("Vertical load inertia (kg)")
    fig.legend(axes[0, 0].lines[:2], ["Lowest-frequency term + any linear trend", "All terms combined"],
               loc="upper left", bbox_to_anchor=(.10, .91), frameon=False, ncols=2, fontsize=10)
    save(fig, "novel_family_waveforms")


if __name__ == "__main__":
    with np.load(RUN / "representation.npz") as r, np.load(RUN / "histories.npz") as h:
        training(r)
        evaluation(r, h)
        waveforms(r, h)
