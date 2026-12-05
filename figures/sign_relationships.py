from _paths import OUT, FONT
"""Show alternating-sign family examples and the attention map's two success comparisons."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "results/novel"
sys.path.insert(0, str(HERE.parent / "experiments/reach3d_structure"))
from physics import HANDLE_MASS, LAWS

GROUPS = (1, 2, 4, 8)
GROUP_COLORS = ("#172c4e", "#c45a09", "#8a3b89", "#147c97")


def family_examples():
    cohort = "final/r353101"
    with np.load(STUDY / "runs" / cohort / "representation.npz") as rep:
        mid, scale = LAWS["inertia"]
        loads = HANDLE_MASS + mid + scale * rep["target_levels"][0]
    with np.load(STUDY / "complex_runs" / cohort / "histories.npz") as data:
        counts = np.repeat(data["blocks"], 2)
        alternating = {n: data["target_index"][counts == n, 0][0] for n in GROUPS}
    for mapping in alternating.values():
        np.testing.assert_array_equal(np.sort(mapping), np.arange(len(loads)))
    return loads, alternating


def draw():
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.labelsize": 10,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "sign-relationships"})
    loads, mappings = family_examples()
    fig = plt.figure(figsize=(5.5, 4.12))
    examples = fig.add_gridspec(1, 4, left=.122, right=.985, bottom=.69, top=.977, wspace=.17)
    axes = examples.subplots(sharex=True, sharey=True)
    for ax, n, color in zip(axes, GROUPS, GROUP_COLORS):
        ax.scatter(loads, loads[mappings[n]], s=8, color=color, linewidths=0,
                   label="1 group" if n == 1 else f"{n} groups")
        ax.set(xlim=(.055,.545), ylim=(.055,.545), aspect="equal",
               xticks=[.1,.3,.5], yticks=[.1,.3,.5])
    axes[0].set_ylabel("Vertical inertia (kg)", labelpad=3)
    fig.text(.555, .609, "Horizontal inertia (kg)", fontsize=10, ha="center")
    fig.legend(loc="center", bbox_to_anchor=(.555,.557), ncols=4, frameon=False,
               fontsize=8.5, markerscale=1.35, handlelength=.9, handletextpad=.35)
    estimates = json.loads((STUDY / "final_matched_complexity.json").read_text())["models"]
    outcomes = fig.add_gridspec(1, 2, left=.122, right=.985, bottom=.165, top=.449, wspace=.22)
    result_axes = outcomes.subplots(sharex=True, sharey=True)
    for ax, condition, label in zip(result_axes, ("complex_runs", "bits_runs"),
                                    ("Alternating signs", "Independent signs")):
        ax.set_title(label, fontsize=9.5, pad=5)
        stats = estimates[f"{condition}/attention"]
        for k, color in ((4, "#b16a34"), (16, "#12627c"), (64, "#47774f")):
            vals = [stats[f"{n}/0.75/{k}/vs_independent/hit"] for n in GROUPS]
            ax.fill_between(range(4), [v["lo"] for v in vals], [v["hi"] for v in vals],
                            color=color, alpha=.13, linewidth=0)
            ax.plot(range(4), [v["mean"] for v in vals], "o-", color=color,
                    ms=3, lw=1.35, label=f"{k} past worlds")
        ax.axhline(0, color="#829196", lw=.7)
        ax.set(xticks=range(4), xticklabels=GROUPS, yticks=[0, 5, 10, 15, 20])
    result_axes[0].set_ylabel("Matching − independent\nsuccess (%)", labelpad=3)
    fig.text(.555, .08, "Number of sign groups", fontsize=10, ha="center")
    fig.legend(*result_axes[0].get_legend_handles_labels(), loc="center",
               bbox_to_anchor=(.555,.031), ncols=3, frameon=False, fontsize=8.5, handlelength=1.5)
    for ax in fig.axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set(color="#9ba9ab", lw=.7)
        ax.grid(axis="y", color="#e1e7e7", lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5, width=.6, pad=2)
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT / f"sign_relationships.{ext}", dpi=360, facecolor="white",
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw()
