"""Replot the planar matched-history adaptation and 32-command forecast comparisons."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from signed_transfer_2d_3d import HERE, PLANAR, MODELS, COLORS, LABELS, SEEDS
from _paths import OUT, FONT


def adaptation_curves():
    with (PLANAR / "seed_summary.csv").open(newline="") as stream:
        summaries = {(int(r["repeat"]), r["history"], r["arch"], r["method"], r["rule"]): r
                     for r in csv.DictReader(stream)}
    curves = np.empty((2, len(MODELS), len(SEEDS), 11))
    for rep_index, repeat in enumerate(SEEDS):
        base = PLANAR / "runs" / f"r{repeat}"
        with np.load(base / "test.npz") as data:
            rule = data["rule"]
            truth = data["truth"][:, 1:]
        for i, family in enumerate(("direct", "reverse")):
            for j, (arch, method) in enumerate(MODELS):
                with np.load(base / f"{family}_{arch}_{method}" / "results.npz") as data:
                    forecasts = data["first_pool"][:11, rule == i, 1:]
                errors = np.linalg.norm(forecasts - truth[rule == i], axis=-1)
                curves[i, j, rep_index] = 1000 * errors.mean(axis=(1, 2))
                row = summaries[repeat, family, arch, method, family]
                np.testing.assert_allclose(curves[i, j, rep_index, :2],
                                           [float(row[k]) for k in ("zero_predict_mm", "one_predict_mm")],
                                           atol=2e-5)
    return curves


def draw():
    font_manager.findfont(FONT, fallback_to_default=False)
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.labelsize": 10,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "adaptation-map"})
    fig = plt.figure(figsize=(7.3, 2.4))
    # Equal plotting rectangles, with a gutter for the five model conditions.
    axes = [fig.add_axes([left, .40, width, .50]) for left, width in ((.070, .175), (.285, .175), (.820, .170))]
    for i, (axis, family_curves) in enumerate(zip(axes[:2], adaptation_curves())):
        for repeats, label, color in zip(family_curves, LABELS, COLORS):
            mean = repeats.mean(axis=0)
            se = repeats.std(axis=0, ddof=1) / np.sqrt(len(repeats))
            updates = np.arange(len(mean))
            axis.fill_between(updates, mean-se, mean+se, color=color, alpha=.12, linewidth=0)
            axis.plot(updates, mean, "o-", color=color, lw=1.05, ms=2,
                      label=label.removesuffix("\nordinary").replace("\n", " ").replace("map", r"$\delta$"))
        axis.set(xlim=(0, 10), ylim=(0, 5.1), xticks=[0, 2, 4, 6, 8, 10], yticks=range(6))
        axis.tick_params(labelleft=i == 0)
    axes[0].set_ylabel("Prediction error (mm)", labelpad=2)
    fig.text(.265, .225, "Adaptation period updates", ha="center", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
               ncols=2, frameon=False, fontsize=8.25, handlelength=1.4, handletextpad=.4,
               columnspacing=1)

    estimates_path = HERE.parent / "results/mechanism/estimates_confirmation.json"
    estimates = json.loads(estimates_path.read_text())
    branches = [("native_native", r"Paired GNN + paired $\delta$"), ("broken_broken", r"Unpaired GNN + unpaired $\delta$"),
                ("broken_native", r"Unpaired GNN + paired $\delta$"),
                ("common_native", r"Independent GNN + paired $\delta$"),
                ("plain_plain", "GNN only")]
    axis = axes[2]
    axis.axvline(0, color="#a4b3b3", lw=.75)
    for i, (branch, _) in enumerate(branches):
        result = estimates[f"tilt/active/{branch}/forecast/pair"]
        axis.hlines(i, result["lo"], result["hi"], color="#517f83", lw=1.2)
        axis.plot(result["mean"], i, "o", color="#00695d", ms=3.4, mec="white", mew=.45)
    axis.set(xlim=(-.65, 4.15), ylim=(4.45, -.45), xticks=[0, 1, 2, 3, 4],
             yticks=range(5), yticklabels=[label for _, label in branches])
    axis.tick_params(axis="y", labelsize=8.25, length=0, pad=3)
    axis.spines["left"].set_visible(False)
    fig.text(.905, .225, "Error reduction (mm)", ha="center", fontsize=10)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            axis.spines[edge].set(color="#97a3a6", lw=.65)
        axis.tick_params(axis="x", length=2.3, width=.6, pad=2)
        axis.grid(axis="y", color="#e1e7e7", lw=.55)
        axis.set_axisbelow(True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"map_error.{ext}", dpi=360, facecolor="white", bbox_inches="tight", pad_inches=0.025,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw()
