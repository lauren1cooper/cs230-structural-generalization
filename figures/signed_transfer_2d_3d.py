"""Replot the original 2D and reliability 3D signed forecasts at CS230 text width."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.transforms import ScaledTranslation
import numpy as np


HERE = Path(__file__).resolve().parent
from _paths import OUT, FONT
PLANAR = HERE.parent / "results/planar"
SPATIAL = HERE.parent / "results/spatial"
MODELS = [("graph", "supervised"), ("map", "supervised"), ("graph", "grbal"), ("map", "grbal")]
LABELS = ["GNN\nordinary", "GNN + map\nordinary", "GNN\nGrBAL", "GNN + map\nGrBAL"]
COLORS = ["#385c73", "#bd592a", "#647da6", "#007b72"]
SEEDS = [101, 202, 303, 404, 505]


def planar_cases():
    with (PLANAR / "signed_transfer_cases.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = []
    for arch, method in MODELS:
        selected = [r for r in rows if (r["arch"], r["method"], r["stage"]) == (arch, method, "one")]
        assert len(set((r["repeat"], r["block"], r["strength_id"]) for r in selected)) == len(selected) == 80
        columns = {key: np.array([float(r[key]) for r in selected]) for key in selected[0]
                   if key not in ("arch", "method", "stage")}
        for prefix, key in (("true", "true_contrast_mm"), ("pred", "contrast_mm")):
            np.testing.assert_allclose(columns[key], columns[prefix+"_direct_mm"] - columns[prefix+"_reverse_mm"],
                                       atol=2e-5)
        cases.append(tuple(columns[key] for key in ("x", "strength_id", "true_contrast_mm", "contrast_mm")))
    return cases


def spatial_cases():
    estimates = json.loads((SPATIAL / "estimates.json").read_text())["height_difference"]
    cases = []
    for (arch, method), label in zip(MODELS, LABELS):
        chunks = []
        for seed in SEEDS:
            folder = SPATIAL / "runs" / f"r{seed}"
            with np.load(folder / "prediction_panel.npz") as panel:
                pos, neg = panel["rule"] == 0, panel["rule"] == 1
                for key in ("x", "strength_id", "block", "rest", "trace", "probe"):
                    np.testing.assert_array_equal(panel[key][pos], panel[key][neg])
                x, group = panel["x"][pos], panel["strength_id"][pos]
                sim = 1000 * (panel["standard_truth"][pos, 2] - panel["standard_truth"][neg, 2])
            pred = []
            for history in ("positive", "negative"):
                with np.load(folder / f"{history}_{arch}_{method}/prediction_test.npz") as outputs:
                    after = outputs["standard_prediction"][1, :, 2]
                    np.testing.assert_allclose(after[pos], after[neg], atol=5e-7, rtol=0)
                    pred.append(after[pos])
            chunks.append((x, group, sim, 1000 * (pred[0] - pred[1])))
        data = tuple(np.concatenate(parts) for parts in zip(*chunks))
        for values, name in ((data[2], "Simulator"), (data[3], label.replace("\n", " · "))):
            for mask, band in ((data[0] < 0, "low"), (data[0] >= 0, "high")):
                np.testing.assert_allclose(values[mask].mean(), estimates[name][band]["mean"], atol=2e-5)
        cases.append(data)
    return cases


def draw():
    rows = [planar_cases(), spatial_cases()]
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "signed-transfer-eight", "axes.unicode_minus": True})
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 3.85), sharex=True, sharey="row")
    fig.subplots_adjust(left=.11, right=.985, bottom=.245, top=.935, wspace=.12, hspace=.38)
    for i, (row, title, limits, ticks) in enumerate(zip(
            rows, ["a", "b"], [(-12.5, 14), (-35, 38)], [[-10, 0, 10], [-30, 0, 30]])):
        first = axes[i, 0].get_position()
        fig.text(first.x0, first.y1+.014, title, fontsize=10, weight="bold", color="#24343a")
        for ax, (x, group, truth, pred), label, color in zip(axes[i], row, LABELS, COLORS):
            assert len(x) == 80 and np.all(np.unique(group, return_counts=True)[1] == 20)
            assert min(truth.min(), pred.min()) > limits[0] and max(truth.max(), pred.max()) < limits[1]
            means = np.array([[v[group == g].mean() for v in (x, truth, pred)] for g in np.unique(group)])
            mean_x, mean_truth, mean_pred = means[np.argsort(means[:, 0])].T
            ax.axhline(0, color="#bbc4c7", lw=.65)
            ax.scatter(x, truth, s=3.0, c="#697981", alpha=.32, linewidths=0)
            ax.scatter(x, pred, s=3.5, c=color, alpha=.45, linewidths=0)
            ax.plot(mean_x, mean_truth, "--", c="#34454d", lw=1.05)
            ax.plot(mean_x, mean_pred, "o-", c=color, ms=2.6, lw=1.35)
            ax.text(.98, .97, label.removesuffix("\nordinary").replace("map", r"$\delta$"), ha="right", va="top", transform=ax.transAxes,
                    fontsize=7.4, color=color, linespacing=.96)
            ax.set(xlim=(-1.07,1.07), ylim=limits, xticks=[-1,0,1], yticks=ticks)
            ax.tick_params(length=2.5, width=.6, labelsize=8.5, pad=2.2)
            ax.spines[["right","top"]].set_visible(False)
            for edge in ("bottom","left"):
                ax.spines[edge].set(color="#919ea1", linewidth=.6)
    fig.text(.035, .595, r"$(\mathbf{p}^{B}_{+}-\mathbf{p}^{B}_{-})\cdot\hat{\mathbf{j}}$ (mm)",
             rotation=90, va="center", ha="center", fontsize=8.5)
    parts = [
        TextArea(part, textprops={"fontsize": 10.5})
        for part in ("Horizontal inertia", r"$R_x$", "(normalized)")
    ]
    rx = parts[1].get_children()[0]
    rx.set_transform(rx.get_transform() + ScaledTranslation(0, -.7 / 72, fig.dpi_scale_trans))
    xlabel = HPacker(children=parts, align="baseline", pad=0, sep=3)
    fig.add_artist(AnchoredOffsetbox(loc="center", child=xlabel, frameon=False,
                                     bbox_to_anchor=(.5475, .139), bbox_transform=fig.transFigure,
                                     pad=0, borderpad=0))
    simulated = Line2D([], [], ls="--", color="#34454d", lw=1.15)
    fig.legend([simulated], [r"Simulated ($W_+ - W_-$)"],
               loc="lower center", bbox_to_anchor=(.52, .018), frameon=False,
               fontsize=8.6, handlelength=1.8, handletextpad=.45)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"structure_prediction.{ext}", dpi=360, facecolor="white", bbox_inches="tight", pad_inches=0.025,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw()
