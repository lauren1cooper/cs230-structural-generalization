from _paths import OUT, FONT
"""Combine smooth-family test success with physical pairs sampled during meta-training."""
import json
import argparse
from matplotlib.lines import Line2D

from novel_family_relationships import HERE, RUN, SEED, STUDY, kg, np, plt
from episodes import KS, meta_examples, permutation


COURSES = ("signed", "four", "diverse", "mixed")
NAMES = ("Two lines", "Four functions", "Many smooth", "Smooth + rough")
COLORS = ("#166b65", "#a95025", "#72579f", "#377aa3")
MODEL_SHADES = {
    "affine": ("#a34c13", "#e2b894"),
    "set": ("#775298", "#cbb8d9"),
    "robust_gp": ("#345c99", "#acbfdc"),
    "attention": ("#006d62", "#a3cfc8"),
}


def training_pairs():
    # Replay the archived 1,200-step optimizer's episode draws, independent of outcomes.
    rng = np.random.default_rng([43725001, SEED])
    used = set()
    for _ in range(1200):
        k = KS[rng.integers(3)]
        ids = rng.integers(1536, size=24)
        if k == 64:
            used.update(ids)
    with np.load(RUN / "representation.npz") as data:
        source = {name: data[name] for name in data.files if name.startswith("meta_")}
    levels = source["meta_levels"]
    panels = []
    for course in COURSES:
        rows, laws = [], []
        # Take the first used episode for each fixed curve or specified curve type.
        meta_examples(source, SEED, max(used) + 1, 64, False, course, row_log=rows, law_log=laws)
        per_type = {"signed": 2, "four": 4, "diverse": 2, "mixed": 2}
        groups = {}
        for i in sorted(used):
            rule = permutation(levels, laws[i])
            if course == "signed":
                key = int(rule[0])
            elif course == "four":
                key = i % 4
            elif course == "mixed":
                key = i % 2
            else:
                key = i
            if key in groups:
                continue
            x, y = (source[name][rows[i]] for name in ("meta_xi", "meta_yi"))
            aligned = rule[x] == y
            groups[key] = (kg(levels[x]), kg(levels[y]), aligned)
            if len(groups) == per_type[course]:
                break
        assert len(groups) == per_type[course]
        panels.append(list(groups.values()))
    return panels


def draw(compare_models=False):
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "curriculum-success"})
    estimates = json.loads((STUDY / "final_supplement.json").read_text())["models"]
    fig = plt.figure(figsize=(7.05 if compare_models else 5.8, 2.96))
    main = fig.add_axes([.351, .33, .25, .60] if compare_models else [.09, .33, .35, .60])
    family_labels = [rf"$\mathcal{{F}}_{{{i}}}$" for i in range(1, len(COURSES) + 1)]
    outcomes = [(main, ["curriculum/" + course for course in COURSES], family_labels if compare_models else NAMES)]
    if compare_models:
        models = fig.add_axes([.067, .33, .25, .60], sharey=main)
        outcomes.append((models, ["core/affine", "core/set", "core/robust_gp", "core/attention"],
                         ["Affine", "Pooled set", "Robust GP", "Attention"]))
        main.tick_params(labelleft=False)
    for role, label, offset, color in (("matching", "Intact pairs", -.12, "#12627c"),
                                       ("permuted", "Shuffled pairs", .12, "#b16a34")):
        for axis, keys, _ in outcomes:
            for i, key in enumerate(keys):
                v = estimates[key][f"smooth/0.75/16/{role}/hit"]
                ink = fill = color
                if compare_models:
                    model = key.split("/")[1] if key.startswith("core/") else "attention"
                    dark, light = MODEL_SHADES[model]
                    ink = dark
                    fill = dark if role == "matching" else light
                axis.errorbar(i+offset, v["mean"], yerr=[[v["mean"]-v["lo"]], [v["hi"]-v["mean"]]],
                              fmt="o", ms=4.2, color=ink, markerfacecolor=fill, markeredgewidth=.7,
                              ecolor=fill, capsize=2, lw=1.05,
                              label=label if i == 0 else None)
    for axis, keys, names in outcomes:
        axis.set(xlim=(-.47, len(keys)-.53), ylim=(0, 60), yticks=[0, 20, 40, 60],
                 xticks=range(len(keys)))
        if compare_models and axis is main:
            axis.set_xticklabels(names, fontsize=10)
            axis.set_xlabel("Attention model", fontsize=9, color=MODEL_SHADES["attention"][0], labelpad=4)
        else:
            axis.set_xticklabels(names, rotation=36, ha="right", rotation_mode="anchor", fontsize=8)
        axis.grid(axis="y", color="#e0e5e6", lw=.55)
    (models if compare_models else main).set_ylabel("Reaches within 10 mm (%)")
    handles, labels = main.get_legend_handles_labels()
    if compare_models:
        handles = [Line2D([], [], marker="o", linestyle="none", markersize=4.5,
                          markeredgewidth=.7, markeredgecolor="#565656", markerfacecolor=shade)
                   for shade in ("#565656", "#c9c9c9")]
        labels = ["Intact history pairs", "Shuffled history pairs"]
        for tick, key in zip(models.get_xticklabels(), MODEL_SHADES):
            tick.set_color(MODEL_SHADES[key][0])
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(.334 if compare_models else .265,.01), ncols=2, frameon=False,
               fontsize=8, handlelength=1, columnspacing=.8, handletextpad=.3)

    grid = fig.add_gridspec(2, 2, left=.695 if compare_models else .565, right=.976,
                            bottom=.25 if compare_models else .17, top=.92 if compare_models else .96,
                            hspace=.27 if compare_models else .16, wspace=.18)
    rule_color, exception_color = "#617b2c", "#b54c79"
    panels = training_pairs()
    for i, groups in enumerate(panels):
        ax = fig.add_subplot(grid[i//2, i%2])
        if compare_models:
            ax.text(.02, 1.015, family_labels[i], transform=ax.transAxes, fontsize=9, va="bottom")
        for j, (x, y, aligned) in enumerate(groups):
            color = rule_color if compare_models else COLORS[j]
            marker = ("o", "^", "s", "D")[j] if compare_models else "o"
            ax.scatter(x[~aligned], y[~aligned], s=2.8, color=exception_color if compare_models else "#98a0a5",
                       alpha=.8 if compare_models else .55, lw=0, zorder=1)
            ax.scatter(x[aligned], y[aligned], s=3.8, color=color, marker=marker, lw=0, zorder=2)
        ax.set(xlim=(.055,.545), ylim=(.055,.545), xticks=[.1,.5], yticks=[.1,.5], aspect="equal")
        ax.tick_params(labelleft=i%2 == 0, labelbottom=i >= 2, labelsize=8)
    fig.text(.627 if compare_models else .495, .565, r"$R_y$ (kg)", rotation=90, va="center", fontsize=9)
    fig.text(.836 if compare_models else .77, .122 if compare_models else .042, r"$R_x$ (kg)", ha="center", fontsize=9)
    if compare_models:
        scatter_key = [Line2D([], [], marker="o", linestyle="none", markersize=4, color=c)
                       for c in (rule_color, exception_color)]
        fig.legend(scatter_key, ["Within family", "Deviation"], loc="lower center",
                   bbox_to_anchor=(.836, .01), ncols=2, frameon=False, fontsize=8,
                   handlelength=.7, columnspacing=.65, handletextpad=.3)
    for ax in fig.axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set(color="#9ba9ab", lw=.65)
        ax.tick_params(length=2, width=.65, pad=2)
        ax.set_axisbelow(True)
    for ext in ("pdf", "svg", "png"):
        name = "attention_success_with_models" if compare_models else "curriculum_success"
        fig.savefig(OUT / f"{name}.{ext}", dpi=360, facecolor="white",
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-models", action="store_true")
    draw(parser.parse_args().compare_models)
