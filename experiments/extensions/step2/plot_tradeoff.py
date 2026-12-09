"""Render validation operating points and the accuracy-budget detail."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


def render(output):
    global_grid = pd.read_csv(output / "global_grid.csv")
    gate_grid = pd.read_csv(output / "margin_grid.csv")
    selected = pd.read_csv(output / "comparison.csv").set_index("point")
    refits = pd.read_csv(output / "frozen_head/comparison.csv").set_index("method")
    x, y = "delta_accuracy_pp", "delta_tail_recall_pp"
    source_x, source_y = "accuracy", "tail_recall"
    # At each accuracy, retain its best tail point, then remove dominated points.
    frontier = (gate_grid.groupby("n_correct", as_index=False).agg({x: "first", y: "max"})
                .sort_values(x, ascending=False))
    frontier = frontier[frontier[y].gt(frontier[y].cummax().shift(fill_value=float("-inf")))]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a3afb9", "axes.labelcolor": "#182835",
                         "text.color": "#182835", "xtick.color": "#4a5d6a", "ytick.color": "#4a5d6a"})
    navy, blue, green, red, muted = "#24446b", "#117d96", "#487739", "#b44935", "#687d8a"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw={"width_ratios": [1.13, 1]})
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="both", alpha=.20)
        ax.axvline(-.20, color=muted, lw=1, ls="--")
        ax.plot(global_grid[x], global_grid[y], ".", ms=6, color=navy, zorder=3)
        ax.plot(frontier[x], frontier[y], ".", ms=2.6, color=blue, zorder=2)
        ax.scatter(selected.loc["raw", x], selected.loc["raw", y],
                   color=navy, edgecolor="white", s=63, marker="s", zorder=5)
        for point, color, marker in (("global_formal", navy, "s"), ("gate_formal_tail", blue, "D"),
                                     ("global_budget", navy, "o"), ("gate_budget", blue, "D")):
            if point in selected.index:
                ax.scatter(selected.loc[point, x], selected.loc[point, y], color=color,
                           marker=marker, s=67, edgecolor="white", linewidth=.95, zorder=5)
        for method, marker in (("balanced_head", "^"), ("balanced_head_kd", "v")):
            dx = (refits.loc[method, source_x] - refits.loc["original_head", source_x]) * 100
            dy = (refits.loc[method, source_y] - refits.loc["original_head", source_y]) * 100
            ax.scatter(dx, dy, marker=marker, color=green, s=77, edgecolor="white", zorder=5)
        for point, marker in (("train_prior_05", "P"), ("train_prior_10", "X")):
            if point in selected.index:
                ax.scatter(selected.loc[point, x], selected.loc[point, y], color=red,
                           marker=marker, s=80, edgecolor="white", zorder=5)
        ax.set_xlabel("Overall accuracy change (percentage points)")
    left.set_ylabel("Tail recall change (percentage points)")
    xs = selected[x].tolist()
    left.set_xlim(min(-1.48, min(xs) - .10), max(.37, max(xs) + .10))
    left.set_ylim(min(-.55, selected[y].min() - .5), max(9.0, selected[y].max() + .5))
    right.set_xlim(-.245, -.08)
    right.set_ylim(3.55, 4.65)
    right.set_title("Detail near the 0.20 pp budget", loc="left", pad=10, fontsize=11)
    left.set_title("Selected operating points", loc="left", pad=10, fontsize=11)
    for point, note, xytext in (("global_budget", "Global  τ = 1.0", (30, -25)),
                               ("gate_budget", "Gated  τ = 8.0", (-16, 14))):
        row = selected.loc[point]
        right.annotate(note, (row[x], row[y]), xytext=xytext, textcoords="offset points",
                       ha="center", fontsize=9, arrowprops={"arrowstyle": "-", "color": muted})
    handles = [
        Line2D([], [], color=navy, marker=".", linestyle="", label="Global correction grid"),
        Line2D([], [], color=blue, marker=".", linestyle="", label="Gate frontier"),
        Line2D([], [], color=green, marker="^", linestyle="", label="Balanced head"),
        Line2D([], [], color=green, marker="v", linestyle="", label="Balanced head + KD"),
    ]
    if "train_prior_05" in selected.index:
        handles += [
            Line2D([], [], color=red, marker="P", linestyle="", label="Train prior  τ = 0.5"),
            Line2D([], [], color=red, marker="X", linestyle="", label="Train prior  τ = 1.0"),
        ]
    fig.suptitle("Validation trade-off on split 42, training seed 0", x=.085, ha="left",
                 y=.97, fontsize=15, fontweight="semibold")
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False,
               fontsize=9, bbox_to_anchor=(.52, .015))
    fig.subplots_adjust(left=.085, right=.98, top=.83, bottom=.235, wspace=.23)
    fig.savefig(output / "tradeoff.png", dpi=180, facecolor="white")
    fig.savefig(output / "tradeoff.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/long_tail_step2"))
    render(parser.parse_args().output)
