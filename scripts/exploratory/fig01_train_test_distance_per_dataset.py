#!/usr/bin/env python
"""Exploratory figure 01: train-test distance for every splitter, one panel per dataset.

The paper reports this quantity pooled over all eight datasets
(``assets/figures/distance_distribution``). Pooling hides that the same splitter
can behave very differently from one dataset to the next, so this figure keeps the
paper's definition and its data and only stops pooling.

Definition (unchanged from the paper, ``notebooks/paper/01_figures.ipynb``): for every
out-of-distribution test molecule, the distance to each of its 5 nearest molecules in
the training set (72 % subset of the train file), over all 10 folds. Two distances:
Tanimoto (Jaccard on ECFP4, 2048 bits) and Tree Mover's Distance (TMD).

Input : datasets/TDC/all_splitters_nearest_distances.csv  (frozen, read-only)
Output: assets/exploratory/01_train_test_distance_per_dataset/
            tanimoto.{png,pdf}   box plots per dataset
            tmd.{png,pdf}        same for TMD
            summary.{png,pdf}    medians as a dataset x splitter grid
            summary_stats.csv    the numbers behind all three

Run: python scripts/exploratory/fig01_train_test_distance_per_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as st  # noqa: E402

SOURCE = "datasets/TDC/all_splitters_nearest_distances.csv"
FOLDER = "01_train_test_distance_per_dataset"
METRICS = {
    "tanimoto": "Tanimoto distance to the 5 nearest training molecules",
    "tmd": "Tree Mover's Distance to the 5 nearest training molecules",
}
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]


def load() -> pd.DataFrame:
    return pd.read_csv(
        st.REPO / SOURCE,
        usecols=["tanimoto", "tmd", "split", "dataset", "index"],
        dtype={"tanimoto": "float32", "tmd": "float32", "split": "category", "dataset": "category", "index": "int8"},
    ).rename(columns={"index": "fold"})


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset x splitter x metric: quantiles, fold-median spread, counts."""
    rows = []
    for metric in METRICS:
        grouped = df.groupby(["dataset", "split"], observed=True)[metric]
        quantiles = grouped.quantile(QUANTILES).unstack()
        quantiles.columns = ["p05", "p25", "median", "p75", "p95"]
        fold_medians = df.groupby(["dataset", "split", "fold"], observed=True)[metric].median()
        fold_stats = fold_medians.groupby(["dataset", "split"], observed=True).agg(
            fold_median_min="min", fold_median_max="max"
        )
        block = quantiles.join(fold_stats).join(grouped.size().rename("n_values")).reset_index()
        block.insert(2, "metric", metric)
        rows.append(block)
    out = pd.concat(rows, ignore_index=True)
    random_median = out[out["split"] == "random"].set_index(["dataset", "metric"])["median"]
    out["median_minus_random"] = out["median"] - out.set_index(["dataset", "metric"]).index.map(random_median).values
    return out


def dataset_sizes() -> Dict[str, int]:
    sizes = {}
    for dataset in st.DATASETS:
        path = st.REPO / "datasets" / "TDC" / dataset / f"{dataset}_standardize.csv"
        with open(path, "rb") as handle:
            sizes[dataset] = sum(1 for _ in handle) - 1
    return sizes


def splitter_order(stats: pd.DataFrame, df: pd.DataFrame) -> List[str]:
    """Random first (the baseline), then by Tanimoto median pooled over datasets, as in the paper."""
    pooled = df.groupby("split", observed=True)["tanimoto"].median().sort_values()
    return ["random"] + [name for name in pooled.index if name != "random"]


def box_figure(
    df: pd.DataFrame, stats: pd.DataFrame, metric: str, order: List[str], sizes: Dict[str, int]
) -> plt.Figure:
    fold_medians = df.groupby(["dataset", "split", "fold"], observed=True)[metric].median()
    table = stats[stats["metric"] == metric].set_index(["dataset", "split"])
    shared_x = metric == "tanimoto"

    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.992, top=0.895, bottom=0.125, wspace=0.10, hspace=0.26)
    y_positions = np.arange(len(order))[::-1]  # first splitter at the top

    for ax, dataset in zip(axes.flat, st.DATASETS):
        x_max = 1.0 if shared_x else float(table.loc[dataset]["p95"].max()) * 1.2
        random_median = float(table.loc[(dataset, "random"), "median"])
        ax.axvline(random_median, color=st.REFERENCE, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)

        for y, splitter in zip(y_positions, order):
            row = table.loc[(dataset, splitter)]
            color = st.SPLITTER_COLORS[splitter]
            box_y = y + 0.11
            ax.plot([row["p05"], row["p95"]], [box_y, box_y], color=st.EDGE, linewidth=1.1, zorder=2)
            for cap in (row["p05"], row["p95"]):
                ax.plot([cap, cap], [box_y - 0.09, box_y + 0.09], color=st.EDGE, linewidth=1.1, zorder=2)
            ax.barh(
                box_y,
                row["p75"] - row["p25"],
                left=row["p25"],
                height=0.46,
                color=color,
                edgecolor=st.EDGE,
                linewidth=1.0,
                zorder=3,
            )
            ax.plot([row["median"]] * 2, [box_y - 0.23, box_y + 0.23], color=st.EDGE, linewidth=1.5, zorder=4)
            folds = fold_medians.loc[(dataset, splitter)].to_numpy()
            ax.scatter(
                folds,
                np.full(folds.shape, y - 0.3),
                s=14,
                color=st.darken(color),
                alpha=0.85,
                edgecolors=st.SURFACE,
                linewidths=0.4,
                zorder=5,
            )
            label = f"{row['median']:.2f}" if shared_x else f"{row['median']:.0f}"
            ax.text(
                1.0,
                y,
                label,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=st.SIZE_ANNOT,
                color=st.INK,
                bbox={"facecolor": st.SURFACE, "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
                zorder=6,
            )

        st.panel_label(ax, dataset)
        ax.set_xlim(0, x_max)
        ax.set_ylim(-0.62, len(order) - 0.45)
        ax.set_yticks(y_positions)
        ax.set_yticklabels([st.bold(st.SPLITTER_NAMES[name]) for name in order])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="both", linestyle="--", alpha=0.6)
    for ax in axes[-1]:
        ax.set_xlabel(st.bold("Tanimoto distance" if shared_x else "TMD (scale differs per panel)"))

    st.title(
        fig, ("Tanimoto" if shared_x else "Tree Mover's") + " distance between test and training molecules, per dataset"
    )
    neutral = "#cfcfcf"
    handles = [
        Patch(
            facecolor=neutral,
            edgecolor=st.EDGE,
            label=st.tex("Middle 50 % of values; line = 5th to 95th percentile"),
        ),
        Line2D([], [], color=st.EDGE, linewidth=1.5, label="Median over all folds"),
        Line2D([], [], marker="o", linestyle="", color=st.EDGE, markersize=4.5, label="Median of each fold (10)"),
        Line2D([], [], color=st.REFERENCE, linestyle=(0, (4, 3)), linewidth=1.1, label="Random-split median"),
    ]
    st.framed_legend(fig, handles, ncol=4, y=0.012, handlelength=1.6, columnspacing=1.8)
    return fig


def summary_figure(stats: pd.DataFrame, order: List[str]) -> plt.Figure:
    table = stats[stats["metric"] == "tanimoto"]
    median = table.pivot(index="split", columns="dataset", values="median").loc[order, st.DATASETS]
    delta = table.pivot(index="split", columns="dataset", values="median_minus_random").loc[order, st.DATASETS]
    names = [st.SPLITTER_NAMES[name] for name in order]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8.6), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.84, bottom=0.14, wspace=0.10)
    limit = float(np.abs(delta.to_numpy()).max())
    st.heatmap(axes[0], median, ".2f", names)
    st.heatmap(axes[1], delta, "+.2f", names, vmin=-limit, vmax=limit)
    axes[0].set_title(st.bold("Median Tanimoto distance"), fontsize=st.SIZE_PANEL + 2, pad=16)
    axes[1].set_title(st.bold("Increase over the random split"), fontsize=st.SIZE_PANEL + 2, pad=16)
    st.panel_letter(axes[0], "a", x=-0.42, y=1.04)
    st.panel_letter(axes[1], "b", x=-0.06, y=1.04)
    st.title(fig, "Train-test distance: every splitter on every dataset", y=0.975)
    return fig


def main() -> None:
    st.apply_style()
    df = load()
    stats = summarise(df)
    order = splitter_order(stats, df)
    sizes = dataset_sizes()

    out_dir = st.OUTPUT_ROOT / FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_out = stats.copy()
    stats_out["dataset"] = pd.Categorical(stats_out["dataset"], st.DATASETS, ordered=True)
    stats_out["split"] = pd.Categorical(stats_out["split"], order, ordered=True)
    stats_out.sort_values(["metric", "dataset", "split"]).round(4).to_csv(out_dir / "summary_stats.csv", index=False)

    figures = {
        "tanimoto": box_figure(df, stats, "tanimoto", order, sizes),
        "tmd": box_figure(df, stats, "tmd", order, sizes),
        "summary": summary_figure(stats, order),
    }
    for name, fig in figures.items():
        for path in st.save(fig, FOLDER, name):
            print(f"wrote {path.relative_to(st.REPO)}")
        plt.close(fig)

    check = stats[(stats["metric"] == "tanimoto")].pivot(index="split", columns="dataset", values="median")
    print(check.loc[order, st.DATASETS].round(3).to_string())


if __name__ == "__main__":
    main()
