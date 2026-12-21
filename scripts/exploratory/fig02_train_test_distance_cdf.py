#!/usr/bin/env python
"""Exploratory figure 02: cumulative distribution of the train-test distance.

Same data and definition as figure 01 (and as the paper): for every out-of-distribution
test molecule, the distance to each of its 5 nearest molecules in the 72 % training
subset, all 10 folds. Figure 01 shows boxes; this one shows the whole distribution as an
empirical CDF, which makes shifts in the tails and crossing curves visible.

Input : datasets/TDC/all_splitters_nearest_distances.csv  (frozen, read-only)
Output: assets/exploratory/02_train_test_distance_cdf/
            tanimoto_cdf.{png,pdf}              one panel per dataset, one curve per splitter
            tmd_cdf.{png,pdf}                   same for Tree Mover's Distance
            tanimoto_cdf_by_splitter.{png,pdf}  one panel per splitter, one curve per dataset
            cdf_curves.csv                      the plotted curves

Run: python scripts/exploratory/fig02_train_test_distance_cdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as st  # noqa: E402
from fig01_train_test_distance_per_dataset import load  # noqa: E402

FOLDER = "02_train_test_distance_cdf"
GRID_POINTS = 501
Curves = Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]]


def ecdf_curves(df: pd.DataFrame) -> Curves:
    """ECDF on a fixed grid for every metric x dataset x splitter."""
    curves: Curves = {}
    for metric in ("tanimoto", "tmd"):
        for dataset, block in df.groupby("dataset", observed=True):
            upper = 1.0 if metric == "tanimoto" else float(block[metric].quantile(0.995))
            grid = np.linspace(0.0, upper, GRID_POINTS)
            for splitter, values in block.groupby("split", observed=True)[metric]:
                ordered = np.sort(values.to_numpy())
                curves[(metric, str(dataset), str(splitter))] = (
                    grid,
                    np.searchsorted(ordered, grid, side="right") / len(ordered),
                )
    return curves


def curves_frame(curves: Curves) -> pd.DataFrame:
    rows = [
        pd.DataFrame({"metric": metric, "dataset": dataset, "split": splitter, "distance": grid, "cdf": cdf})
        for (metric, dataset, splitter), (grid, cdf) in curves.items()
    ]
    return pd.concat(rows, ignore_index=True).round({"distance": 4, "cdf": 5})


def _style_axis(ax) -> None:
    ax.axhline(0.5, color=st.REFERENCE, linewidth=0.8, linestyle=":", zorder=1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])


def per_dataset_figure(curves: Curves, metric: str) -> plt.Figure:
    shared_x = metric == "tanimoto"
    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), sharey=True, sharex=shared_x)
    fig.subplots_adjust(left=0.06, right=0.992, top=0.895, bottom=0.185, wspace=0.08, hspace=0.24)

    for ax, dataset in zip(axes.flat, st.DATASETS):
        for splitter in st.SPLITTERS[::-1]:  # random drawn last, on top
            grid, cdf = curves[(metric, dataset, splitter)]
            is_random = splitter == "random"
            ax.plot(
                grid,
                cdf,
                color=st.SPLITTER_COLORS[splitter],
                linestyle=st.SPLITTER_LINESTYLES[splitter],
                linewidth=3.0 if is_random else 1.9,
                zorder=5 if is_random else 3,
            )
        _style_axis(ax)
        st.panel_label(ax, dataset)
        ax.set_xlim(0, 1.0 if shared_x else curves[(metric, dataset, "random")][0][-1])
    for ax in axes[-1]:
        ax.set_xlabel(st.bold("Tanimoto distance" if shared_x else "TMD (scale differs per panel)"))
    for ax in axes[:, 0]:
        ax.set_ylabel(st.bold("Cumulative fraction"))

    handles = [
        Line2D(
            [],
            [],
            color=st.SPLITTER_COLORS[name],
            linestyle=st.SPLITTER_LINESTYLES[name],
            linewidth=3.0 if name == "random" else 1.9,
            label=st.SPLITTER_NAMES[name] + (" (baseline)" if name == "random" else ""),
        )
        for name in st.SPLITTERS
    ]
    st.framed_legend(fig, handles, ncol=6, y=0.012, handlelength=2.6, columnspacing=2.0)
    st.title(
        fig,
        ("Tanimoto" if shared_x else "Tree Mover's") + " distance between test and training molecules: CDF per dataset",
    )
    return fig


def per_splitter_figure(curves: Curves) -> plt.Figure:
    fig, axes = plt.subplots(3, 4, figsize=(20, 15), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.06, right=0.992, top=0.91, bottom=0.07, wspace=0.08, hspace=0.24)
    flat = list(axes.flat)
    for ax, splitter in zip(flat, st.SPLITTERS):
        for dataset in st.DATASETS:
            grid, cdf = curves[("tanimoto", dataset, splitter)]
            ax.plot(grid, cdf, color=st.DATASET_COLORS[dataset], linewidth=2.0)
        _style_axis(ax)
        st.panel_label(ax, st.SPLITTER_NAMES[splitter])
        ax.set_xlim(0, 1)
    legend_ax = flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[Line2D([], [], color=st.DATASET_COLORS[d], linewidth=2.4, label=d) for d in st.DATASETS],
        loc="center",
        ncol=2,
        frameon=True,
        edgecolor="gray",
        fontsize=st.SIZE_LEGEND + 2,
        title=st.bold("Dataset"),
        title_fontsize=st.SIZE_LEGEND + 4,
    )
    for ax in list(axes[-1][:3]) + [axes[1][3]]:
        ax.set_xlabel(st.bold("Tanimoto distance"))
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(st.bold("Cumulative fraction"))
    st.title(fig, "Tanimoto distance between test and training molecules: CDF per splitter", y=0.975)
    return fig


def main() -> None:
    st.apply_style()
    df = load()
    curves = ecdf_curves(df)

    out_dir = st.OUTPUT_ROOT / FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    curves_frame(curves).to_csv(out_dir / "cdf_curves.csv", index=False)

    figures = {
        "tanimoto_cdf": per_dataset_figure(curves, "tanimoto"),
        "tmd_cdf": per_dataset_figure(curves, "tmd"),
        "tanimoto_cdf_by_splitter": per_splitter_figure(curves),
    }
    for name, fig in figures.items():
        for path in st.save(fig, FOLDER, name):
            print(f"wrote {path.relative_to(st.REPO)}")
        plt.close(fig)

    # cross-check against figure 01: where each curve crosses 0.5 is the median
    for dataset, splitter in [("HERG", "umap"), ("HIV", "random"), ("AMES", "datasail")]:
        grid, cdf = curves[("tanimoto", dataset, splitter)]
        print(f"median from CDF  {dataset:8s} {splitter:10s} {grid[np.searchsorted(cdf, 0.5)]:.3f}")


if __name__ == "__main__":
    main()
