#!/usr/bin/env python
"""Exploratory figure 03: SIMPD spatial statistics for every published split.

SIMPD (Landrum et al., "SIMPD: an algorithm for generating simulated time splits for
validating machine learning approaches", J. Cheminform. 2023) describes a split with two
cumulative curves over a Tanimoto distance threshold t:

    G(t)  fraction of test molecules whose nearest *other test* molecule is within t
    F(t)  fraction of test molecules whose nearest molecule in a bootstrap sample of
          train + test is within t

and the single number sum(G) - sum(F) (t = 0, 0.01, ..., 1). Positive: test molecules are
closer to each other than to the rest, so the test set sits apart from the training set
(what a time split looks like). Near zero or negative: test and training molecules are
interleaved (what a random split looks like).

Computed with ``alinemol.splitters.spatial_statistics`` (same numbers as
``splito.simpd.distance.modified_spatial_stats_dmat``) on the frozen Tanimoto distance
matrices, for the same train/test sets as figures 01 and 02: the out-of-distribution test
file against the 72 % training subset of the train file, all folds.

Input : datasets/TDC/<dataset>/Jaccard_distance.npy, <dataset>_standardize.csv, split/<splitter>/*.csv
Output: assets/exploratory/03_simpd_spatial_statistics/
            sum_g_minus_f.{png,pdf}     the SIMPD number per dataset, splitter and fold
            g_minus_f_curves.{png,pdf}  the curve G(t) - F(t) it sums up
            *_train_only.{png,pdf}      both again with the bootstrap drawn from training molecules only
            summary.{png,pdf}           medians as a dataset x splitter grid, two variants
            spatial_stats.csv           one row per dataset x splitter x fold
            curves.csv                  fold-averaged G(t) and F(t)

Run: python scripts/exploratory/fig03_simpd_spatial_statistics.py            (reuses the CSVs if present)
     python scripts/exploratory/fig03_simpd_spatial_statistics.py --recompute
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as st  # noqa: E402

FOLDER = "03_simpd_spatial_statistics"
VARIANTS = {"simpd": True, "train_only": False}  # include_test_in_bootstrap
VALUE = "sum_G_minus_sum_F"


def compute() -> Tuple[pd.DataFrame, pd.DataFrame]:
    from alinemol.splitters import spatial_statistics
    from alinemol.utils.split_utils import retrive_index, sklearn_stratified_random_split

    rows, curve_rows = [], []
    for dataset in st.DATASETS:
        started = time.time()
        root = st.REPO / "datasets" / "TDC" / dataset
        original = pd.read_csv(root / f"{dataset}_standardize.csv")
        matrix = np.load(root / "Jaccard_distance.npy")
        for splitter in st.SPLITTERS:
            split_dir = root / "split" / splitter
            folds = sorted(int(p.stem.split("_")[1]) for p in split_dir.glob("test_*.csv"))
            sums = {name: {"G": [], "F": []} for name in VARIANTS}
            for fold in folds:
                id_df = pd.read_csv(split_dir / f"train_{fold}.csv")
                test_df = pd.read_csv(split_dir / f"test_{fold}.csv")
                x_train, *_ = sklearn_stratified_random_split(
                    np.array(id_df["smiles"]), np.array(id_df["label"]), (0.72, 0.08, 0.2)
                )
                train_idx = np.asarray(retrive_index(original, pd.DataFrame({"smiles": x_train})))
                test_idx = np.asarray(retrive_index(original, test_df))
                row = {
                    "dataset": dataset,
                    "split": splitter,
                    "fold": fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                }
                for name, include_test in VARIANTS.items():
                    out = spatial_statistics(
                        train_idx, test_idx, distance_matrix=matrix, include_test_in_bootstrap=include_test
                    )
                    suffix = "" if name == "simpd" else "_train_only"
                    row[f"sum_G{suffix}"] = out["sum_G"]
                    row[f"sum_F{suffix}"] = out["sum_F"]
                    row[f"{VALUE}{suffix}"] = out[VALUE]
                    sums[name]["G"].append(out["G"])
                    sums[name]["F"].append(out["F"])
                    thresholds = out["thresholds"]
                rows.append(row)
            curve_rows.append(
                pd.DataFrame(
                    {
                        "dataset": dataset,
                        "split": splitter,
                        "threshold": thresholds,
                        "G": np.mean(sums["simpd"]["G"], axis=0),
                        "F": np.mean(sums["simpd"]["F"], axis=0),
                        "F_train_only": np.mean(sums["train_only"]["F"], axis=0),
                    }
                )
            )
        print(f"{dataset}: {time.time() - started:.0f} s", flush=True)
        del matrix
    return pd.DataFrame(rows), pd.concat(curve_rows, ignore_index=True)


TITLE_TAG = {"simpd": "SIMPD default", "train_only": "train-only variant"}


def dot_figure(stats: pd.DataFrame, variant: str) -> plt.Figure:
    column = VALUE if variant == "simpd" else f"{VALUE}_train_only"
    order: List[str] = st.SPLITTERS
    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.17, right=0.992, top=0.895, bottom=0.125, wspace=0.10, hspace=0.24)
    y_positions = np.arange(len(order))[::-1]
    low, high = stats[column].min(), stats[column].max()
    pad = 0.06 * (high - low)

    for ax, dataset in zip(axes.flat, st.DATASETS):
        block = stats[stats["dataset"] == dataset]
        random_median = float(block.loc[block["split"] == "random", column].median())
        ax.axvline(0, color=st.INK, linewidth=1.0, zorder=1)
        ax.axvline(random_median, color=st.REFERENCE, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        for y, splitter in zip(y_positions, order):
            values = block.loc[block["split"] == splitter, column].to_numpy()
            color = st.SPLITTER_COLORS[splitter]
            ax.scatter(
                values,
                np.full(values.shape, y),
                s=60,
                color=color,
                edgecolors=st.EDGE,
                linewidths=0.6,
                alpha=0.9,
                zorder=3,
            )
            median = float(np.median(values))
            ax.plot([median, median], [y - 0.36, y + 0.36], color=st.INK, linewidth=1.8, zorder=4)
            ax.text(
                1.0,
                y,
                st.signed(median),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=st.SIZE_ANNOT,
                color=st.INK,
                bbox={"facecolor": st.SURFACE, "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
                zorder=6,
            )
        st.panel_label(ax, dataset)
        ax.set_xlim(low - pad, max(high, 0.0) + 4.5 * pad)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_yticks(y_positions)
        ax.set_yticklabels([st.bold(st.SPLITTER_NAMES[name]) for name in order])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="both", linestyle="--", alpha=0.6)
    label = r"$\boldsymbol{\Sigma G - \Sigma F}$" if st.USE_LATEX else r"$\Sigma G - \Sigma F$"
    for ax in axes[-1]:
        ax.set_xlabel(label)

    st.title(fig, f"SIMPD spatial statistics per split ({TITLE_TAG[variant]})")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="#cfcfcf",
            markeredgecolor=st.EDGE,
            markersize=7,
            label="One fold",
        ),
        Line2D([], [], color=st.INK, linewidth=1.8, label="Median over folds"),
        Line2D([], [], color=st.REFERENCE, linestyle=(0, (4, 3)), linewidth=1.1, label="Random-split median"),
        Line2D([], [], color=st.INK, linewidth=1.0, label="Zero"),
    ]
    st.framed_legend(fig, handles, ncol=4, y=0.012, handlelength=1.6, columnspacing=1.8)
    return fig


def curve_figure(curves: pd.DataFrame, variant: str) -> plt.Figure:
    f_column = "F" if variant == "simpd" else "F_train_only"
    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.07, right=0.992, top=0.895, bottom=0.185, wspace=0.08, hspace=0.24)
    for ax, dataset in zip(axes.flat, st.DATASETS):
        block = curves[curves["dataset"] == dataset]
        ax.axhline(0, color=st.INK, linewidth=1.0, zorder=1)
        for splitter in st.SPLITTERS[::-1]:
            rows = block[block["split"] == splitter]
            is_random = splitter == "random"
            ax.plot(
                rows["threshold"],
                rows["G"] - rows[f_column],
                color=st.SPLITTER_COLORS[splitter],
                linestyle=st.SPLITTER_LINESTYLES[splitter],
                linewidth=3.0 if is_random else 1.9,
                zorder=5 if is_random else 3,
            )
        st.panel_label(ax, dataset)
        ax.set_xlim(0, 1)
    for ax in axes[-1]:
        ax.set_xlabel(
            st.bold("Tanimoto distance threshold")
            if not st.USE_LATEX
            else r"\textbf{Tanimoto distance threshold} $\boldsymbol{t}$"
        )
    label = r"$\boldsymbol{G(t) - F(t)}$" if st.USE_LATEX else r"$G(t) - F(t)$"
    for ax in axes[:, 0]:
        ax.set_ylabel(label)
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
    st.title(fig, f"SIMPD spatial statistics: the curve behind the number ({TITLE_TAG[variant]})")
    return fig


def summary_figure(stats: pd.DataFrame) -> plt.Figure:
    order = st.SPLITTERS
    names = [st.SPLITTER_NAMES[name] for name in order]
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.6), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.84, bottom=0.14, wspace=0.10)
    panels = [
        (axes[0], VALUE, "SIMPD default: bootstrap of train + test", "a", -0.42),
        (axes[1], f"{VALUE}_train_only", "Variant: bootstrap of train only", "b", -0.06),
    ]
    for ax, column, title, letter, x in panels:
        frame = stats.groupby(["split", "dataset"])[column].median().unstack().loc[order, st.DATASETS]
        limit = float(np.abs(frame.to_numpy()).max())
        st.heatmap(ax, frame, "+.1f", names, vmin=-limit, vmax=limit)
        ax.set_title(st.bold(title), fontsize=st.SIZE_PANEL + 2, pad=16)
        st.panel_letter(ax, letter, x=x, y=1.04)
    st.title(fig, "SIMPD spatial statistics: median over folds", y=0.975)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recompute", action="store_true", help="recompute even if the CSVs exist")
    args = parser.parse_args()

    out_dir = st.OUTPUT_ROOT / FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path, curves_path = out_dir / "spatial_stats.csv", out_dir / "curves.csv"
    if args.recompute or not (stats_path.is_file() and curves_path.is_file()):
        stats, curves = compute()
        stats.round(4).to_csv(stats_path, index=False)
        curves.round(5).to_csv(curves_path, index=False)
    stats, curves = pd.read_csv(stats_path), pd.read_csv(curves_path)

    st.apply_style()
    figures = {
        "sum_g_minus_f": dot_figure(stats, "simpd"),
        "sum_g_minus_f_train_only": dot_figure(stats, "train_only"),
        "g_minus_f_curves": curve_figure(curves, "simpd"),
        "g_minus_f_curves_train_only": curve_figure(curves, "train_only"),
        "summary": summary_figure(stats),
    }
    for name, fig in figures.items():
        for path in st.save(fig, FOLDER, name):
            print(f"wrote {path.relative_to(st.REPO)}")
        plt.close(fig)

    table = stats.groupby(["split", "dataset"])[VALUE].median().unstack().loc[st.SPLITTERS, st.DATASETS]
    print(f"{len(stats)} splits")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
