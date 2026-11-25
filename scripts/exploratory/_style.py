"""Shared look for exploratory (non-paper) figures.

The look follows the paper figures (``alinemol/utils/plot_utils.py`` and
``notebooks/paper/01_figures.ipynb``): LaTeX text in Computer Modern, bold titles and axis
labels, seaborn ``whitegrid`` with a dashed grid, the Set2 palette, ``coolwarm`` heatmaps.
Every script in ``scripts/exploratory/`` imports names, order and colours from here so the
figures read as one family.

Set2 has 8 colours and there are 11 splitters. The paper's box plots simply cycle the
palette, so UMAP, Lo-Hi and DataSAIL repeat the colours of Random, Scaffold and Scaffold
generic. The same assignment is used here; in line plots the three repeats are dashed.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import seaborn as sns

REPO = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO / "assets" / "exploratory"

# Order and names follow datasets/config.yml and alinemol.utils.plot_utils.SPLIT_TYPPE_MAPPING.
DATASETS: List[str] = ["CYP1A2", "CYP2C9", "CYP2C19", "CYP2D6", "CYP3A4", "HIV", "AMES", "HERG"]
SPLITTER_NAMES: Dict[str, str] = {
    "random": "Random",
    "scaffold": "Scaffold",
    "scaffold_generic": "Scaffold generic",
    "molecular_weight": "Molecular weight",
    "molecular_weight_reverse": "Molecular weight reverse",
    "molecular_logp": "Molecular logP",
    "kmeans": "K-means",
    "max_dissimilarity": "Max dissimilarity",
    "umap": "UMAP",
    "hi": "Lo-Hi",
    "datasail": "DataSAIL",
}
SPLITTERS: List[str] = list(SPLITTER_NAMES)

# Paper palette
PALETTE: List[Tuple[float, float, float]] = list(sns.color_palette("Set2", 8))
SPLITTER_COLORS = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(SPLITTERS)}
SPLITTER_LINESTYLES = {name: "-" if i < len(PALETTE) else (0, (4, 2)) for i, name in enumerate(SPLITTERS)}
DATASET_COLORS = {name: PALETTE[i] for i, name in enumerate(DATASETS)}
HEATMAP_CMAP = "coolwarm"

# Ink and surface (text stays in ink colours; colour is carried by the marks)
INK = "#191919"
INK_SECONDARY = "#555555"
EDGE = "#4d4d4d"  # box and marker outlines, as seaborn draws them
REFERENCE = "#4d4d4d"  # reference lines (random split)
SURFACE = "#ffffff"

USE_LATEX = shutil.which("latex") is not None
_TEX_ESCAPES = {
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "#": r"\#",
    "…": r"\ldots{}",
    "–": "--",
    "≤": r"$\leq$",
    "×": r"$\times$",
    "−": "$-$",
    "Σ": r"$\Sigma$",
}


def tex(text: str) -> str:
    """Make plain text safe for the active text renderer (escapes LaTeX specials)."""
    if not USE_LATEX:
        return text
    return "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)


def bold(text: str) -> str:
    """Bold text as in the paper figures (``\\textbf``); plain text is escaped first."""
    return r"\textbf{" + tex(text) + "}" if USE_LATEX else text


def darken(color, amount: float = 0.35) -> Tuple[float, float, float]:
    r, g, b = mpl.colors.to_rgb(color)
    return (r * (1 - amount), g * (1 - amount), b * (1 - amount))


def apply_style() -> None:
    """Set the paper look (call once per script)."""
    mpl.rcdefaults()
    rc = {
        "text.usetex": USE_LATEX,
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 1.0,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "legend.fontsize": 11,
        "legend.frameon": True,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "savefig.dpi": 300,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
    }
    sns.set_style("whitegrid", rc=rc)
    mpl.rcParams.update(rc)
    sns.set_palette("Set2")
    if not USE_LATEX:
        print("note: no `latex` found; using matplotlib's Computer Modern instead of LaTeX text")


def source_fingerprint(relative_path: str, label: str = "paper-v1") -> Optional[str]:
    """SHA-256 of a frozen source file, looked up in the provenance manifest."""
    for manifest in sorted((REPO / "provenance" / label).glob("*.sha256")):
        for line in manifest.read_text().splitlines():
            digest, _, path = line.partition("  ")
            if path == relative_path:
                return digest
    return None


def source_note(relative_path: str) -> str:
    """One line naming a frozen source file and its recorded hash."""
    digest = source_fingerprint(relative_path)
    return f"Source: {relative_path}" + (f" (sha256 {digest[:12]}…, provenance/paper-v1)" if digest else "")


def panel_label(ax, text: str, sub: str = "") -> None:
    """Bold panel title on the left with an optional lighter note on the right."""
    ax.set_title(bold(text), loc="left", pad=8)
    if sub:
        ax.set_title(tex(sub), loc="right", fontsize=10.5, color=INK_SECONDARY, pad=8)


def save(fig, folder: str, name: str) -> List[Path]:
    """Save ``fig`` as PNG (300 dpi) and PDF under assets/exploratory/<folder>/."""
    out_dir = OUTPUT_ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    return paths
