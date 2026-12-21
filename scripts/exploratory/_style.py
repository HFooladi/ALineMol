"""Shared look for exploratory (non-paper) figures.

The look follows the paper figures (``alinemol/utils/plot_utils.py`` and
``notebooks/paper/01_figures.ipynb``): LaTeX text in Computer Modern, bold titles and axis
labels, seaborn ``whitegrid`` with a dashed grid, the Set2 palette, ``coolwarm`` heatmaps.
Every script in ``scripts/exploratory/`` imports names, order and colours from here so the
figures read as one family.

Text follows the paper's conventions too: centred bold figure and panel titles, bold axis
labels and category tick labels, the paper's font sizes, framed legends, ``(a)``/``(b)`` panel
letters, and no explanatory prose inside the figure (that goes in ``assets/exploratory/README.md``).

Splitters are coloured with Set2, the paper's palette. Set2 has 8 colours and there are 11
splitters, so the palette is cycled: UMAP, Lo-Hi and DataSAIL repeat the colours of Random,
Scaffold and Scaffold generic, and are dashed in line plots. (The paper's own per-splitter box
plot shows 11 different colours only because seaborn silently replaces a palette that is too
short with ``husl``; Set2 is used here on purpose.)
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

# Font sizes used in notebooks/paper/01_figures.ipynb
SIZE_TITLE = 24  # figure title
SIZE_PANEL = 18  # panel (dataset / splitter) title
SIZE_LABEL = 18  # axis labels
SIZE_TICK = 14  # tick labels
SIZE_LEGEND = 14
SIZE_ANNOT = 12  # numbers written into the plot
SIZE_LETTER = 20  # (a), (b)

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
        "font.size": 16,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 1.0,
        "axes.labelsize": SIZE_LABEL,
        "axes.titlesize": SIZE_PANEL,
        "legend.fontsize": SIZE_LEGEND,
        "legend.title_fontsize": SIZE_LEGEND,
        "legend.frameon": True,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.labelsize": SIZE_TICK,
        "ytick.labelsize": SIZE_TICK,
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "savefig.dpi": 300,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,
    }
    sns.set_style("whitegrid", rc=rc)
    sns.set_palette("Set2")
    sns.set_context("paper", font_scale=1.5)
    mpl.rcParams.update(rc)  # after set_context, so the paper's explicit sizes win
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


def title(fig, text: str, y: float = 0.985) -> None:
    """Centred bold figure title, as in the paper figures."""
    fig.suptitle(bold(text), x=0.5, y=y, ha="center", fontsize=SIZE_TITLE)


def panel_label(ax, text: str) -> None:
    """Centred bold panel title."""
    ax.set_title(bold(text), fontsize=SIZE_PANEL, pad=10)


def panel_letter(ax, letter: str, x: float = -0.12, y: float = 1.05) -> None:
    """Bold ``(a)`` / ``(b)`` outside the top-left corner of a panel."""
    ax.text(x, y, bold(f"({letter})"), transform=ax.transAxes, fontsize=SIZE_LETTER)


def signed(value: float, fmt: str = ".1f") -> str:
    """Format a number with a proper minus sign under LaTeX."""
    text = format(value, fmt)
    return text.replace("-", "$-$") if USE_LATEX else text


def heatmap(ax, frame, fmt: str, row_names: List[str], **kwargs) -> None:
    """Annotated ``coolwarm`` heatmap with a colour bar, drawn as the paper draws them."""
    labels = [[signed(value, fmt) for value in row] for row in frame.to_numpy()]
    sns.heatmap(frame, ax=ax, cmap=HEATMAP_CMAP, annot=labels, fmt="", annot_kws={"size": SIZE_ANNOT}, **kwargs)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels([bold(str(name)) for name in frame.columns], rotation=45, ha="right", fontsize=SIZE_TICK)
    ax.set_yticklabels([bold(name) for name in row_names], rotation=0, fontsize=SIZE_TICK)
    ax.tick_params(length=0)


def framed_legend(fig, handles, ncol: int, y: float, **kwargs):
    """Framed legend centred below the panels."""
    return fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=True,
        edgecolor="gray",
        fontsize=SIZE_LEGEND,
        **kwargs,
    )


def save(fig, folder: str, name: str) -> List[Path]:
    """Save ``fig`` as PNG (300 dpi) and PDF under assets/exploratory/<folder>/."""
    out_dir = OUTPUT_ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    return paths
