"""Train/test distribution shift measured as nearest-neighbour distances.

One definition, used everywhere in the package: for every test molecule, the Tanimoto
(Jaccard) *distance* on binary fingerprints to its ``k`` nearest training molecules.

- ``k=1`` is the classic "distance to the nearest training molecule"
  (``1 - max similarity``), which :class:`~alinemol.splitters.SplitAnalyzer` reports.
- ``k=5`` is what the paper reports
  (``alinemol.utils.split_utils.retrieve_k_nearest_neighbors_Tanimoto``).

Larger distances mean the test set is less like the training set, i.e. a harder,
more out-of-distribution split.

:func:`spatial_statistics` adds the SIMPD view of the same question: whether test molecules
are closer to each other than to the training set.

Example:
    >>> from alinemol.splitters import get_splitter, nearest_train_distances, summarize_distances
    >>> train_idx, test_idx = next(get_splitter("scaffold", random_state=0).split(smiles))
    >>> distances = nearest_train_distances(train_idx, test_idx, smiles=smiles, k=5)
    >>> distances.shape        # (n_test, 5), each row sorted nearest first
    >>> summarize_distances(distances)["median"]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

DEFAULT_FINGERPRINT = {"fp_type": "ecfp", "radius": 2, "fpSize": 2048}  # ECFP4, as in the paper

ArrayOrPath = Union[np.ndarray, str, Path]
IndexArray = Union[Sequence[int], np.ndarray]


def compute_fingerprints(
    smiles: Sequence[str], fp_type: str = "ecfp", radius: int = 2, fpSize: int = 2048
) -> np.ndarray:
    """Binary fingerprints for a list of SMILES as a ``(n, n_bits)`` boolean array.

    Molecules that cannot be parsed get an all-zero fingerprint (distance 1 to everything).
    """
    import datamol as dm

    kwargs = {} if fp_type == "maccs" else {"radius": radius, "fpSize": fpSize}
    rows = []
    width = None
    for smi in smiles:
        mol = dm.to_mol(smi)
        fp = None if mol is None else dm.to_fp(mol, fp_type=fp_type, **kwargs)
        if fp is not None:
            width = len(fp)
        rows.append(fp)
    if width is None:
        raise ValueError("None of the SMILES could be parsed.")
    return np.array([np.zeros(width, dtype=bool) if fp is None else np.asarray(fp, dtype=bool) for fp in rows])


def _load_distance_matrix(distance_matrix: ArrayOrPath, n_molecules: Optional[int]) -> np.ndarray:
    if isinstance(distance_matrix, (str, Path)):
        distance_matrix = np.load(distance_matrix, mmap_mode="r")
    if distance_matrix.ndim != 2 or distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError(f"distance_matrix must be square, got shape {distance_matrix.shape}")
    if n_molecules is not None and distance_matrix.shape[0] != n_molecules:
        raise ValueError(
            f"distance_matrix has {distance_matrix.shape[0]} rows but there are {n_molecules} molecules; "
            "its rows must be in the same order as the molecules."
        )
    return distance_matrix


def _k_smallest(block: np.ndarray, k: int) -> np.ndarray:
    """The k smallest values of every row, sorted ascending."""
    if k >= block.shape[1]:
        return np.sort(block, axis=1)[:, :k]
    part = np.partition(block, k - 1, axis=1)[:, :k]
    return np.sort(part, axis=1)


def nearest_train_distances(
    train_idx: IndexArray,
    test_idx: IndexArray,
    *,
    smiles: Optional[Sequence[str]] = None,
    fingerprints: Optional[np.ndarray] = None,
    distance_matrix: Optional[ArrayOrPath] = None,
    k: int = 5,
    chunk_size: int = 512,
) -> np.ndarray:
    """Distance from every test molecule to its ``k`` nearest training molecules.

    Give exactly one source of molecular information, in order of preference:

    Args:
        train_idx: Indices of the training molecules.
        test_idx: Indices of the test molecules.
        smiles: All molecules as SMILES; ECFP4 (2048 bits) fingerprints are computed.
        fingerprints: Precomputed binary fingerprints for all molecules, ``(n, n_bits)``.
        distance_matrix: Precomputed square distance matrix (array or path to ``.npy``,
            memory-mapped) whose rows follow the molecule order. Any metric works here,
            e.g. Tree Mover's Distance.
        k: Number of nearest training molecules per test molecule. Clipped to the
            training-set size.
        chunk_size: Test molecules processed at once (bounds memory).

    Returns:
        Array of shape ``(n_test, k)``; row ``i`` holds the distances for ``test_idx[i]``,
        nearest first.
    """
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("train_idx and test_idx must both be non-empty.")
    k = min(k, len(train_idx))
    out = np.empty((len(test_idx), k), dtype=np.float64)
    matrix, fps = _resolve_source(smiles, fingerprints, distance_matrix)
    for start, block, _ in _distance_blocks(test_idx, train_idx, matrix, fps, chunk_size):
        out[start : start + len(block)] = _k_smallest(block, k)
    return out


def _resolve_source(smiles, fingerprints, distance_matrix):
    """Return ``(matrix, fingerprints)``; exactly one of the two is not None."""
    if distance_matrix is not None:
        return _load_distance_matrix(distance_matrix, None if smiles is None else len(smiles)), None
    if fingerprints is None:
        if smiles is None:
            raise ValueError("Provide one of: smiles, fingerprints, distance_matrix.")
        fingerprints = compute_fingerprints(smiles, **DEFAULT_FINGERPRINT)
    return None, np.asarray(fingerprints)


def _distance_blocks(query_idx: np.ndarray, ref_idx: np.ndarray, matrix, fps, chunk_size: int):
    """Yield ``(start, block, columns)``: distances from a chunk of queries to all references.

    ``block[i, j]`` is the distance from ``query_idx[start + i]`` to molecule ``columns[j]``.
    """
    if matrix is not None:
        columns = np.sort(ref_idx)  # sorted column access is much faster on a memory map
        for start in range(0, len(query_idx), chunk_size):
            rows = query_idx[start : start + chunk_size]
            yield start, np.asarray(matrix[rows][:, columns], dtype=np.float64), columns
        return
    ref = fps[ref_idx].astype(np.float32)
    ref_bits = ref.sum(axis=1)
    for start in range(0, len(query_idx), chunk_size):
        query = fps[query_idx[start : start + chunk_size]].astype(np.float32)
        # bit counts are exact in float32; divide in float64 as (union - intersection) / union,
        # the same arithmetic as scipy's Jaccard distance, so thresholds fall identically
        intersection = (query @ ref.T).astype(np.float64)
        union = query.sum(axis=1)[:, None] + ref_bits[None, :] - intersection
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = np.where(union > 0, (union - intersection) / union, 1.0)
        yield start, distance, ref_idx


def _nearest_distance(query_idx, ref_idx, matrix, fps, chunk_size: int, exclude_self: bool = False) -> np.ndarray:
    """Distance from every query molecule to its nearest reference molecule.

    With ``exclude_self`` a molecule is not matched with itself (same index), but it is still
    matched with a duplicate of itself stored under another index.
    """
    out = np.full(len(query_idx), np.inf, dtype=np.float64)
    for start, block, columns in _distance_blocks(query_idx, ref_idx, matrix, fps, chunk_size):
        if exclude_self:
            rows = query_idx[start : start + len(block)]
            hit_row, hit_col = np.nonzero(rows[:, None] == columns[None, :])
            block[hit_row, hit_col] = np.inf
        if block.shape[1]:
            out[start : start + len(block)] = block.min(axis=1)
    return out


def spatial_statistics(
    train_idx: IndexArray,
    test_idx: IndexArray,
    *,
    smiles: Optional[Sequence[str]] = None,
    fingerprints: Optional[np.ndarray] = None,
    distance_matrix: Optional[ArrayOrPath] = None,
    thresholds: Optional[np.ndarray] = None,
    include_test_in_bootstrap: bool = True,
    random_state: Optional[int] = 19,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Spatial statistics of a split as used by SIMPD (Landrum et al., J. Cheminform. 2023).

    Two cumulative curves over distance thresholds ``t``:

    - ``G(t)``: fraction of test molecules whose nearest *other test* molecule is within ``t``.
    - ``F(t)``: fraction of test molecules whose nearest molecule in a bootstrap sample
      (drawn with replacement from train + test, or from train only) is within ``t``.

    SIMPD summarises them as ``sum(G) - sum(F)``. A positive value means test molecules are
    closer to each other than to the rest, i.e. the test set sits apart from the training set
    (what a time split looks like); a value near zero or below means test and training
    molecules are interleaved (what a random split looks like).

    Defaults reproduce ``splito.simpd.distance.modified_spatial_stats_dmat`` exactly,
    including its bootstrap. Note that with ``include_test_in_bootstrap=True`` a test molecule
    can be drawn into the bootstrap sample and then matches itself at distance 0, which
    raises ``F`` at small thresholds; pass ``False`` to compare against training molecules only.

    Args:
        train_idx, test_idx: Indices of the training and test molecules.
        smiles, fingerprints, distance_matrix: Molecular information, as in
            :func:`nearest_train_distances`.
        thresholds: Distances at which the curves are evaluated. Default ``0, 0.01, ..., 1``.
        include_test_in_bootstrap: Draw the bootstrap sample from train + test (SIMPD default).
        random_state: Seed of the bootstrap. ``None`` for an unseeded draw.
        chunk_size: Test molecules processed at once (bounds memory).

    Returns:
        Dict with ``thresholds``, ``G``, ``F`` (numpy arrays) and the floats ``sum_G``,
        ``sum_F``, ``sum_G_minus_sum_F``.
    """
    import random

    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("train_idx and test_idx must both be non-empty.")
    vals = np.arange(0, 1.01, 0.01) if thresholds is None else np.asarray(thresholds, dtype=np.float64)
    matrix, fps = _resolve_source(smiles, fingerprints, distance_matrix)

    nearest_test = _nearest_distance(test_idx, test_idx, matrix, fps, chunk_size, exclude_self=True)

    pool = np.concatenate([train_idx, test_idx]) if include_test_in_bootstrap else train_idx
    rng = random.Random(random_state)
    drawn = np.array([rng.randint(0, len(pool) - 1) for _ in range(len(pool))])
    bootstrap = np.unique(pool[drawn])  # duplicates do not change a nearest distance
    nearest_bootstrap = _nearest_distance(test_idx, bootstrap, matrix, fps, chunk_size)

    g = (nearest_test[:, None] <= vals[None, :]).mean(axis=0)
    f = (nearest_bootstrap[:, None] <= vals[None, :]).mean(axis=0)
    return {
        "thresholds": vals,
        "G": g,
        "F": f,
        "sum_G": float(g.sum()),
        "sum_F": float(f.sum()),
        "sum_G_minus_sum_F": float(g.sum() - f.sum()),
    }


def summarize_distances(distances: np.ndarray) -> Dict[str, float]:
    """Summary statistics of a distance array (all values pooled).

    Returns a plain, JSON-serialisable dict: ``n``, ``mean``, ``std``, ``min``, ``p05``,
    ``p25``, ``median``, ``p75``, ``p95``, ``max``.
    """
    values = np.asarray(distances, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("No distances to summarise.")
    p05, p25, median, p75, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p05": float(p05),
        "p25": float(p25),
        "median": float(median),
        "p75": float(p75),
        "p95": float(p95),
        "max": float(values.max()),
    }
