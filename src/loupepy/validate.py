"""
Validation functions for count matrices, barcodes, clusters, and projections.

Corresponds to loupeR R/validate.R.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Barcode regex patterns (from loupeR R/validate.R validate_barcodes)
# ---------------------------------------------------------------------------

# Standard 10x GEM barcode: 14+ ACGT characters, optional _ or : prefix/suffix
_BARCODE_REGEX = r"^(.*[:_])?([ACGT]{14,})([:_].*)?$"
# GEM barcode with well suffix: e.g. AAACCCAAGAAATTGC-1
_BARCODE_GEM_REGEX = r"^(.*[:_])?([ACGT]{14,})-(\d+)([:_].*)?$"

# Visium HD: s_008um_00425_00829
_VISIUM_HD_REGEX = r"^(.*[:_])?(s_\d{3}um_\d{5}_\d{5})([:_].*)?$"
_VISIUM_HD_GEM_REGEX = r"^(.*[:_])?(s_\d{3}um_\d{5}_\d{5})-(\d+)([:_].*)?$"

# Xenium cell IDs: a-p characters + dash + digits, e.g. ffkpbaba-1
_XENIUM_CELL_ID_REGEX = r"^(.*[:_])?([a-p]{1,8})-(\d+)([:_].*)?$"

# Loupe cell barcodes: cellid_000000001
_LOUPE_CELL_BARCODE_REGEX = r"^(.*[:_])?(cellid_\d{9})([:_].*)?$"
_LOUPE_CELL_BARCODE_GEM_REGEX = r"^(.*[:_])?(cellid_\d{9})-(\d+)([:_].*)?$"

_COMPILED_REGEXES: list[re.Pattern] = [
    re.compile(p)
    for p in (
        _BARCODE_REGEX,
        _BARCODE_GEM_REGEX,
        _VISIUM_HD_REGEX,
        _VISIUM_HD_GEM_REGEX,
        _XENIUM_CELL_ID_REGEX,
        _LOUPE_CELL_BARCODE_REGEX,
        _LOUPE_CELL_BARCODE_GEM_REGEX,
    )
]

# ---------------------------------------------------------------------------
# validate_count_mat
# ---------------------------------------------------------------------------


def validate_count_mat(
    count_mat: Any,
    feature_ids: list | np.ndarray | None = None,
    feature_names: list | np.ndarray | None = None,
    barcode_names: list | np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate a count matrix for Loupe file conversion.

    对应原R包函数: validate_count_mat <- function(count_mat, feature_ids = NULL)

    Args:
        count_mat: A scipy sparse matrix (csc_matrix) or dense numpy array.
                   Rows are features, columns are barcodes.
        feature_ids: Optional list/array of feature IDs (Ensembl IDs).
                     Must have the same length as the number of features.
        feature_names: Feature names (row names). Required because scipy
                       sparse matrices do not carry dimnames (unlike R's
                       dgCMatrix). If None and count_mat is not sparse,
                       no feature-name checks are performed.
        barcode_names: Barcode names (column names). Same rationale as
                       feature_names.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).

    Notes:
        Unlike the R version where ``rownames(count_mat)`` and
        ``colnames(count_mat)`` provide feature/barcode names directly
        from the dgCMatrix, Python's scipy sparse matrices lack
        dimnames.  Pass *feature_names* and *barcode_names* explicitly
        when using sparse matrices.
    """
    import scipy.sparse as sp

    from loupepy.err import SUCCESS, err

    # --- type checks (对应原R: is(count_mat, "dgCMatrix") / inherits(count_mat, "IterableMatrix")) ---
    is_sparse = sp.issparse(count_mat)
    is_ndarray = isinstance(count_mat, np.ndarray)

    if not is_sparse and not is_ndarray:
        return err("count_mat must be a scipy sparse matrix (csc_matrix) or numpy ndarray")

    # --- shape ---
    if is_sparse:
        n_features, n_barcodes = count_mat.shape
    else:
        n_features, n_barcodes = count_mat.shape

    # --- feature names ---
    if feature_names is None:
        if not is_sparse:
            return err("must supply feature dimnames on count_mat (use feature_names= parameter)")
        return err("must supply feature dimnames on count_mat")
    features = list(feature_names)

    if barcode_names is None:
        if not is_sparse:
            return err("must supply barcodes dimnames on count_mat (use barcode_names= parameter)")
        return err("must supply barcodes dimnames on count_mat")
    barcodes = list(barcode_names)

    if len(features) == 0:
        return err("count_mat must have at least one feature")
    if len(barcodes) == 0:
        return err("count_mat must have at least one barcode")

    # --- NaN/Inf check (对应原R: any(is.nan(count_mat@x))) ---
    if is_sparse:
        data = count_mat.data
    else:
        data = count_mat.ravel()
    data = np.asarray(data, dtype=np.float64)

    if np.any(np.isnan(data)):
        return err("matrix values must not be NaN")
    if np.any(np.isinf(data)):
        return err("matrix values must not be infinite")

    # --- empty strings ---
    if not all(len(str(b)) > 0 for b in barcodes):
        return err("barcodes cannot be the empty string")
    if not all(len(str(f)) > 0 for f in features):
        return err("features cannot be the empty string")

    # --- barcode format ---
    resp = validate_barcodes(barcodes)
    if not resp["success"]:
        barcode_msg = (
            "There is an issue with the formatting of your barcodes: "
            + resp["msg"]
            + " Please see the readme at github.com/10xGenomics/loupeR"
        )
        return err(barcode_msg)

    # --- uniqueness ---
    if len(set(barcodes)) != len(barcodes):
        return err("all barcodes should be unique")

    # --- feature ids validation ---
    if feature_ids is not None:
        fids = list(feature_ids)
        if len(fids) != len(features):
            return err("must supply a feature id for each feature name")
        if len(set(fids)) != len(fids):
            return err("all feature ids should be unique")
        if not all(len(str(x)) > 0 for x in fids):
            return err("feature ids cannot be the empty string")

    return SUCCESS


# ---------------------------------------------------------------------------
# validate_barcodes
# ---------------------------------------------------------------------------


def validate_barcodes(barcodes: list | np.ndarray | str) -> dict[str, Any]:
    """Validate the formatting of 10x Genomics barcodes.

    对应原R包函数: validate_barcodes <- function(barcodes)

    Checks each barcode against a set of regex patterns covering:
    - Standard GEM barcodes (16 ACGT characters, optional -N suffix)
    - Visium HD barcodes (s_NNNnm_NNNNN_NNNNN)
    - Xenium cell IDs (a-p characters + dash + digits)
    - Loupe cell barcodes (cellid_NNNNNNNNN)

    All formats support optional ``_`` or ``:`` delimited prefixes and
    suffixes.

    Args:
        barcodes: A single barcode string, or a list/array of barcode strings.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
    """
    from loupepy.err import SUCCESS, err

    if isinstance(barcodes, str):
        barcodes = [barcodes]

    for barcode in barcodes:
        if not any(pat.match(barcode) for pat in _COMPILED_REGEXES):
            return err(f"Invalid barcode: {barcode}")

    return SUCCESS


# ---------------------------------------------------------------------------
# validate_clusters
# ---------------------------------------------------------------------------


def validate_clusters(clusters: dict, barcode_count: int) -> dict[str, Any]:
    """Validate a cluster dictionary for Loupe file conversion.

    对应原R包函数: validate_clusters <- function(clusters, barcode_count)

    Args:
        clusters: A dict of ``{name: array-like}`` where each value holds
                  cluster assignments (categorical/factor) for each barcode.
        barcode_count: Expected number of barcodes per cluster.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
    """
    import pandas as pd

    from loupepy.err import SUCCESS, err

    if not isinstance(clusters, dict):
        return err("clusters must be in a dict (R list → Python dict)")

    if len(clusters) == 0:
        return err("clusters must have at least one cluster")

    # In R: all(sapply(clusters, is.factor))
    # In Python: accept pandas.Categorical, numpy arrays, lists
    for name, cluster in clusters.items():
        arr = np.asarray(cluster)
        # R factor → Python: check that values are categorical-like
        # We accept any array-like; the user is responsible for semantics.

    cluster_names = list(clusters.keys())
    if not cluster_names:
        return err("clusters must supply names")
    if not all(len(str(n)) > 0 for n in cluster_names):
        return err("cluster names cannot be the empty string")

    for name, cluster in clusters.items():
        arr = np.asarray(cluster)
        if len(arr) != barcode_count:
            return err("cluster must have the same length as the number of barcodes")

        # Count unique values (R: nlevels)
        if isinstance(cluster, pd.Categorical):
            nlevels = len(cluster.categories)
        else:
            nlevels = len(set(arr))

        if nlevels > 32768:
            return err("cluster cannot have more than 32768 groupings")
        if nlevels == 0:
            return err("cluster must have at least one grouping")

        # Check level names (R: levels(cluster))
        if isinstance(cluster, pd.Categorical):
            level_strings = [str(c) for c in cluster.categories]
        else:
            level_strings = [str(x) for x in sorted(set(arr))]

        if not all(len(s) > 0 for s in level_strings):
            return err("cluster group names cannot be the empty string")

    return SUCCESS


# ---------------------------------------------------------------------------
# validate_projections
# ---------------------------------------------------------------------------


def validate_projections(projections: dict, barcode_count: int) -> dict[str, Any]:
    """Validate a projections dictionary for Loupe file conversion.

    对应原R包函数: validate_projections <- function(projections, barcode_count)

    Args:
        projections: A dict of ``{name: ndarray}`` where each value is a
                     matrix of shape ``(barcode_count, 2)``.
        barcode_count: Expected number of barcodes (rows).

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).
    """
    from loupepy.err import SUCCESS, err

    if not isinstance(projections, dict):
        return err("projections must be in a dict (R list → Python dict)")

    if len(projections) == 0:
        return err("projections must have at least one projection")

    for name, proj in projections.items():
        arr = np.asarray(proj)
        if arr.ndim != 2:
            return err("projections must all be matrices")

    proj_names = list(projections.keys())
    if not proj_names:
        return err("projections must supply names")
    if not all(len(str(n)) > 0 for n in proj_names):
        return err("projection names cannot be the empty string")

    for name, proj in projections.items():
        arr = np.asarray(proj, dtype=np.float64)
        if arr.shape[0] != barcode_count or arr.shape[1] != 2:
            return err("projections must all have dimensions (BARCODE_COUNT, 2)")

        if np.any(np.isnan(arr)):
            return err("projections must not contain NaN values")
        if np.any(np.isinf(arr)):
            return err("projections must not contain infinite values")

    return SUCCESS
