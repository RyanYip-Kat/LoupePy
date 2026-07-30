"""
Utility functions: assay selection, cluster/projection extraction,
feature ID reading, OS detection, and logging.

Corresponds to loupeR R/util.R.

Key differences from the R original:
- ``select_assay`` works on AnnData objects instead of Seurat objects.
  AnnData has no "active assay" concept; the function returns ``.X`` as
  the default or the first non-empty layer.
- ``counts_matrix_from_anndata`` replaces ``counts_matrix_from_assay``
  and extracts the count matrix from an AnnData object or layer.
- ``select_clusters`` reads from ``adata.obs`` instead of ``obj@meta.data``.
   Active ident is read from ``adata.obs['active_ident']`` if present,
   otherwise the first categorical column is used.
- ``select_projections`` reads from ``adata.obsm`` instead of
  ``obj@reductions`` and keeps only 2-dimensional embeddings.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from datetime import datetime
from typing import Any

import numpy as np

# Environment variable that overrides the user data directory.
# 对应原R常量: LOUPER_USER_DATA_DIR_ENV_VAR
LOUPER_USER_DATA_DIR_ENV_VAR = "LOUPER_USER_DATA_DIR"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging (对应原R包函数: log_msg)
# ---------------------------------------------------------------------------


def log_msg(*args: Any) -> None:
    """Log a timestamped message, equivalent to R's ``log_msg``.

    对应原R包函数: log_msg <- function(...)

    Args:
        *args: Variable number of message parts, joined with a space.
    """
    if not args:
        return
    now = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    msg = " ".join(str(a) for a in args)
    logger.info("%s %s", now, msg)


# ---------------------------------------------------------------------------
# select_assay (对应原R包函数: select_assay)
# ---------------------------------------------------------------------------


def select_assay(adata: Any) -> dict | None:
    """Select the "best" assay from an AnnData object for conversion.

    对应原R包函数: select_assay <- function(obj)

    In Seurat, assays are named (e.g. "RNA", "ATAC") and have a
    designated *active assay*.  AnnData does not have this concept.
    This function:

    1. Returns the ``.X`` matrix if non-empty.
    2. Falls back to ``.raw.X`` if available and non-empty.
    3. Falls back to the first non-empty ``.layers`` entry.
    4. Returns ``None`` if nothing usable is found.

    Args:
        adata: An AnnData object.

    Returns:
        A dict ``{"name": <str>, "matrix": <sparse/dense>, "barcodes": <list>}``
        or ``None`` if no usable assay is found.
    """
    # Priority 1: .X
    if adata.X is not None:
        shape = adata.X.shape if hasattr(adata.X, "shape") else (0, 0)
        if shape[0] > 0 and shape[1] > 0:
            return {
                "name": _detect_assay_name(adata, "X"),
                "matrix": adata.X,
                "barcodes": list(adata.obs_names),
                "features": list(adata.var_names),
            }

    # Priority 2: .raw.X
    if adata.raw is not None and adata.raw.X is not None:
        shape = adata.raw.X.shape if hasattr(adata.raw.X, "shape") else (0, 0)
        if shape[0] > 0 and shape[1] > 0:
            return {
                "name": "raw",
                "matrix": adata.raw.X,
                "barcodes": list(adata.raw.obs_names),
                "features": list(adata.raw.var_names),
            }

    # Priority 3: first non-empty layer
    if adata.layers is not None and len(adata.layers) > 0:
        for layer_name, layer_mat in adata.layers.items():
            shape = layer_mat.shape if hasattr(layer_mat, "shape") else (0, 0)
            if shape[0] > 0 and shape[1] > 0:
                return {
                    "name": layer_name,
                    "matrix": layer_mat,
                    "barcodes": list(adata.obs_names),
                    "features": list(adata.var_names),
                }

    return None


def _detect_assay_name(adata: Any, default: str = "X") -> str:
    """Guess a human-readable assay name from an AnnData object."""
    # Try common conventions
    if hasattr(adata, "uns") and "assay_name" in adata.uns:
        return str(adata.uns["assay_name"])
    # Check if there's a column in var that hints at the assay
    if hasattr(adata, "var") and "feature_types" in adata.var.columns:
        types = adata.var["feature_types"].unique()
        if len(types) == 1:
            return str(types[0])
    return default


# ---------------------------------------------------------------------------
# counts_matrix_from_anndata (对应原R包函数: counts_matrix_from_assay)
# ---------------------------------------------------------------------------


def counts_matrix_from_anndata(adata: Any, assay_name: str | None = None) -> Any:
    """Extract the counts matrix from an AnnData object.

    对应原R包函数: counts_matrix_from_assay <- function(assay)

    In the R version this handles Seurat v4 ``assay@counts`` and v5
    ``assay$counts``.  In Python / AnnData:

    - ``adata.X`` is typically the main expression matrix (often
      log-normalised).
    - If you need raw counts, check ``adata.raw.X`` or
      ``adata.layers['counts']``.
    - Use *assay_name* to select a specific layer.

    Args:
        adata: An AnnData object.
        assay_name: If ``"raw"``, return ``adata.raw.X``.  If a string,
                    return ``adata.layers[assay_name]``.  If ``None``,
                    returns ``adata.X``.

    Returns:
        A scipy sparse matrix or numpy array.
    """
    if assay_name is None or assay_name == "X":
        return adata.X
    if assay_name == "raw":
        if adata.raw is not None:
            return adata.raw.X
        raise ValueError("AnnData object has no .raw attribute set")
    if adata.layers is not None and assay_name in adata.layers:
        return adata.layers[assay_name]
    raise KeyError(f"Assay '{assay_name}' not found in adata.layers")


# ---------------------------------------------------------------------------
# select_clusters (对应原R包函数: select_clusters)
# ---------------------------------------------------------------------------


def select_clusters(
    adata: Any,
    dedup: bool = False,
    metadata_cols: list[str] | None = None,
    active_ident_col: str | None = None,
) -> dict:
    """Select clusters from an AnnData object's observation metadata.

    对应原R包函数: select_clusters <- function(obj, dedup = FALSE, metadata_cols = NULL)

    In the R version:
    - ``Seurat::Idents(obj)`` provides the active cluster identity.
    - ``obj@meta.data`` columns of type factor/character become clusters.

    In Python / AnnData:
    - ``adata.obs`` is the observation metadata (equivalent to
      ``meta.data``).
    - There is no global "active ident".  Set *active_ident_col* to
      designate one column as the active identity, or the function will
      auto-detect it (first categorical column named ``'ident'`` or
      similar, otherwise the first categorical column).

    Args:
        adata: An AnnData object.
        dedup: If True, remove numerically duplicate clusters, keeping
               the one with the most "word-like" (non-numeric) levels.
        metadata_cols: Optional whitelist of ``adata.obs`` column names
                       to include.  If ``None``, all categorical and
                       string columns are included.
        active_ident_col: Optional name of the ``adata.obs`` column to
                          treat as the active identity (equivalent to
                          Seurat's ``Idents``).  If ``None``, the first
                          categorical column is used.

    Returns:
        A ``dict`` of ``{name: cluster_values}`` where cluster_values is
        a 1-D array-like of cluster assignments (one per barcode).

    Notes:
        - R factors become ``pandas.Categorical`` in AnnData.
        - The Python version works with ``numpy.ndarray`` or
          ``pandas.Categorical`` values.
    """
    import pandas as pd

    clusters: dict = {}

    # --- active ident (对应原R: clusters <- list(active_cluster = Seurat::Idents(obj))) ---
    if active_ident_col is not None and active_ident_col in adata.obs.columns:
        clusters["active_cluster"] = adata.obs[active_ident_col].to_numpy()
    elif active_ident_col is None:
        # Auto-detect: prefer a column named 'ident', otherwise first categorical
        auto_col = _find_active_ident(adata.obs)
        if auto_col is not None:
            clusters["active_cluster"] = adata.obs[auto_col].to_numpy()

    # --- meta.data columns (对应原R: for name in names(obj@meta.data)) ---
    for col_name in adata.obs.columns:
        if col_name == active_ident_col:
            continue  # already added above
        if metadata_cols is not None and col_name not in metadata_cols:
            continue

        col_data = adata.obs[col_name]

        # R: is.factor(data)
        if isinstance(col_data.dtype, pd.CategoricalDtype):
            clusters[col_name] = np.asarray(col_data)
        # R: is.character(data)  →  treat as factor
        elif col_data.dtype == object or pd.api.types.is_string_dtype(col_data.dtype):
            # Convert string columns to categorical (R factor equivalent)
            clusters[col_name] = np.asarray(pd.Categorical(col_data))
        # Optionally handle integer columns that look like cluster IDs
        elif col_data.dtype in (int, np.int32, np.int64, "int32", "int64", "int"):
            clusters[col_name] = np.asarray(pd.Categorical(col_data.astype(str)))

    # --- filter bad clusters (对应原R: good_clusters <- sapply(...)) ---
    clusters = _filter_good_clusters(clusters)

    if dedup:
        clusters = deduplicate_clusters(clusters)

    return clusters


def _find_active_ident(obs: Any) -> str | None:
    """Auto-detect the active identity column from a DataFrame."""
    import pandas as pd

    # Prefer a column literally named 'ident' or 'active_ident'
    for candidate in ("active_ident", "ident", "cluster", "clusters", "leiden", "louvain"):
        if candidate in obs.columns:
            return candidate

    # Fall back to the first categorical column
    for col_name in obs.columns:
        if isinstance(obs[col_name].dtype, pd.CategoricalDtype):
            return col_name

    # Fall back to the first string column
    for col_name in obs.columns:
        if obs[col_name].dtype == object or pd.api.types.is_string_dtype(obs[col_name].dtype):
            return col_name

    return None


def _filter_good_clusters(clusters: dict) -> dict:
    """Remove clusters with missing levels or empty level names.

    对应原R: good_clusters <- sapply(clusters, function(f) {...})
    """
    import pandas as pd

    good: dict = {}
    for name, data in clusters.items():
        arr = np.asarray(data)
        unique_vals = set(arr)
        if len(unique_vals) == 0:
            continue
        # Check max string length of levels (R: max(as.numeric(lapply(levels(f), nchar))))
        level_strs = [str(x) for x in unique_vals]
        max_len = max((len(s) for s in level_strs), default=0)
        if max_len == 0:
            continue
        good[name] = data
    return good


# ---------------------------------------------------------------------------
# select_projections (对应原R包函数: select_projections)
# ---------------------------------------------------------------------------


def select_projections(adata: Any) -> dict:
    """Select 2-dimensional projections from an AnnData object.

    对应原R包函数: select_projections <- function(obj)

    In the R version, ``Seurat::Reductions(obj)`` iterates over
    reduction objects and keeps those with
    ``dim(reduction@cell.embeddings) == 2``.

    In Python / AnnData, reductions are stored in ``adata.obsm`` as
    ``{key: ndarray}``.  This function keeps entries where the second
    dimension equals 2.

    Args:
        adata: An AnnData object.

    Returns:
        A ``dict`` of ``{name: ndarray}`` where each array has shape
        ``(n_obs, 2)``.
    """
    projections: dict = {}
    if adata.obsm is None:
        return projections

    for key, arr in adata.obsm.items():
        arr = np.asarray(arr)
        if arr.ndim == 2 and arr.shape[1] == 2:
            projections[key] = arr

    return projections


# ---------------------------------------------------------------------------
# read_feature_ids_from_tsv (对应原R包函数: read_feature_ids_from_tsv)
# ---------------------------------------------------------------------------


def read_feature_ids_from_tsv(tsv_path: str) -> np.ndarray:
    """Read feature (Ensembl) IDs from a 10x features.tsv.gz file.

    对应原R包函数: read_feature_ids_from_tsv <- function(tsv_path)

    The 10x ``features.tsv.gz`` file has columns:
    ``feature_id, feature_name, feature_type``.
    This function returns the first column (feature_id).

    Args:
        tsv_path: Path to the ``features.tsv.gz`` file.

    Returns:
        1-D numpy array of feature ID strings.
    """
    import pandas as pd

    tsv_path = os.path.expanduser(tsv_path)
    tsv_path = os.path.normpath(os.path.abspath(tsv_path))

    df = pd.read_csv(tsv_path, sep="\t", header=None)
    feature_ids = df.iloc[:, 0].to_numpy()
    return feature_ids


# ---------------------------------------------------------------------------
# Cluster deduplication (对应原R包函数: deduplicate_clusters, clusters_identical, cluster_levels_word_like)
# ---------------------------------------------------------------------------


def clusters_identical(x: Any, y: Any) -> bool:
    """Check whether two clusters are numerically identical.

    对应原R包函数: clusters_identical <- function(x, y)

    Re-levels each input so that factor codes are assigned in order of
    first appearance, then compares.

    Args:
        x, y: 1-D array-like cluster assignments.

    Returns:
        True if the two clusterings are identical.
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)

    if x_arr.shape != y_arr.shape:
        return False

    # Re-level in order of appearance (R: factor(x, levels = unique(x)))
    _, x_codes = np.unique(x_arr, return_inverse=True)
    _, y_codes = np.unique(y_arr, return_inverse=True)

    return bool(np.all(x_codes == y_codes))


def cluster_levels_word_like(cluster: Any) -> bool:
    """Check whether cluster levels contain non-numeric (word-like) names.

    对应原R包函数: cluster_levels_word_like <- function(cluster)

    Seurat clusters often have integer-like level names (e.g. "0", "1",
    "2").  This function returns True if any level name cannot be parsed
    as a number, indicating a more descriptive (word-like) clustering.

    Args:
        cluster: 1-D array-like cluster assignments.

    Returns:
        True if at least one unique value is non-numeric.
    """
    arr = np.asarray(cluster)
    for val in np.unique(arr):
        try:
            float(str(val))
        except ValueError:
            return True
    return False


def deduplicate_clusters(clusters: dict) -> dict:
    """Deduplicate clusters, keeping one representative per group.

    对应原R包函数: deduplicate_clusters <- function(clusters)

    Clusters that are numerically identical are grouped together.
    Within each group, the cluster with word-like (non-numeric) level
    names is preferred; otherwise the first cluster in the group is
    kept.

    Args:
        clusters: A dict of ``{name: array-like}``.

    Returns:
        A deduplicated dict.
    """
    if len(clusters) <= 1:
        return dict(clusters)

    items = list(clusters.items())
    # Group indices of identical clusters
    groups: list[list[int]] = []

    for idx, (_, cluster) in enumerate(items):
        found = False
        for group in groups:
            first_idx = group[0]
            if clusters_identical(cluster, items[first_idx][1]):
                group.append(idx)
                found = True
                break
        if not found:
            groups.append([idx])

    # Pick one from each group
    result: dict = {}
    for group in groups:
        # R: named_cluster_idx <- Find(function(i) cluster_levels_word_like(group[[i]]), ...)
        chosen_idx = group[0]
        for idx in group:
            if cluster_levels_word_like(items[idx][1]):
                chosen_idx = idx
                break
        name, data = items[chosen_idx]
        result[name] = data

    return result


# ---------------------------------------------------------------------------
# OS / platform helpers (对应原R包函数: get_system_os, get_user_data_dir)
# ---------------------------------------------------------------------------


def get_system_os() -> str:
    """Detect the operating system type.

    对应原R包函数: get_system_os <- function()

    Returns:
        One of ``"windows"``, ``"mac"``, or ``"unix"``.
    """
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "mac"
    return "unix"


def get_user_data_dir() -> str:
    """Get the user data directory for loupepy.

    对应原R包函数: get_user_data_dir <- function()

    Checks the ``LOUPER_USER_DATA_DIR`` environment variable first,
    then falls back to the platform-appropriate user data directory
    (via ``platformdirs`` if installed, otherwise ``~/.loupepy``).

    Returns:
        Absolute path to the user data directory.
    """
    # Check environment variable override
    env_dir = os.environ.get(LOUPER_USER_DATA_DIR_ENV_VAR, "").strip()
    if env_dir:
        return os.path.expanduser(env_dir)

    try:
        import platformdirs

        return platformdirs.user_data_dir("loupepy", "loupepy")
    except ImportError:
        # Fallback (对应原R: tools::R_user_dir("loupeR", "data"))
        return os.path.expanduser("~/.loupepy")


# ---------------------------------------------------------------------------
# print_lines helper (对应原R包函数: print_lines)
# ---------------------------------------------------------------------------


def print_lines(strs: list[str], prefix: str = "") -> None:
    """Print a list of strings, each prefixed.

    对应原R包函数: print_lines <- function(strs, prefix = "")
    """
    for s in strs:
        print(f"{prefix}{s}")


# ---------------------------------------------------------------------------
# Convenience: extract everything from an AnnData object at once
# ---------------------------------------------------------------------------


def extract_from_anndata(
    adata: Any,
    metadata_cols: list[str] | None = None,
    dedup_clusters: bool = False,
    feature_ids: list | np.ndarray | None = None,
    active_ident_col: str | None = None,
) -> dict:
    """One-shot extraction of count matrix, clusters, and projections.

    This is a convenience wrapper that bundles ``select_assay``,
    ``select_clusters``, and ``select_projections`` into one call.
    Useful as a building block for ``create_loupe_from_anndata``.

    Args:
        adata: An AnnData object.
        metadata_cols: Whitelist of ``.obs`` columns for clusters.
        dedup_clusters: Whether to deduplicate clusters.
        feature_ids: Optional feature IDs for the count matrix.
        active_ident_col: Column to use as active identity.

    Returns:
        dict with keys ``count_mat``, ``clusters``, ``projections``,
        ``feature_names``, ``barcode_names``, ``assay_name``,
        ``feature_ids``.
    """
    named_assay = select_assay(adata)
    if named_assay is None:
        raise ValueError("Could not find a usable count matrix in the AnnData object")

    count_mat = named_assay["matrix"]
    barcodes = named_assay["barcodes"]
    features = named_assay.get("features", [])
    assay_name = named_assay["name"]

    clusters = select_clusters(
        adata,
        dedup=dedup_clusters,
        metadata_cols=metadata_cols,
        active_ident_col=active_ident_col,
    )
    projections = select_projections(adata)

    return {
        "count_mat": count_mat,
        "clusters": clusters,
        "projections": projections,
        "feature_names": features,
        "barcode_names": barcodes,
        "assay_name": assay_name,
        "feature_ids": feature_ids,
    }
