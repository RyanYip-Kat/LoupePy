"""
Create an HDF5 interchange file that the external ``louper`` binary
converts to a ``.cloupe`` file.

Corresponds to loupeR R/hdf5.R.

The HDF5 layout must match the loupeR format **exactly** so that the
``louper`` executable can read it:

::

    /matrix/
      barcodes          - 1-D string dataset (barcode names)
      data              - 1-D int32 dataset (non-zero values, CSC format)
      indices           - 1-D int32 dataset (row indices, CSC format)
      indptr            - 1-D int32 dataset (column pointers, CSC format)
      shape             - 1-D int32 dataset [n_features, n_barcodes]
      /features/
        name            - 1-D string dataset (feature names)
        id              - 1-D string dataset (feature / Ensembl IDs)
        feature_type    - 1-D string dataset ("Gene Expression")
        _all_tag_keys   - 1-D empty string dataset
    /clusters/
      /{cluster_name}/
        name            - scalar string (cluster name)
        group_names     - 1-D string dataset (level names)
        assignments     - 1-D int32 dataset (0-based cluster indices)
        score           - scalar float64 (always 0.0)
        clustering_type - scalar string (always "unknown")
    /projections/
      /{proj_name}/
        name            - scalar string
        method          - scalar string ("UMAP" / "t-SNE" / name)
        data            - (n_barcodes × 2) float64 dataset
    /metadata/
      tool              - string ("loupepy")
      tool_version      - string
      os                - string
      system            - string
      language          - string ("Python")
      language_version  - string
      /extra/
        ...
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np

from loupepy.err import SUCCESS, err

# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def create_hdf5(
    count_mat: Any,
    clusters: dict,
    projections: dict,
    h5path: str,
    feature_ids: list | np.ndarray | None = None,
    feature_names: list | np.ndarray | None = None,
    barcode_names: list | np.ndarray | None = None,
    anndata_version: str | None = None,
    scanpy_version: str | None = None,
    seurat_obj_version: str | None = None,
) -> dict[str, Any]:
    """Create an HDF5 interchange file for the louper executable.

    对应原R包函数: create_hdf5 <- function(count_mat, clusters, projections,
                                          h5path, feature_ids, seurat_obj_version)

    Args:
        count_mat: A scipy sparse matrix (csc_matrix preferred) or
                   BPCells-style IterableMatrix.
        clusters: A dict ``{name: array-like}`` of cluster assignments.
        projections: A dict ``{name: ndarray}`` of 2-D projections
                     with shape ``(n_barcodes, 2)``.
        h5path: Path where the HDF5 file will be written.
        feature_ids: Optional list of feature IDs (Ensembl IDs).
                     If None, auto-generated as "feature_0", "feature_1", ...
        feature_names: Feature names. Required because scipy sparse
                       matrices lack dimnames.
        barcode_names: Barcode names. Same rationale as feature_names.
        anndata_version: Version of anndata (for metadata).
        scanpy_version: Version of scanpy (for metadata).
        seurat_obj_version: Kept for loupeR metadata compatibility.
                            In the Python version this is usually the
                            anndata version string.

    Returns:
        dict with ``success`` (bool) and ``msg`` (str or None).

    Notes:
        - The HDF5 structure is identical to loupeR's output so the
          ``louper`` binary can consume it.
        - ``dgCMatrix`` (CSC in R) maps directly to
          ``scipy.sparse.csc_matrix``.
        - BPCells ``IterableMatrix`` is supported on a best-effort
          basis via the ``write_mat_bpcells`` pathway.
    """
    import h5py
    import scipy.sparse as sp

    if os.path.exists(h5path):
        return err(f"cannot create h5 file as it already exists: {h5path}")

    # Validate that we have names
    if feature_names is None:
        return err("feature_names is required (scipy sparse matrices lack dimnames)")
    if barcode_names is None:
        return err("barcode_names is required (scipy sparse matrices lack dimnames)")

    features = list(feature_names)
    barcodes = list(barcode_names)

    # --- BPCells path (对应原R: inherits(count_mat, "IterableMatrix")) ---
    # Check for BPCells-style on-disk matrix (dask array, zarr, etc.)
    _bpcells_type = type(count_mat).__name__
    _bpcells_module = getattr(type(count_mat), "__module__", "")
    is_iterable = (
        "IterableMatrix" in _bpcells_type
        or "bpcells" in _bpcells_module.lower()
    )

    if is_iterable:
        # TODO: Implement BPCells equivalent via dask+zarr or call BPCells Python bindings.
        # For now, delegate to the specialised handler which will raise if BPCells is unavailable.
        write_mat_bpcells(h5path, count_mat, feature_ids, features, barcodes)
        f = h5py.File(h5path, "r+")
    else:
        # --- Standard path (对应原R: write_mat(f, count_mat, feature_ids)) ---
        f = h5py.File(h5path, "w")
        write_mat(f, count_mat, feature_ids, features, barcodes)

    write_clusters(f, clusters)
    write_projections(f, projections)
    write_metadata(
        f,
        seurat_obj_version=seurat_obj_version or anndata_version or "unknown",
        anndata_version=anndata_version,
        scanpy_version=scanpy_version,
    )

    f.close()
    return SUCCESS


# ---------------------------------------------------------------------------
# write_mat  (对应原R包函数: write_mat)
# ---------------------------------------------------------------------------


def write_mat(
    f: Any,  # h5py.File or h5py.Group
    count_mat: Any,
    feature_ids: list | np.ndarray | None,
    features: list[str],
    barcodes: list[str],
) -> None:
    """Write a count matrix to the HDF5 file in 10x Genomics format.

    对应原R包函数: write_mat <- function(f, count_mat, feature_ids)

    The 10x HDF5 format stores the matrix as CSC (Compressed Sparse
    Column) with **features as rows and barcodes as columns**.  AnnData
    stores ``.X`` as ``(n_obs × n_vars)`` = ``(barcodes × features)``,
    so we **transpose** before writing, exactly matching the R loupeR
    behaviour (dgCMatrix with rows=features, cols=barcodes).

    Datasets written:

    - ``data``    — int32 non-zero values
    - ``indices`` — int32 row (feature) indices
    - ``indptr``  — int32 column (barcode) pointers, length ``n_barcodes + 1``
    - ``shape``   — ``[n_features, n_barcodes]``

    Args:
        f: An open ``h5py.File``.
        count_mat: A scipy sparse matrix (any format) of shape
                   ``(n_barcodes, n_features)``.
        feature_ids: Optional array of feature IDs.
        features: List of feature names.
        barcodes: List of barcode names.
    """
    import scipy.sparse as sp

    # AnnData X shape = (n_barcodes, n_features)
    # → transpose to (n_features, n_barcodes) as expected by 10x / louper,
    #   then store in CSC (compressed on columns = barcodes).
    if sp.issparse(count_mat):
        # Transpose + CSC gives indptr = n_barcodes + 1 (matches louper)
        csc = count_mat.T.tocsc()
        mat_data = csc.data.astype(np.int32)
        mat_indices = csc.indices.astype(np.int32)
        mat_indptr = csc.indptr.astype(np.int32)
    else:
        # Dense fallback: transpose then CSC
        csc = sp.csc_matrix(np.asarray(count_mat).T)
        mat_data = csc.data.astype(np.int32)
        mat_indices = csc.indices.astype(np.int32)
        mat_indptr = csc.indptr.astype(np.int32)

    feature_count = len(features)
    barcode_count = len(barcodes)

    # --- /matrix group ---
    matrix_group = f.create_group("matrix")
    features_group = matrix_group.create_group("features")

    create_str_dataset(matrix_group, "barcodes", barcodes)
    create_dataset(matrix_group, "data", mat_data)
    create_dataset(matrix_group, "indices", mat_indices)
    create_dataset(matrix_group, "indptr", mat_indptr)
    create_dataset(matrix_group, "shape", np.array([feature_count, barcode_count], dtype=np.int32))

    # --- /matrix/features ---
    if feature_ids is None:
        feature_ids = [f"feature_{i}" for i in range(len(features))]

    create_str_dataset(features_group, "name", features)
    create_str_dataset(features_group, "id", [str(fid) for fid in feature_ids])
    create_str_dataset(features_group, "feature_type", ["Gene Expression"] * len(features))
    create_str_dataset(features_group, "_all_tag_keys", [])  # required by loupeR format


# ---------------------------------------------------------------------------
# write_mat_bpcells  (对应原R包函数: write_mat_bpcells)
# ---------------------------------------------------------------------------


def write_mat_bpcells(
    h5path: str,
    count_mat: Any,
    feature_ids: list | np.ndarray | None,
    features: list[str],
    barcodes: list[str],
) -> None:
    """Write a BPCells IterableMatrix to 10x-format HDF5.

    对应原R包函数: write_mat_bpcells <- function(h5path, count_mat, feature_ids)

    .. warning::

        BPCells Python bindings are **not yet available** as a stable
        package.  This function is a **stub** that outlines the expected
        behaviour.

    For now the recommended approach for large datasets in Python is to
    use ``dask.array`` with chunked HDF5 writes, or to pre-convert the
    matrix to a scipy sparse CSC matrix and use the standard
    ``write_mat`` path.

    Raises:
        NotImplementedError: Always, until BPCells Python bindings are
            integrated or an alternative on-disk path is implemented.
    """
    # TODO: Integrate with BPCells Python bindings when available, or
    # implement a dask/zarr chunked-write fallback.

    # In the R version the flow is:
    #   1. BPCells::write_matrix_10x_hdf5(count_mat, path = h5path)
    #   2. Re-open file in r+ mode
    #   3. Delete /matrix/features and /matrix/barcodes (auto-created by BPCells)
    #   4. Re-write barcodes and features with proper string datasets
    #
    # The Python equivalent would be:
    #   import bpcells  # hypothetical
    #   bpcells.write_matrix_10x_hdf5(count_mat, h5path)
    #   with h5py.File(h5path, "r+") as f:
    #       mg = f["matrix"]
    #       del mg["features"], mg["barcodes"]
    #       create_str_dataset(mg, "barcodes", barcodes)
    #       fg = mg.create_group("features")
    #       create_str_dataset(fg, "name", features)
    #       create_str_dataset(fg, "id", [str(fid) for fid in (feature_ids or features)])
    #       ...

    raise NotImplementedError(
        "BPCells IterableMatrix support requires BPCells Python bindings "
        "which are not yet available. Please convert your matrix to a "
        "scipy.sparse.csc_matrix and use the standard write_mat path, "
        "or use dask.array with chunked HDF5 writes for large datasets."
    )


# ---------------------------------------------------------------------------
# write_clusters  (对应原R包函数: write_clusters)
# ---------------------------------------------------------------------------


def write_clusters(f: Any, clusters: dict) -> None:
    """Write cluster information to the HDF5 file.

    对应原R包函数: write_clusters <- function(f, clusters)

    Each cluster is stored as a group under ``/clusters/`` with:
    - ``name``: cluster name
    - ``group_names``: names of cluster levels
    - ``assignments``: 0-based integer indices into group_names
    - ``score``: always 0.0
    - ``clustering_type``: always "unknown"

    Args:
        f: An open ``h5py.File``.
        clusters: dict of ``{name: array-like}``.
    """
    import pandas as pd

    clusters_group = f.create_group("clusters")

    for name, cluster in clusters.items():
        group = clusters_group.create_group(name)

        # Determine levels (R: levels(cluster))
        if isinstance(cluster, pd.Categorical):
            levels = list(cluster.categories)
            codes = cluster.codes  # already 0-based, -1 for missing
        else:
            arr = np.asarray(cluster)
            levels = sorted(set(arr), key=lambda x: str(x))
            # Map values to 0-based indices
            level_to_code = {lv: i for i, lv in enumerate(levels)}
            codes = np.array([level_to_code[v] for v in arr], dtype=np.int32)

        # R stores: as.integer(cluster@.Data - 1) — zero-indexed
        create_str_dataset(group, "name", [name])
        create_str_dataset(group, "group_names", [str(lv) for lv in levels])
        create_dataset(group, "assignments", codes.astype(np.int32))
        create_dataset(group, "score", np.array([0.0], dtype=np.float64))
        create_str_dataset(group, "clustering_type", ["unknown"])


# ---------------------------------------------------------------------------
# write_projections  (对应原R包函数: write_projections)
# ---------------------------------------------------------------------------


def write_projections(f: Any, projections: dict) -> None:
    """Write projection (dimensionality reduction) data to the HDF5 file.

    对应原R包函数: write_projections <- function(f, projections)

    The 10x HDF5 convention stores projections as ``(2, n_barcodes)``
    (components first, observations second).  Input is ``(n_barcodes, 2)``
    as returned by ``adata.obsm`` / ``select_projections``, so we
    **transpose** before writing.

    Each projection is stored as a group under ``/projections/`` with:
    - ``name``: projection name
    - ``method``: "UMAP", "t-SNE", or the projection name itself
    - ``data``: float64 matrix of shape ``(2, n_barcodes)``

    Args:
        f: An open ``h5py.File``.
        projections: dict of ``{name: ndarray of shape (n_barcodes, 2)}``.
    """
    projections_group = f.create_group("projections")

    for name, projection in projections.items():
        arr = np.asarray(projection, dtype=np.float64)
        # AnnData obsm stores (n_barcodes, 2); louper expects (2, n_barcodes)
        arr = arr.T.copy()

        # Detect method (对应原R: grepl("umap", name, ignore.case = TRUE) etc.)
        name_lower = name.lower()
        if "umap" in name_lower:
            method = "UMAP"
        elif "tsne" in name_lower or "t-sne" in name_lower:
            method = "t-SNE"
        else:
            method = name

        group = projections_group.create_group(name)
        create_str_dataset(group, "name", [name])
        create_str_dataset(group, "method", [method])
        create_dataset(group, "data", arr)


# ---------------------------------------------------------------------------
# Metadata  (对应原R包函数: create_metadata, write_metadata)
# ---------------------------------------------------------------------------


def create_metadata(
    seurat_obj_version: str | None = None,
    anndata_version: str | None = None,
    scanpy_version: str | None = None,
) -> dict:
    """Build a metadata dict compatible with loupeR's HDF5 layout.

    对应原R包函数: create_metadata <- function(seurat_obj_version = NULL)

    Keys are preserved from the loupeR format for compatibility with
    the ``louper`` binary.  Values are updated for the Python ecosystem.

    Args:
        seurat_obj_version: Version of the Seurat/AnnData object (legacy name).
        anndata_version: Version string of the anndata library.
        scanpy_version: Version string of the scanpy library.

    Returns:
        Nested dict of metadata key-value pairs.
    """
    import platform as _platform
    import sys

    from importlib.metadata import version as _get_version

    # R version string
    py_ver = sys.version.split()[0]

    # Library versions
    if anndata_version is None:
        try:
            anndata_version = _get_version("anndata")
        except Exception:
            anndata_version = "unknown"
    if scanpy_version is None:
        try:
            scanpy_version = _get_version("scanpy")
        except Exception:
            scanpy_version = "unknown"
    try:
        h5py_version = _get_version("h5py")
    except Exception:
        h5py_version = "unknown"
    try:
        import h5py
        hdf5_version = ".".join(str(x) for x in h5py.version.hdf5_version_tuple)
    except Exception:
        hdf5_version = "unknown"
    try:
        loupepy_version = _get_version("loupepy")
    except Exception:
        loupepy_version = "0.1.0"

    meta: dict[str, Any] = {}
    meta["tool"] = "loupepy"
    meta["tool_version"] = loupepy_version
    meta["os"] = _platform.system()
    meta["system"] = _platform.platform()
    meta["language"] = "Python"
    meta["language_version"] = py_ver

    extra: dict[str, Any] = {}
    extra["loupeR_seurat_version"] = scanpy_version      # renamed for clarity
    extra["loupeR_seurat_object_version"] = seurat_obj_version or "n/a"
    extra["loupeR_hdf5r_version"] = h5py_version          # h5py replaces hdf5r
    extra["loupeR_hdf5_version"] = hdf5_version
    meta["extra"] = extra

    return meta


def write_metadata(
    f: Any,
    seurat_obj_version: str | None = None,
    anndata_version: str | None = None,
    scanpy_version: str | None = None,
) -> None:
    """Write metadata to the HDF5 file recursively.

    对应原R包函数: write_metadata <- function(f, seurat_obj_version)

    Args:
        f: An open ``h5py.File``.
        seurat_obj_version: Legacy name for Seurat object version.
        anndata_version: anndata version string.
        scanpy_version: scanpy version string.
    """
    metadata = create_metadata(seurat_obj_version, anndata_version, scanpy_version)

    def _create_datasets(parent_group: Any, data: dict, groupname: str) -> None:
        group = parent_group.create_group(groupname)
        for name, val in data.items():
            if isinstance(val, dict):
                _create_datasets(group, val, name)
            else:
                create_str_dataset(group, name, [str(val)])

    _create_datasets(f, metadata, "metadata")


# ---------------------------------------------------------------------------
# Low-level HDF5 dataset helpers
# ---------------------------------------------------------------------------


def create_dataset(
    obj: Any,
    key: str,
    value: np.ndarray,
    **kwargs: Any,
) -> Any:
    """Create a dataset and immediately close the handle.

    对应原R包函数: create_dataset <- function(obj, key, value, ...)

    In the R version, the dataset handle is explicitly closed to
    reclaim memory.  In h5py this is automatic when the handle goes
    out of scope, but we mimic the pattern for consistency.

    Args:
        obj: An ``h5py.File`` or ``h5py.Group``.
        key: Dataset name.
        value: Data to write (will be converted to numpy array).
        **kwargs: Passed to ``create_dataset``.

    Returns:
        The created dataset (handle).
    """
    value = np.asarray(value)
    dset = obj.create_dataset(key, data=value, **kwargs)
    return dset


def create_str_dataset(
    obj: Any,
    key: str,
    strs: list[str],
    **kwargs: Any,
) -> Any:
    """Create a **fixed-length** string dataset, matching loupeR/HDF5R behaviour.

    对应原R包函数: create_str_dataset <- function(obj, key, strs, ...)

    The louper binary requires fixed-length HDF5 strings (variable-length
    strings are rejected with *"variable length strings are not supported"*).
    We compute the maximum string length across all values and use
    ``h5py.string_dtype(encoding="ascii", length=N)`` — exactly matching
    the R ``hdf5r::H5T_STRING$new(size = max_len)`` behaviour.

    Args:
        obj: An ``h5py.File`` or ``h5py.Group``.
        key: Dataset name.
        strs: List of strings to write.
        **kwargs: Passed to ``create_dataset``.

    Returns:
        The created dataset.
    """
    strs_list = [str(s) if s is not None else "" for s in strs]

    # Compute max length — match R: max(as.numeric(lapply(strs, nchar)))
    if len(strs_list) == 0:
        max_len = 1
    else:
        max_len = max(len(s.encode("utf-8")) for s in strs_list)
        if max_len == 0:
            max_len = 1  # h5py requires length >= 1

    # Fixed-length ASCII/UTF-8 string type (louper-compatible)
    # R equivalent: hdf5r::H5T_STRING$new(size = max_len)
    dtype = h5py.string_dtype(encoding="ascii", length=max_len)

    return create_dataset(obj, key, np.array(strs_list, dtype=dtype), **kwargs)


# Import h5py here to avoid circular dependency — it's needed by create_str_dataset at module level
import h5py  # noqa: E402
