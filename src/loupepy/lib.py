"""
Main API: convert AnnData objects to 10x Genomics Loupe files.

Corresponds to loupeR R/lib.R.

Provides two levels of API:

- ``create_loupe_from_anndata(adata)`` — high-level, one-shot conversion
  of an AnnData object.

- ``create_loupe(count_mat, ...)`` — low-level, full control over the
  count matrix, clusters, and projections included in the Loupe file.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np

from loupepy.err import SUCCESS, general_err, validation_err
from loupepy.util import log_msg


# ---------------------------------------------------------------------------
# High-level API: create_loupe_from_anndata
# 对应原R包函数: create_loupe_from_seurat
# ---------------------------------------------------------------------------


def create_loupe_from_anndata(
    adata: Any,
    output_dir: str | None = None,
    output_name: str | None = None,
    metadata_cols: list[str] | None = None,
    dedup_clusters: bool = False,
    feature_ids: list | np.ndarray | None = None,
    executable_path: str | None = None,
    force: bool = False,
) -> bool:
    """Create a Loupe file from an AnnData object.

    对应原R包函数: create_loupe_from_seurat <- function(obj, ...)

    This is the **recommended** entry point for most users.  It
    automatically extracts the count matrix, clusters, and projections
    from the AnnData object and passes them to :func:`create_loupe`.

    Usage::

        import scanpy as sc
        import loupepy

        adata = sc.read_h5ad("my_data.h5ad")
        loupepy.create_loupe_from_anndata(adata, output_name="my_loupe")

    Args:
        adata: An AnnData object (``anndata.AnnData``).
        output_dir: Optional directory for the output ``.cloupe`` file.
        output_name: Optional base name (without ``.cloupe`` extension).
        metadata_cols: Whitelist of ``adata.obs`` columns to include as
                       clusters.  If None, all suitable columns are included.
        dedup_clusters: If True, remove numerically duplicate clusters.
        feature_ids: Optional array of feature IDs (Ensembl IDs) for
                     the count matrix.
        executable_path: Optional path to the ``louper`` binary.
        force: If True, overwrite an existing ``.cloupe`` file.

    Returns:
        ``True`` on success.

    Raises:
        ValueError: If the input is not an AnnData object, no usable
                    assay is found, or validation fails.
    """
    from loupepy.install import needs_setup

    # --- Check setup ---
    v = needs_setup(executable_path)
    if not v["success"]:
        raise RuntimeError(v["msg"])

    # --- Validate input type (对应原R: is(obj, "Seurat")) ---
    _check_anndata(adata)

    log_msg("extracting matrix, clusters, and projections")

    # --- Extract assay ---
    from loupepy.util import select_assay

    named_assay = select_assay(adata)
    if named_assay is None:
        raise ValueError(
            validation_err("could not find a usable count matrix", "AnnData object")
        )

    assay_name_resolved = named_assay["name"]
    count_mat = named_assay["matrix"]
    barcode_names = named_assay["barcodes"]
    feature_names_list = named_assay.get("features", [])

    # --- Extract clusters ---
    from loupepy.util import select_clusters

    clusters = select_clusters(
        adata,
        dedup=dedup_clusters,
        metadata_cols=metadata_cols,
    )

    # --- Extract projections ---
    from loupepy.util import select_projections

    projections = select_projections(adata)

    log_msg("selected assay:", assay_name_resolved)
    log_msg("selected clusters:", list(clusters.keys()))
    log_msg("selected projections:", list(projections.keys()))

    # --- Get AnnData version for metadata ---
    anndata_version = None
    scanpy_version = None
    try:
        from importlib.metadata import version as _get_version

        anndata_version = _get_version("anndata")
    except Exception:
        pass
    try:
        from importlib.metadata import version as _get_version

        scanpy_version = _get_version("scanpy")
    except Exception:
        pass

    # --- Delegate to create_loupe ---
    success = create_loupe(
        count_mat=count_mat,
        clusters=clusters,
        projections=projections,
        output_dir=output_dir,
        output_name=output_name,
        feature_ids=feature_ids,
        feature_names=feature_names_list,
        barcode_names=barcode_names,
        executable_path=executable_path,
        force=force,
        anndata_version=anndata_version,
        scanpy_version=scanpy_version,
    )

    return success


# ---------------------------------------------------------------------------
# Low-level API: create_loupe
# 对应原R包函数: create_loupe
# ---------------------------------------------------------------------------


def create_loupe(
    count_mat: Any,
    clusters: dict | None = None,
    projections: dict | None = None,
    output_dir: str | None = None,
    output_name: str | None = None,
    feature_ids: list | np.ndarray | None = None,
    feature_names: list | np.ndarray | None = None,
    barcode_names: list | np.ndarray | None = None,
    executable_path: str | None = None,
    force: bool = False,
    anndata_version: str | None = None,
    scanpy_version: str | None = None,
) -> bool:
    """Create a Loupe file from raw data components.

    对应原R包函数: create_loupe <- function(count_mat, clusters = list(),
                                             projections = list(), ...)

    This is the **low-level** API.  Use :func:`create_loupe_from_anndata`
    for automatic extraction from an AnnData object.

    Args:
        count_mat: A scipy sparse matrix (csc_matrix preferred).
                   Rows are features, columns are barcodes.
        clusters: Optional dict ``{name: array-like}`` of cluster
                  assignments.  Defaults to ``{}``.
        projections: Optional dict ``{name: ndarray}`` of 2-D
                     projections.  Defaults to ``{}``.
        output_dir: Optional directory for the ``.cloupe`` file.
        output_name: Optional base name (default ``"converted"``).
        feature_ids: Optional array of feature IDs.
        feature_names: Feature names (required for sparse matrices).
        barcode_names: Barcode names (required for sparse matrices).
        executable_path: Optional path to the ``louper`` binary.
        force: If True, overwrite an existing ``.cloupe`` file.
        anndata_version: anndata version string for metadata.
        scanpy_version: scanpy version string for metadata.

    Returns:
        ``True`` on success.

    Raises:
        ValueError: If validation fails for any component.
        RuntimeError: If the louper executable is not found or fails.
    """
    import scipy.sparse as sp

    from loupepy.install import needs_setup

    if clusters is None:
        clusters = {}
    if projections is None:
        projections = {}

    # --- Check setup ---
    v = needs_setup(executable_path)
    if not v["success"]:
        raise RuntimeError(v["msg"])

    # --- Validate count matrix ---
    log_msg("validating count matrix")
    from loupepy.validate import validate_count_mat

    ok = validate_count_mat(
        count_mat,
        feature_ids=feature_ids,
        feature_names=feature_names,
        barcode_names=barcode_names,
    )
    if not ok["success"]:
        raise ValueError(validation_err(ok["msg"], "count matrix"))

    # Resolve barcodes for subsequent validation
    if barcode_names is not None:
        barcode_count = len(barcode_names)
    elif sp.issparse(count_mat):
        barcode_count = count_mat.shape[1]
    else:
        barcode_count = np.asarray(count_mat).shape[1]

    # --- Validate clusters ---
    log_msg("validating clusters")
    from loupepy.validate import validate_clusters

    ok = validate_clusters(clusters, barcode_count)
    if not ok["success"]:
        raise ValueError(validation_err(ok["msg"], "clusters"))

    # --- Validate projections ---
    log_msg("validating projections")
    from loupepy.validate import validate_projections

    ok = validate_projections(projections, barcode_count)
    if not ok["success"]:
        raise ValueError(validation_err(ok["msg"], "projections"))

    # --- Create HDF5 interchange file ---
    h5path = os.path.join(tempfile.gettempdir(), f"{next(tempfile._get_candidate_names())}.h5")
    log_msg("creating temporary hdf5 file:", h5path)

    from loupepy.hdf5 import create_hdf5

    ok = create_hdf5(
        count_mat,
        clusters,
        projections,
        h5path,
        feature_ids=feature_ids,
        feature_names=feature_names,
        barcode_names=barcode_names,
        anndata_version=anndata_version,
        scanpy_version=scanpy_version,
    )
    if not ok["success"]:
        raise RuntimeError(general_err(ok["msg"], "creating the temporary hdf5 file"))

    # --- Invoke louper executable ---
    log_msg("invoking louper executable")
    from loupepy.cmd import louper_create_cloupe

    ok = louper_create_cloupe(
        h5path,
        output_dir=output_dir,
        output_name=output_name,
        executable_path=executable_path,
        force=force,
    )
    if not ok["success"]:
        raise RuntimeError(general_err(ok["msg"], "creating the loupe file"))

    # --- Clean up temp file ---
    try:
        os.remove(h5path)
    except OSError:
        pass

    return True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_anndata(adata: Any) -> None:
    """Validate that *adata* is an AnnData object.

    对应原R: if (!is(obj, "Seurat")) stop(...)
    """
    try:
        from anndata import AnnData

        if not isinstance(adata, AnnData):
            raise ValueError(
                validation_err(
                    f"input object was not an AnnData object (got {type(adata).__name__})",
                    "AnnData object",
                )
            )
    except ImportError:
        # If anndata is not installed, do a duck-type check
        if not (hasattr(adata, "X") and hasattr(adata, "obs") and hasattr(adata, "var")):
            raise ValueError(
                validation_err(
                    "input object does not look like an AnnData object "
                    "(missing X, obs, or var attributes)",
                    "AnnData object",
                )
            )
