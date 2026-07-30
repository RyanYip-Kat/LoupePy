"""
Error handling utilities and bugreport generation.

Corresponds to loupeR R/err.R.
"""

from __future__ import annotations

import sys
from typing import Any

# ---------------------------------------------------------------------------
# Error helpers (对应原R包函数: err, SUCCESS)
# ---------------------------------------------------------------------------

# 对应原R包常量: SUCCESS <- list(success = TRUE, msg = NULL)
SUCCESS: dict[str, Any] = {"success": True, "msg": None}


def err(msg: str) -> dict[str, Any]:
    """Generate an error result with the given message.

    对应原R包函数: err <- function(msg) list(success = FALSE, msg = msg)

    Args:
        msg: Error message string.

    Returns:
        dict with keys ``success`` (False) and ``msg`` (error string).
    """
    return {"success": False, "msg": msg}


# ---------------------------------------------------------------------------
# Formatted error messages (对应原R包函数: validation_err, general_err)
# ---------------------------------------------------------------------------


def validation_err(msg: str, name: str) -> str:
    """Format a validation error with a link to 10x support docs.

    对应原R包函数: validation_err <- function(msg, name)

    Args:
        msg: The specific validation error message.
        name: Human-readable name of the input being validated
              (e.g. "count matrix").

    Returns:
        Formatted error string.
    """
    return (
        f"\nIt looks like the formatting of your {name} does not match "
        f"the required formatting for LoupeR. "
        f"For further information, please see the documentation: "
        f"10xgen.com/louper\n\n{msg}"
    )


def general_err(msg: str, name: str) -> str:
    """Format a general error with a link to 10x support docs.

    对应原R包函数: general_err <- function(msg, name)

    Args:
        msg: The specific error message.
        name: Human-readable name of the operation that failed
              (e.g. "creating the loupe file").

    Returns:
        Formatted error string.
    """
    return (
        f"\nIt looks like there was an issue with {name}. "
        f"For further information, please see the documentation: "
        f"10xgen.com/louper\n\n{msg}"
    )


# ---------------------------------------------------------------------------
# Bugreport generation (对应原R包函数: create_bugreport, create_bugreport_from_seurat)
# ---------------------------------------------------------------------------


def create_bugreport_from_anndata(
    adata: Any,
    assay_name: str | None = None,
) -> None:
    """Generate a bugreport from an AnnData object for 10x support.

    对应原R包函数: create_bugreport_from_seurat <- function(obj)

    Include this report when reaching out to 10x Genomics Support or when
    filing a GitHub issue.

    Args:
        adata: An AnnData object.
        assay_name: Optional assay name override.
    """
    # metadata
    print("\nMetadata:\n")
    try:
        from importlib.metadata import version as _get_version

        anndata_version = _get_version("anndata")
    except Exception:
        anndata_version = "unknown"

    metadata = _create_metadata_anndata(anndata_version)
    _print_metadata(metadata)

    # selections
    named_assay = None
    try:
        from loupepy.util import select_assay

        named_assay = select_assay(adata)
    except Exception:
        pass

    if named_assay is None:
        print("\nAnnData:\n")
        print("No assay found")
        return

    assay_name = assay_name or named_assay.get("name", "unknown")

    try:
        from loupepy.util import select_clusters, select_projections

        clusters = select_clusters(adata)
        projections = select_projections(adata)
    except Exception:
        clusters = {}
        projections = {}

    try:
        from loupepy.util import counts_matrix_from_anndata

        count_mat = named_assay["matrix"]
        barcodes = named_assay["barcodes"]
    except Exception:
        count_mat = None
        barcodes = []

    create_bugreport(
        count_mat,
        clusters,
        projections,
        assay_name=assay_name,
        barcode_names=barcodes,
        skip_metadata=True,
    )


def create_bugreport(
    count_mat: Any,
    clusters: dict,
    projections: dict,
    assay_name: str | None = None,
    barcode_names: list | None = None,
    feature_names: list | None = None,
    skip_metadata: bool = False,
) -> None:
    """Generate a bugreport from raw data components.

    对应原R包函数: create_bugreport <- function(count_mat, clusters, projections, ...)

    Args:
        count_mat: A scipy sparse matrix (csc_matrix/csr_matrix) or None.
        clusters: dict of cluster name -> array-like of cluster assignments.
        projections: dict of projection name -> (barcodes × 2) ndarray.
        assay_name: Optional assay name string.
        barcode_names: Optional list of barcode names.
        feature_names: Optional list of feature names.
        skip_metadata: If True, skip printing the metadata section.
    """
    import random

    import numpy as np

    # metadata
    if not skip_metadata:
        print("\nMetadata:\n")
        try:
            from importlib.metadata import version as _get_version

            anndata_version = _get_version("anndata")
        except Exception:
            anndata_version = "unknown"
        metadata = _create_metadata_anndata(anndata_version)
        _print_metadata(metadata)

    # selections
    print("\nSelections:\n")
    if assay_name is not None:
        print("selected assay:")
        print(f"    {assay_name}")
    print("selected clusters:")
    for name in clusters:
        print(f"    {name}")
    print("selected projections:")
    for name in projections:
        print(f"    {name}")

    # matrix sampling
    print("\nMatrix Sampling:\n")
    if feature_names is None:
        feature_names = []
    if barcode_names is None:
        barcode_names = []

    f_sample = random.sample(
        list(feature_names), min(10, len(feature_names))
    ) if len(feature_names) > 0 else []
    b_sample = random.sample(
        list(barcode_names), min(10, len(barcode_names))
    ) if len(barcode_names) > 0 else []

    print(f"feature count: {len(feature_names)}")
    print(f"barcode count: {len(barcode_names)}")
    print("feature sampling:")
    for f in f_sample:
        print(f"    {f}")
    print("barcode sampling:")
    for b in b_sample:
        print(f"    {b}")

    # validation
    print("\nValidation:\n")
    try:
        from loupepy.validate import (
            validate_clusters,
            validate_count_mat,
            validate_projections,
        )

        _print_validation("count matrix:", validate_count_mat(count_mat))
        _print_validation(
            "clusters:    ",
            validate_clusters(clusters, len(barcode_names) if barcode_names is not None else 0),
        )
        _print_validation(
            "projections: ",
            validate_projections(projections, len(barcode_names) if barcode_names is not None else 0),
        )
    except Exception as e:
        print(f"    Validation error: {e}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _create_metadata_anndata(anndata_version: str) -> dict:
    """Build metadata dict equivalent to create_metadata() from loupeR.

    Keys are kept compatible with loupeR's HDF5 metadata structure so the
    louper executable can read them. Values are updated for the Python
    environment.
    """
    import platform
    import sys

    from importlib.metadata import version as _get_version

    try:
        h5py_version = _get_version("h5py")
    except Exception:
        h5py_version = "unknown"

    try:
        import h5py
        hdf5_version = h5py.version.hdf5_version_tuple
        hdf5_version_str = ".".join(str(x) for x in hdf5_version)
    except Exception:
        hdf5_version_str = "unknown"

    try:
        loupepy_version = _get_version("loupepy")
    except Exception:
        loupepy_version = "0.1.0"

    language_version = sys.version.split()[0]

    meta: dict[str, Any] = {}
    meta["tool"] = "loupepy"
    meta["tool_version"] = loupepy_version
    meta["os"] = platform.system()
    meta["system"] = platform.platform()
    meta["language"] = "Python"
    meta["language_version"] = language_version

    extra: dict[str, Any] = {}
    extra["loupeR_anndata_version"] = anndata_version
    extra["loupeR_seurat_object_version"] = "n/a"
    extra["loupeR_hdf5r_version"] = h5py_version
    extra["loupeR_hdf5_version"] = hdf5_version_str
    meta["extra"] = extra

    return meta


def _print_metadata(metadata: dict, prefix: str = "") -> None:
    """Recursively print a metadata dict.

    对应原R包函数: print_metadata <- function(metadata, prefix = "")
    """
    for name, val in metadata.items():
        if isinstance(val, dict):
            print(f"{prefix}{name}:")
            _print_metadata(val, prefix + "    ")
        else:
            print(f"{prefix}{name}: {val}")


def _print_validation(name: str, res: dict) -> None:
    """Print a single validation result.

    对应原R包函数: print_validation (定义在 create_bugreport 内部)
    """
    if res.get("success"):
        print(f"    {name} (VALID)")
    else:
        print(f"    {name} (INVALID) {res.get('msg', '')}")
