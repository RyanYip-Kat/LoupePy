"""
loupepy - Convert AnnData objects to 10x Genomics Loupe files.

A Python port of the loupeR R package (https://github.com/10XGenomics/loupeR).
Converts single-cell AnnData (h5ad) objects into .cloupe files for
visualization in 10x Genomics Loupe Browser.
"""

from loupepy.lib import create_loupe, create_loupe_from_anndata
from loupepy.hdf5 import create_hdf5
from loupepy.validate import (
    validate_barcodes,
    validate_clusters,
    validate_count_mat,
    validate_projections,
)
from loupepy.util import (
    counts_matrix_from_anndata,
    read_feature_ids_from_tsv,
    select_assay,
    select_clusters,
    select_projections,
)
from loupepy.install import setup

__version__ = "0.1.0"
__all__ = [
    "create_loupe",
    "create_loupe_from_anndata",
    "create_hdf5",
    "setup",
    "validate_barcodes",
    "validate_clusters",
    "validate_count_mat",
    "validate_projections",
    "counts_matrix_from_anndata",
    "read_feature_ids_from_tsv",
    "select_assay",
    "select_clusters",
    "select_projections",
]
