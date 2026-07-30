"""
Shared pytest fixtures for loupepy tests.

Uses scanpy's PBMC 3k dataset as the reference test data (equivalent to
the Seurat pbmc_small dataset commonly used in loupeR tests).
"""

import os

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Session-scoped EULA auto-accept
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _auto_accept_eula():
    """Auto-accept the EULA for the entire test session."""
    os.environ["AUTO_ACCEPT_EULA"] = "true"
    from loupepy.eula import eula_create

    # Create the EULA lock file so needs_setup doesn't block
    try:
        eula_create()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# PBMC data (session-scoped, cached to avoid repeated network calls)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def pbmc_adata():
    """Load scanpy's PBMC 3k dataset once per test session."""
    import scanpy as sc

    try:
        adata = sc.datasets.pbmc3k()
    except Exception:
        # Fallback: create a minimal synthetic AnnData for offline testing
        import anndata
        import pandas as pd

        np.random.seed(123)
        n_obs, n_vars = 100, 50
        X = np.abs(np.random.poisson(5, size=(n_obs, n_vars))).astype(np.float32)
        adata = anndata.AnnData(
            X=X,
            obs={
                "n_genes": np.random.randint(1, 50, n_obs),
                "orig.ident": pd.Categorical(["sample1"] * n_obs),
                "leiden": pd.Categorical(np.random.choice(["0", "1", "2", "3"], n_obs)),
            },
            var={"gene_symbols": [f"GENE_{i}" for i in range(n_vars)]},
        )
        adata.obs_names = [f"AAACATACAAACAG-{i}" for i in range(n_obs)]
        adata.var_names = [f"ENSG{i:011d}" for i in range(n_vars)]
        # Add a 2D projection for select_projections
        adata.obsm["X_umap"] = np.random.randn(n_obs, 2).astype(np.float64)

    # Ensure we have a raw counts layer
    adata.raw = adata.copy()
    # Ensure there's a 2D projection in obsm
    if "X_umap" not in adata.obsm and adata.n_obs > 0:
        adata.obsm["X_umap"] = np.random.randn(adata.n_obs, 2).astype(np.float64)
    # Ensure there's a categorical obs column for clusters
    if "leiden" not in adata.obs.columns:
        import pandas as pd
        adata.obs["leiden"] = pd.Categorical(
            np.random.choice(["0", "1", "2", "3"], adata.n_obs)
        )
    return adata


@pytest.fixture(scope="session")
def processed_adata(pbmc_adata):
    """Return a pre-processed AnnData with clusters and projections."""
    import scanpy as sc

    adata = pbmc_adata.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(1000, adata.n_vars))
    adata = adata[:, adata.var.highly_variable]
    sc.pp.scale(adata, max_value=10)
    n_comps = min(50, adata.n_vars - 1)
    sc.tl.pca(adata, n_comps=n_comps)
    n_pcs = min(30, n_comps)
    sc.pp.neighbors(adata, n_pcs=n_pcs)
    sc.tl.umap(adata)
    try:
        sc.tl.leiden(adata)
    except Exception:
        # Fallback if leidenalg/igraph not available
        import pandas as pd
        adata.obs["leiden"] = pd.Categorical(
            np.random.choice(["0", "1", "2", "3"], adata.n_obs)
        )
    return adata


# ---------------------------------------------------------------------------
# Simple test data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_sparse_matrix():
    """Create a simple scipy sparse CSC matrix with valid barcodes."""
    import scipy.sparse as sp

    n_features, n_barcodes = 10, 5
    mat = sp.random(n_barcodes, n_features, density=0.3, format="csr", dtype=np.float64)
    mat.data = np.abs(mat.data).astype(np.int32)

    # Valid 10x barcodes
    barcodes = [
        "AAACATACAAACAG-1",
        "AGACATACAAACAG-1",
        "ACACATACAAACAG-1",
        "CAACATACAAACAG-1",
        "GAACATACAAACAG-1",
    ]
    features = [f"gene_{i}" for i in range(n_features)]

    return {"matrix": mat, "barcodes": barcodes, "features": features}


@pytest.fixture
def simple_clusters():
    """Create simple cluster data matching simple_sparse_matrix."""
    import pandas as pd

    clusters = {
        "active_cluster": pd.Categorical(["A", "B", "A", "C", "B"]),
        "cell_type": pd.Categorical(["T", "B", "T", "NK", "B"]),
    }
    return clusters


@pytest.fixture
def simple_projections():
    """Create simple 2D projections matching simple_sparse_matrix."""
    n_barcodes = 5
    np.random.seed(42)
    proj_umap = np.random.randn(n_barcodes, 2).astype(np.float64)
    proj_tsne = np.random.randn(n_barcodes, 2).astype(np.float64)
    return {"X_umap": proj_umap, "X_tsne": proj_tsne}


@pytest.fixture
def temp_h5_path(tmp_path):
    """Return a temporary HDF5 file path."""
    return str(tmp_path / "test.h5")
