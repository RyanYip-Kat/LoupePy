"""
Tests for loupepy.err — error handling and bugreport generation.

Corresponds to loupeR tests/testthat/test-lib.R (error helpers section).
"""

import pytest

from loupepy.err import (
    SUCCESS,
    create_bugreport,
    create_bugreport_from_anndata,
    err,
    general_err,
    validation_err,
)


class TestErrHelpers:
    """Test the basic error/success primitives."""

    def test_err_returns_dict(self):
        result = err("something bad")
        assert isinstance(result, dict)
        assert result["success"] is False
        assert result["msg"] == "something bad"

    def test_success_constant(self):
        assert SUCCESS["success"] is True
        assert SUCCESS["msg"] is None

    def test_err_immutability_impact(self):
        """Multiple err calls should return distinct dicts."""
        r1 = err("msg1")
        r2 = err("msg2")
        assert r1["msg"] != r2["msg"]


class TestValidationErr:
    """Test formatted validation error messages."""

    def test_validation_err_format(self):
        msg = validation_err("bad barcodes", "count matrix")
        assert "formatting of your count matrix" in msg
        assert "bad barcodes" in msg
        assert "10xgen.com/louper" in msg

    def test_validation_err_different_name(self):
        msg = validation_err("too many groups", "clusters")
        assert "formatting of your clusters" in msg


class TestGeneralErr:
    """Test formatted general error messages."""

    def test_general_err_format(self):
        msg = general_err("status code 1", "creating the loupe file")
        assert "issue with creating the loupe file" in msg
        assert "status code 1" in msg
        assert "10xgen.com/louper" in msg


class TestCreateBugreport:
    """Test bugreport generation — these print to stdout, so we just verify
    they don't crash."""

    def test_create_bugreport_no_crash(self, simple_sparse_matrix, simple_clusters, simple_projections):
        """Bugreport should not raise on valid inputs."""
        create_bugreport(
            simple_sparse_matrix["matrix"],
            simple_clusters,
            simple_projections,
            assay_name="RNA",
            barcode_names=simple_sparse_matrix["barcodes"],
            feature_names=simple_sparse_matrix["features"],
        )

    def test_create_bugreport_empty(self):
        """Bugreport should handle empty inputs gracefully."""
        import scipy.sparse as sp
        import numpy as np

        empty_mat = sp.csc_matrix((0, 0))
        create_bugreport(
            empty_mat,
            {},
            {},
            barcode_names=[],
            feature_names=[],
        )

    def test_create_bugreport_from_anndata_no_crash(self, pbmc_adata):
        """Bugreport from AnnData should not crash."""
        # Ensure we have obsm projection
        if "X_umap" not in pbmc_adata.obsm and pbmc_adata.n_obs > 0:
            pbmc_adata.obsm["X_umap"] = np.random.randn(pbmc_adata.n_obs, 2).astype(np.float64)
        # Add categorical obs if not present
        if "leiden" not in pbmc_adata.obs.columns:
            import pandas as pd
            n = pbmc_adata.n_obs
            pbmc_adata.obs["leiden"] = pd.Categorical(
                np.random.choice(["0", "1", "2", "3"], n)
            )
        create_bugreport_from_anndata(pbmc_adata)
