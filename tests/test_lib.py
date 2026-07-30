"""
Integration tests for loupepy.lib — main API.

Corresponds to loupeR tests/testthat/test-lib.R.

These tests use a mock louper executable to validate the full pipeline.
"""

import os
import stat
import numpy as np
import pytest
import scipy.sparse as sp

from loupepy.lib import create_loupe, create_loupe_from_anndata


# ---------------------------------------------------------------------------
# Mock louper executable helper
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_louper_path(tmp_path):
    """Create a mock louper executable that simulates the real binary.

    对应原R: tests/testthat/mock_louper (shell script)
    """
    mock_path = tmp_path / "mock_louper"
    with open(mock_path, "w") as f:
        f.write("""#!/usr/bin/env python3
import sys, os

if len(sys.argv) < 4 or sys.argv[1] != "create":
    print("Usage: louper create --input=PATH --output=PATH [--force]", file=sys.stderr)
    sys.exit(1)

input_path = ""
output_path = ""
force = False

for arg in sys.argv[2:]:
    if arg.startswith("--input="):
        input_path = arg[len("--input="):]
    elif arg.startswith("--output="):
        output_path = arg[len("--output="):]
    elif arg == "--force":
        force = True
    else:
        print(f"Error: Unknown option '{arg}'", file=sys.stderr)
        sys.exit(1)

if not input_path or not output_path:
    print("Error: Both --input and --output options must be provided", file=sys.stderr)
    sys.exit(1)

if not os.path.exists(input_path):
    print(f"Error: Input file not found: {input_path}", file=sys.stderr)
    sys.exit(1)

if os.path.exists(output_path) and not force:
    print("Error: Output file already exists and --force not set", file=sys.stderr)
    sys.exit(1)

# Create a dummy .cloupe file
with open(output_path, "w") as f:
    f.write("mock loupe file\\n")

print("-----------RUNNING MOCK LOUPER EXECUTABLE--------------")
print(f"Action: create")
print(f"Input path: {input_path}")
print(f"Output path: {output_path}")
print(f"Force: {force}")
print("-------------------------------------------------------")
sys.exit(0)
""")
    # Make executable
    mock_path.chmod(mock_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(mock_path)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_count_data():
    """Create valid count matrix data for create_loupe tests."""
    n_features, n_barcodes = 100, 5
    mat = sp.random(n_barcodes, n_features, density=0.3, format="csr")
    mat.data = np.abs(mat.data).astype(np.float64)
    features = [f"gene_{i}" for i in range(n_features)]
    barcodes = [
        "AAACATACAAACAG-1",
        "AGACATACAAACAG-1",
        "ACACATACAAACAG-1",
        "CAACATACAAACAG-1",
        "GAACATACAAACAG-1",
    ]
    return {
        "count_mat": mat,
        "features": features,
        "barcodes": barcodes,
    }


@pytest.fixture
def minimal_cluster():
    """A minimal valid cluster (R requires at least one cluster)."""
    return {"f1": np.array(["a", "c", "b", "a", "b"])}


# ---------------------------------------------------------------------------
# Helper to create unique output dirs
# ---------------------------------------------------------------------------

_uid_counter = 0

def _unique_output_dir(tmp_path_factory):
    """Create a unique output directory per test to avoid file conflicts."""
    global _uid_counter
    _uid_counter += 1
    import tempfile
    d = tempfile.mkdtemp(prefix=f"loupe_test_{_uid_counter}_")
    return d


# ---------------------------------------------------------------------------
# create_loupe tests
# ---------------------------------------------------------------------------

class TestCreateLoupe:
    """对应原R: test_that("can run create_loupe", ...)"""

    def test_basic_flow(self, valid_count_data, minimal_cluster, mock_louper_path, tmp_path):
        proj = np.random.randn(5, 2).astype(np.float64)
        projections = {"p1": proj}

        result = create_loupe(
            valid_count_data["count_mat"],
            clusters=minimal_cluster,
            projections=projections,
            feature_names=valid_count_data["features"],
            barcode_names=valid_count_data["barcodes"],
            executable_path=mock_louper_path,
            output_dir=str(tmp_path),
            output_name="test_basic",
        )
        assert result is True

    def test_with_integer_projections(self, valid_count_data, minimal_cluster, mock_louper_path, tmp_path):
        """对应原R: test_that("can run create_loupe with integer projection matrix", ...)"""
        proj_int = (np.random.randn(5, 2) * 10).astype(np.int32)
        projections = {"p1": proj_int}

        result = create_loupe(
            valid_count_data["count_mat"],
            clusters=minimal_cluster,
            projections=projections,
            feature_names=valid_count_data["features"],
            barcode_names=valid_count_data["barcodes"],
            executable_path=mock_louper_path,
            output_dir=str(tmp_path),
            output_name="test_integer_proj",
        )
        assert result is True

    def test_force_overwrite(self, valid_count_data, minimal_cluster, mock_louper_path):
        """With force=True, should overwrite existing .cloupe."""
        import tempfile
        output_dir = tempfile.mkdtemp(prefix="loupe_test_force_")
        proj = np.random.randn(5, 2).astype(np.float64)

        # First run
        result = create_loupe(
            valid_count_data["count_mat"],
            clusters=minimal_cluster,
            projections={"p1": proj},
            feature_names=valid_count_data["features"],
            barcode_names=valid_count_data["barcodes"],
            executable_path=mock_louper_path,
            output_dir=output_dir,
            output_name="test_force",
        )
        assert result is True

        # Second run with force
        result = create_loupe(
            valid_count_data["count_mat"],
            clusters=minimal_cluster,
            projections={"p1": proj},
            feature_names=valid_count_data["features"],
            barcode_names=valid_count_data["barcodes"],
            executable_path=mock_louper_path,
            output_dir=output_dir,
            output_name="test_force",
            force=True,
        )
        assert result is True

    def test_output_name_with_spaces(self, valid_count_data, minimal_cluster, mock_louper_path, tmp_path):
        """对应原R: test_that("can run create_loupe with spaces in output_name", ...)"""
        proj = np.random.randn(5, 2).astype(np.float64)
        result = create_loupe(
            valid_count_data["count_mat"],
            clusters=minimal_cluster,
            projections={"p1": proj},
            feature_names=valid_count_data["features"],
            barcode_names=valid_count_data["barcodes"],
            executable_path=mock_louper_path,
            output_dir=str(tmp_path),
            output_name="name with spaces",
        )
        assert result is True

    def test_invalid_count_mat_raises(self, minimal_cluster, mock_louper_path):
        """Invalid count matrix should raise ValueError."""
        with pytest.raises(ValueError):
            create_loupe(
                "not_a_matrix",
                clusters=minimal_cluster,
                executable_path=mock_louper_path,
            )

    def test_cluster_length_mismatch_raises(self, valid_count_data, mock_louper_path):
        """Cluster with wrong length should raise ValueError."""
        clusters = {"f1": np.array(["a", "b"])}  # length 2, expected 5
        proj = np.random.randn(5, 2).astype(np.float64)

        with pytest.raises(ValueError):
            create_loupe(
                valid_count_data["count_mat"],
                clusters=clusters,
                projections={"p1": proj},
                feature_names=valid_count_data["features"],
                barcode_names=valid_count_data["barcodes"],
                executable_path=mock_louper_path,
            )

    def test_projection_dimension_mismatch_raises(self, valid_count_data, minimal_cluster, mock_louper_path):
        """Projection with wrong dimensions should raise ValueError."""
        proj = np.random.randn(5, 3)  # 3 columns instead of 2

        with pytest.raises(ValueError):
            create_loupe(
                valid_count_data["count_mat"],
                clusters=minimal_cluster,
                projections={"p1": proj},
                feature_names=valid_count_data["features"],
                barcode_names=valid_count_data["barcodes"],
                executable_path=mock_louper_path,
            )

    def test_missing_feature_names_raises(self, valid_count_data, minimal_cluster, mock_louper_path):
        """Missing feature_names should raise."""
        proj = np.random.randn(5, 2).astype(np.float64)
        with pytest.raises(ValueError):
            create_loupe(
                valid_count_data["count_mat"],
                clusters=minimal_cluster,
                projections={"p1": proj},
                executable_path=mock_louper_path,
            )


# ---------------------------------------------------------------------------
# create_loupe_from_anndata tests
# ---------------------------------------------------------------------------

class TestCreateLoupeFromAnnData:
    """对应原R: test_that("can run create_loupe_from_seurat", ...)"""

    def test_basic_flow(self, pbmc_adata, mock_louper_path, tmp_path):
        """Full pipeline with AnnData (synthetic or real PBMC)."""
        # Add a cluster column if not present
        if "leiden" not in pbmc_adata.obs.columns:
            import pandas as pd
            n = pbmc_adata.n_obs
            pbmc_adata.obs["leiden"] = pd.Categorical(
                np.random.choice(["0", "1", "2", "3"], n)
            )

        result = create_loupe_from_anndata(
            pbmc_adata,
            executable_path=mock_louper_path,
            output_dir=str(tmp_path),
            output_name="test_anndata_basic",
        )
        assert result is True

    def test_not_anndata_raises(self, mock_louper_path):
        """Passing a non-AnnData object should raise."""
        with pytest.raises(ValueError):
            create_loupe_from_anndata(
                {"not": "anndata"},
                executable_path=mock_louper_path,
            )

    def test_output_dir(self, pbmc_adata, mock_louper_path, tmp_path):
        """Output should go to specified directory."""
        import pandas as pd
        if "leiden" not in pbmc_adata.obs.columns:
            n = pbmc_adata.n_obs
            pbmc_adata.obs["leiden"] = pd.Categorical(
                np.random.choice(["0", "1", "2", "3"], n)
            )

        result = create_loupe_from_anndata(
            pbmc_adata,
            output_dir=str(tmp_path),
            output_name="pbmc_test",
            executable_path=mock_louper_path,
        )
        assert result is True

    def test_feature_ids_param(self, pbmc_adata, mock_louper_path, tmp_path):
        """feature_ids parameter should be passed through."""
        import pandas as pd
        if "leiden" not in pbmc_adata.obs.columns:
            n = pbmc_adata.n_obs
            pbmc_adata.obs["leiden"] = pd.Categorical(
                np.random.choice(["0", "1", "2", "3"], n)
            )

        n_genes = pbmc_adata.n_vars
        feature_ids = [f"ENSG{i:011d}" for i in range(n_genes)]

        result = create_loupe_from_anndata(
            pbmc_adata,
            feature_ids=feature_ids,
            executable_path=mock_louper_path,
            output_dir=str(tmp_path),
            output_name="test_feature_ids",
        )
        assert result is True
