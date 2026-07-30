"""
Tests for loupepy.hdf5 — HDF5 interchange file creation.

Corresponds to loupeR tests/testthat/test-hdf5.R.

Verifies that the generated HDF5 file has exactly the same structure
and data types as the loupeR R package output.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from loupepy.hdf5 import create_hdf5


class TestCreateHDF5:
    """对应原R: test_that("can create hdf5", ...)"""

    def test_basic_hdf5_structure(self, temp_h5_path):
        """Spot-check matrix, features, clusters, projections, metadata."""
        barcode_count = 5
        feature_count = 100

        # AnnData convention: (n_barcodes, n_features), internally transposed
        # by write_mat to (n_features, n_barcodes) in CSC for 10x HDF5.
        mat = sp.random(barcode_count, feature_count, density=0.3, format="csr")
        mat.data = np.abs(mat.data).astype(np.float64)

        features = [f"row{i}" for i in range(1, feature_count + 1)]
        barcodes = [f"col{i}" for i in range(1, barcode_count + 1)]

        clusters = {
            "f1": np.array(["a", "c", "b", "a", "b"]),
        }
        proj = np.random.randn(barcode_count, 2).astype(np.float64)
        projections = {"p1": proj}

        result = create_hdf5(
            mat, clusters, projections, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
            seurat_obj_version="1.2.3",
        )
        assert result["success"] is True, f"HDF5 creation failed: {result.get('msg')}"

        # Verify structure
        import h5py

        # Expected: write_mat transposes (barcodes,features) → (features,barcodes) CSC
        expected_csc = mat.T.tocsc()

        with h5py.File(temp_h5_path, "r") as f:
            # --- /matrix ---
            mg = f["matrix"]
            bc_ds = mg["barcodes"]
            # h5py returns byte strings; decode for comparison
            assert [s.decode("utf-8") if isinstance(s, bytes) else s for s in bc_ds[:]] == \
                   [f"col{i}" for i in range(1, barcode_count + 1)]

            data_ds = mg["data"]
            np.testing.assert_array_almost_equal(data_ds[:], expected_csc.data.astype(np.int32))

            shape_ds = mg["shape"]
            assert list(shape_ds[:]) == [feature_count, barcode_count]

            # --- /matrix/features ---
            fg = mg["features"]
            fnames = fg["name"]
            decoded_names = [s.decode("utf-8") if isinstance(s, bytes) else s for s in fnames[:]]
            assert decoded_names == features

            fids = fg["id"]
            # Default: feature_0, feature_1, ...
            expected_ids = [f"feature_{i}" for i in range(feature_count)]
            decoded_ids = [s.decode("utf-8") if isinstance(s, bytes) else s for s in fids[:]]
            assert decoded_ids == expected_ids

            ftypes = fg["feature_type"]
            assert all((ft.decode("utf-8") if isinstance(ft, bytes) else ft) == "Gene Expression"
                       for ft in ftypes[:])

            # --- /projections ---
            pg = f["projections"]
            assert "p1" in pg
            p1g = pg["p1"]
            p1_data = p1g["data"][:]
            # Projections are transposed on write: (n_barcodes,2) → (2,n_barcodes)
            np.testing.assert_array_almost_equal(p1_data, proj.T)

            p1_method = p1g["method"]
            assert p1_method[()] == b"p1"  # not umap/tsne → keeps original name

            # --- /clusters ---
            cg = f["clusters"]
            assert "f1" in cg
            c1g = cg["f1"]
            assignments = c1g["assignments"][:]
            expected_assignments = np.array([0, 2, 1, 0, 1], dtype=np.int32)
            np.testing.assert_array_equal(assignments, expected_assignments)

            group_names = [str(n, "utf-8") for n in c1g["group_names"][:]]
            assert group_names == ["a", "b", "c"]

            score = c1g["score"]
            assert score[()] == 0.0

            ctype = c1g["clustering_type"]
            assert ctype[()] == b"unknown"

            # --- /metadata ---
            md = f["metadata"]
            assert md["tool"][()] == b"loupepy"
            assert md["language"][()] == b"Python"

    def test_custom_feature_ids(self, temp_h5_path):
        """对应原R: test_that("can create hdf5 custom feature ids", ...)"""
        barcode_count = 5
        mat = sp.random(barcode_count, 3, density=0.5, format="csr")
        features = [f"r{i}" for i in range(1, 4)]
        barcodes = [f"c{i}" for i in range(1, barcode_count + 1)]
        feature_ids = ["one", "two", "three"]

        result = create_hdf5(
            mat, {}, {}, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
            feature_ids=feature_ids,
        )
        assert result["success"] is True

        import h5py
        with h5py.File(temp_h5_path, "r") as f:
            fids = f["matrix"]["features"]["id"]
            decoded = [s.decode("utf-8") if isinstance(s, bytes) else s for s in fids[:]]
            assert decoded == feature_ids

    def test_integer_projection_cast_to_float(self, temp_h5_path):
        """对应原R: test_that("will cast integer projections to float", ...)"""
        barcode_count = 5
        mat = sp.random(barcode_count, 3, density=0.5, format="csr")
        features = [f"r{i}" for i in range(1, 4)]
        barcodes = [f"c{i}" for i in range(1, barcode_count + 1)]

        proj_int = (np.random.randn(barcode_count, 2) * 10).astype(np.int32)
        projections = {"p1": proj_int}

        result = create_hdf5(
            mat, {}, projections, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is True

        import h5py
        with h5py.File(temp_h5_path, "r") as f:
            p1_data = f["projections"]["p1"]["data"]
            assert p1_data.dtype == np.float64
            # Projections transposed on write: (n_barcodes,2) → (2,n_barcodes)
            np.testing.assert_array_equal(p1_data[:], proj_int.T.astype(np.float64))

    def test_umap_method_detection(self, temp_h5_path):
        """UMAP projections should have method='UMAP'."""
        barcode_count = 5
        mat = sp.random(barcode_count, 3, density=0.5, format="csr")
        features = [f"r{i}" for i in range(1, 4)]
        barcodes = [f"c{i}" for i in range(1, barcode_count + 1)]
        proj = np.random.randn(barcode_count, 2).astype(np.float64)
        projections = {"umap": proj}

        result = create_hdf5(
            mat, {}, projections, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is True

        import h5py
        with h5py.File(temp_h5_path, "r") as f:
            method = f["projections"]["umap"]["method"]
            assert method[()] == b"UMAP"

    def test_tsne_method_detection(self, temp_h5_path):
        """t-SNE projections should have method='t-SNE'."""
        barcode_count = 5
        mat = sp.random(barcode_count, 3, density=0.5, format="csr")
        features = [f"r{i}" for i in range(1, 4)]
        barcodes = [f"c{i}" for i in range(1, barcode_count + 1)]
        proj = np.random.randn(barcode_count, 2).astype(np.float64)
        projections = {"X_tsne": proj}

        result = create_hdf5(
            mat, {}, projections, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is True

        import h5py
        with h5py.File(temp_h5_path, "r") as f:
            method = f["projections"]["X_tsne"]["method"]
            assert method[()] == b"t-SNE"

    def test_existing_file_rejected(self, temp_h5_path):
        """Should not overwrite without explicit flag."""
        # Create file first
        import h5py
        with h5py.File(temp_h5_path, "w"):
            pass

        mat = sp.random(5, 3, density=0.5, format="csr")
        features = ["a"] * 3
        barcodes = ["AAACATACAAACAG-1"] * 5

        result = create_hdf5(
            mat, {}, {}, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is False
        assert "already exists" in result["msg"]

    def test_no_clusters_ok(self, temp_h5_path):
        """HDF5 should work with empty clusters."""
        mat = sp.random(5, 3, density=0.5, format="csr")
        features = [f"r{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1"] * 5
        # Not valid barcodes for uniqueness, but... let's use unique ones
        barcodes = [f"AAACATACAAACAG-{i}" for i in range(5)]

        result = create_hdf5(
            mat, {}, {}, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is True

    def test_csr_converted_to_csc(self, temp_h5_path):
        """CSR matrices should be converted to CSC internally."""
        barcode_count = 5
        mat_csr = sp.random(barcode_count, 10, density=0.3, format="csr")
        features = [f"r{i}" for i in range(10)]
        barcodes = [f"AAACATACAAACAG-{i}" for i in range(barcode_count)]

        result = create_hdf5(
            mat_csr, {}, {}, temp_h5_path,
            feature_names=features, barcode_names=barcodes,
        )
        assert result["success"] is True

        import h5py
        with h5py.File(temp_h5_path, "r") as f:
            mg = f["matrix"]
            # Should be stored as CSC (indices/indptr format)
            assert "indices" in mg
            assert "indptr" in mg
            assert "data" in mg


class TestBPCellsPath:
    """BPCells support is not yet implemented; verify it raises appropriately."""

    def test_bpcells_raises_not_implemented(self, temp_h5_path):
        """Calling with a type named IterableMatrix should raise NotImplementedError."""
        # Create a mock object that looks like BPCells IterableMatrix
        class MockIterableMatrix:
            pass

        mock_mat = MockIterableMatrix()
        mock_mat.shape = (10, 5)

        features = [f"r{i}" for i in range(10)]
        barcodes = [f"AAACATACAAACAG-{i}" for i in range(5)]

        with pytest.raises(NotImplementedError):
            create_hdf5(
                mock_mat, {}, {}, temp_h5_path,
                feature_names=features, barcode_names=barcodes,
            )
