"""
Tests for loupepy.validate — validation functions.

Corresponds to loupeR tests/testthat/test-validate.R.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from loupepy.validate import (
    validate_barcodes,
    validate_clusters,
    validate_count_mat,
    validate_projections,
)


# ---------------------------------------------------------------------------
# validate_count_mat
# ---------------------------------------------------------------------------

class TestValidateCountMat:
    """对应原R: test_that("validate count matrix", ...)"""

    def test_wrong_type_rejected(self):
        resp = validate_count_mat("not_a_valid_matrix")
        assert resp["success"] is False
        assert "dgCMatrix" in resp["msg"] or "sparse" in resp["msg"].lower()

    def test_missing_feature_names(self):
        mat = sp.random(10, 10, density=0.3, format="csc")
        barcodes = ["col" + str(i) for i in range(10)]
        resp = validate_count_mat(mat, barcode_names=barcodes)
        assert resp["success"] is False
        assert "feature" in resp["msg"].lower()

    def test_missing_barcode_names(self):
        mat = sp.random(10, 10, density=0.3, format="csc")
        features = ["row" + str(i) for i in range(10)]
        resp = validate_count_mat(mat, feature_names=features)
        assert resp["success"] is False
        assert "barcode" in resp["msg"].lower()

    def test_nan_values_rejected(self):
        mat = sp.random(10, 10, density=0.3, format="csc")
        mat.data = mat.data.astype(np.float64)
        mat.data[0] = np.nan
        features = [f"gene_{i}" for i in range(10)]
        barcodes = ["AAACATACAAACAG-1"] * 10
        barcodes = [f"AAACATACAAACAG-{i}" for i in range(10)]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False
        assert "NaN" in resp["msg"]

    def test_infinite_values_rejected(self):
        mat = sp.random(10, 10, density=0.3, format="csc")
        mat.data = mat.data.astype(np.float64)
        mat.data[0] = np.inf
        features = [f"gene_{i}" for i in range(10)]
        barcodes = ["AAACATACAAACAG-1"] * 10
        barcodes = [f"AAACATACAAACAG-{i}" for i in range(10)]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False
        assert "infinite" in resp["msg"].lower()

    def test_bad_barcodes_rejected(self):
        mat = sp.random(10, 10, density=0.3, format="csc")
        features = [f"gene_{i}" for i in range(10)]
        bad_barcodes = ["not-a-barcode"] * 10

        resp = validate_count_mat(mat, feature_names=features, barcode_names=bad_barcodes)
        assert resp["success"] is False
        assert "There is an issue with the formatting of your barcodes" in resp["msg"]

    def test_non_unique_barcodes_rejected(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AAACATACAAACAG-1", "AAACATACAAACAG-1"]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False
        assert "unique" in resp["msg"]

    def test_empty_barcode_rejected(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", ""]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False
        assert "empty string" in resp["msg"]

    def test_empty_feature_name_rejected(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = ["feat-1", "feat-2", ""]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False

    def test_valid_matrix_accepted(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        mat.data = np.abs(mat.data).astype(np.float64)
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is True

    def test_prefix_barcodes_rejected(self):
        """R test: barcodes with dash-prefix are invalid (only _ or : allowed)."""
        barcodes = ["prefix-AAACATACAAACAG-1", "prefix-AGACATACAAACAG-1", "prefix-ACACATACAAACAG-1"]
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes)
        assert resp["success"] is False

    def test_feature_ids_good(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]
        feature_ids = ["one", "two", "three"]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes, feature_ids=feature_ids)
        assert resp["success"] is True

    def test_feature_ids_wrong_size(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]
        feature_ids = ["one", "two"]  # too short

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes, feature_ids=feature_ids)
        assert resp["success"] is False

    def test_feature_ids_not_unique(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]
        feature_ids = ["one", "one", "one"]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes, feature_ids=feature_ids)
        assert resp["success"] is False

    def test_feature_ids_empty_string(self):
        mat = sp.random(3, 3, density=0.5, format="csc")
        features = [f"gene_{i}" for i in range(3)]
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1", "ACACATACAAACAG-1"]
        feature_ids = ["one", "two", ""]

        resp = validate_count_mat(mat, feature_names=features, barcode_names=barcodes, feature_ids=feature_ids)
        assert resp["success"] is False


# ---------------------------------------------------------------------------
# validate_clusters
# ---------------------------------------------------------------------------

class TestValidateClusters:
    """对应原R: test_that("validate clusters", ...)"""

    def test_wrong_type_rejected(self):
        resp = validate_clusters("not_a_dict", 3)
        assert resp["success"] is False
        assert "dict" in resp["msg"].lower()

    def test_empty_clusters_rejected(self):
        resp = validate_clusters({}, 3)
        assert resp["success"] is False
        assert "at least one" in resp["msg"]

    def test_must_supply_names(self):
        # dict keys ARE names in Python; can't have unnamed keys
        # so this test verifies keys are meaningful
        clusters = {"": np.array(["one", "two", "three"])}
        resp = validate_clusters(clusters, 3)
        assert resp["success"] is False
        assert "empty string" in resp["msg"]

    def test_wrong_barcode_count(self):
        clusters = {"f1": np.array(["one", "two", "three"])}
        resp = validate_clusters(clusters, 42)
        assert resp["success"] is False
        assert "same length" in resp["msg"]

    def test_too_many_groupings(self):
        clusters = {"f1": np.arange(32769)}
        resp = validate_clusters(clusters, 32769)
        assert resp["success"] is False
        assert "more than" in resp["msg"]

    def test_empty_grouping(self):
        clusters = {"f1": np.array([], dtype=str)}
        resp = validate_clusters(clusters, 0)
        assert resp["success"] is False
        assert "at least one grouping" in resp["msg"]

    def test_valid_clusters(self):
        clusters = {"f1": np.array(["one", "two", "three"])}
        resp = validate_clusters(clusters, 3)
        assert resp["success"] is True


# ---------------------------------------------------------------------------
# validate_projections
# ---------------------------------------------------------------------------

class TestValidateProjections:
    """对应原R: test_that("validate projections", ...)"""

    def test_wrong_type_rejected(self):
        resp = validate_projections("not_a_dict", 3)
        assert resp["success"] is False
        assert "dict" in resp["msg"].lower()

    def test_empty_projections_rejected(self):
        resp = validate_projections({}, 3)
        assert resp["success"] is False
        assert "at least one" in resp["msg"]

    def test_not_matrix_rejected(self):
        resp = validate_projections({"p1": np.array([1, 2, 3])}, 3)
        assert resp["success"] is False
        assert "matrices" in resp["msg"]

    def test_empty_name_rejected(self):
        proj = np.random.randn(3, 2)
        resp = validate_projections({"": proj}, 3)
        assert resp["success"] is False
        assert "empty string" in resp["msg"]

    def test_wrong_dimensions(self):
        proj = np.random.randn(2, 3)
        resp = validate_projections({"p1": proj}, 3)
        assert resp["success"] is False
        assert "dimensions" in resp["msg"]

    def test_nan_rejected(self):
        proj = np.random.randn(3, 2)
        proj[0, 0] = np.nan
        resp = validate_projections({"p1": proj}, 3)
        assert resp["success"] is False
        assert "NaN" in resp["msg"]

    def test_inf_rejected(self):
        proj = np.random.randn(3, 2)
        proj[0, 0] = np.inf
        resp = validate_projections({"p1": proj}, 3)
        assert resp["success"] is False
        assert "infinite" in resp["msg"].lower()

    def test_valid_projections(self):
        proj = np.random.randn(3, 2).astype(np.float64)
        resp = validate_projections({"p1": proj}, 3)
        assert resp["success"] is True


# ---------------------------------------------------------------------------
# validate_barcodes
# ---------------------------------------------------------------------------

class TestValidateBarcodes:
    """对应原R: test_that("validate_barcodes checks barcodes for proper formatting", ...)"""

    # --- Standard GEM barcodes ---
    def test_standard_barcode(self):
        assert validate_barcodes("AAACATACAAACAG")["success"] is True

    def test_barcode_with_lane(self):
        assert validate_barcodes("AAACATACAAACAG-1")["success"] is True

    # --- Prefixes (_ and : are valid, - is not) ---
    def test_underscore_prefix(self):
        assert validate_barcodes("prefix_AAACATACAAACAG")["success"] is True

    def test_colon_prefix(self):
        assert validate_barcodes("prefix:AAACATACAAACAG")["success"] is True

    def test_dash_prefix_invalid(self):
        assert validate_barcodes("prefix-AAACATACAAACAG")["success"] is False

    def test_underscore_prefix_with_lane(self):
        assert validate_barcodes("prefix_AAACATACAAACAG-1")["success"] is True

    def test_colon_prefix_with_lane(self):
        assert validate_barcodes("prefix:AAACATACAAACAG-1")["success"] is True

    def test_dash_prefix_with_lane_invalid(self):
        assert validate_barcodes("prefix-AAACATACAAACAG-1")["success"] is False

    # --- Multi-segment prefixes/suffixes ---
    def test_multi_underscore_prefix(self):
        assert validate_barcodes("pre_fix_AAACATACAAACAG")["success"] is True

    def test_multi_colon_prefix(self):
        assert validate_barcodes("pre_fix:AAACATACAAACAG")["success"] is True

    # --- Other cases from R tests ---
    def test_leading_underscore(self):
        assert validate_barcodes("_AAACCTGAGAAACG")["success"] is True

    def test_trailing_underscore(self):
        assert validate_barcodes("AAACCTGAGAAACG_")["success"] is True

    def test_both_underscore(self):
        assert validate_barcodes("_AAACCTGAGAAACG_")["success"] is True

    def test_leading_colon(self):
        assert validate_barcodes(":AAACCTGAGAAACG")["success"] is True

    def test_trailing_colon(self):
        assert validate_barcodes("AAACCTGAGAAACG:")["success"] is True

    def test_both_colon(self):
        assert validate_barcodes(":AAACCTGAGAAACG:")["success"] is True

    def test_complex_mix(self):
        assert validate_barcodes("abc-:AAACCTGAGAAACG:-def")["success"] is True

    # --- Invalid cases ---
    def test_no_delimiter_prefix_invalid(self):
        assert validate_barcodes("abcAAACATACAAACAGxyz")["success"] is False

    def test_too_short_invalid(self):
        assert validate_barcodes("AAACATACAAACA")["success"] is False

    def test_invalid_char_invalid(self):
        assert validate_barcodes("AAACATACAAACAD")["success"] is False

    def test_lowercase_invalid(self):
        assert validate_barcodes("aaacatacaaaacag")["success"] is False

    # --- Visium HD ---
    def test_visium_hd(self):
        assert validate_barcodes("s_008um_00425_00829")["success"] is True

    def test_visium_hd_zeros(self):
        assert validate_barcodes("s_000um_00000_00000")["success"] is True

    def test_visium_hd_with_lane(self):
        assert validate_barcodes("s_008um_00425_00829-1")["success"] is True

    def test_visium_hd_prefix_suffix(self):
        assert validate_barcodes("_s_008um_00425_00829-1")["success"] is True
        assert validate_barcodes("s_008um_00425_00829-2_")["success"] is True
        assert validate_barcodes(":s_008um_00425_00829-004")["success"] is True

    def test_visium_hd_invalid(self):
        assert validate_barcodes("s_01um_00425_00829")["success"] is False  # 2-digit um
        assert validate_barcodes("s_008um_0425_00829")["success"] is False   # 4-digit coord
        assert validate_barcodes("s_008um_00425_00829-")["success"] is False  # trailing dash

    # --- Xenium cell IDs ---
    def test_xenium_cell_id(self):
        assert validate_barcodes("ffkpbaba-1")["success"] is True

    def test_xenium_short(self):
        assert validate_barcodes("a-1")["success"] is True

    def test_xenium_with_prefix(self):
        assert validate_barcodes("_ffkpbaba-1")["success"] is True

    def test_xenium_invalid(self):
        assert validate_barcodes("ffkpbabq-10000")["success"] is False  # 'q' not in a-p

    # --- Loupe cell IDs ---
    def test_loupe_cell_id(self):
        assert validate_barcodes("cellid_000000001")["success"] is True

    def test_loupe_cell_id_with_lane(self):
        assert validate_barcodes("cellid_000000001-1")["success"] is True

    def test_loupe_cell_id_with_prefix(self):
        assert validate_barcodes("_cellid_000000001")["success"] is True

    def test_vector_input(self):
        """Test that a list of barcodes works."""
        barcodes = ["AAACATACAAACAG-1", "AGACATACAAACAG-1"]
        assert validate_barcodes(barcodes)["success"] is True

    def test_vector_with_invalid(self):
        barcodes = ["AAACATACAAACAG-1", "invalid"]
        assert validate_barcodes(barcodes)["success"] is False
