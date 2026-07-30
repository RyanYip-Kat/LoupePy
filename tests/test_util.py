"""
Tests for loupepy.util — utility and selection functions.

Corresponds to loupeR tests/testthat/test-util.R.
"""

import numpy as np
import pytest

from loupepy.util import (
    cluster_levels_word_like,
    clusters_identical,
    counts_matrix_from_anndata,
    deduplicate_clusters,
    get_system_os,
    get_user_data_dir,
    log_msg,
    read_feature_ids_from_tsv,
    select_assay,
    select_clusters,
    select_projections,
)


class TestSelectAssay:
    """对应原R: test_that("select_assay selects active assay", ...)"""

    def test_returns_assay_for_valid_adata(self, pbmc_adata):
        result = select_assay(pbmc_adata)
        assert result is not None
        assert "name" in result
        assert "matrix" in result
        assert "barcodes" in result
        assert "features" in result

    def test_matrix_is_non_empty(self, pbmc_adata):
        result = select_assay(pbmc_adata)
        mat = result["matrix"]
        assert mat.shape[0] > 0
        assert mat.shape[1] > 0

    def test_barcodes_match_obs_names(self, pbmc_adata):
        result = select_assay(pbmc_adata)
        assert result["barcodes"] == list(pbmc_adata.obs_names)

    def test_features_match_var_names(self, pbmc_adata):
        result = select_assay(pbmc_adata)
        assert result["features"] == list(pbmc_adata.var_names)


class TestCountsMatrixFromAnnData:
    """对应原R: test_that("counts_matrix_from_assay works on different assay version", ...)"""

    def test_default_returns_X(self, pbmc_adata):
        mat = counts_matrix_from_anndata(pbmc_adata)
        assert mat is not None
        assert mat.shape == pbmc_adata.X.shape

    def test_raw_returns_raw_X(self, pbmc_adata):
        mat = counts_matrix_from_anndata(pbmc_adata, assay_name="raw")
        assert mat is not None

    def test_invalid_assay_raises(self, pbmc_adata):
        with pytest.raises(KeyError):
            counts_matrix_from_anndata(pbmc_adata, assay_name="nonexistent")


class TestSelectClusters:
    """对应原R: test_that("select_clusters selects Idents", ...)"""

    def test_returns_dict(self, pbmc_adata):
        clusters = select_clusters(pbmc_adata)
        assert isinstance(clusters, dict)

    def test_finds_active_cluster(self, processed_adata):
        """Leiden clustering should produce a categorical in obs."""
        clusters = select_clusters(processed_adata)
        # After scanpy leiden, there should be a 'leiden' column
        assert len(clusters) > 0
        # active_cluster should be auto-detected
        if "active_cluster" in clusters:
            assert len(clusters["active_cluster"]) == processed_adata.n_obs

    def test_metadata_cols_filter(self, processed_adata):
        """metadata_cols whitelist should restrict output."""
        # First, ensure we have known columns
        all_clusters = select_clusters(processed_adata)
        if len(all_clusters) > 1:
            # Pick the first non-active-cluster key
            keys = [k for k in all_clusters if k != "active_cluster"]
            if keys:
                target = keys[0]
                filtered = select_clusters(processed_adata, metadata_cols=[target])
                assert target in filtered

    def test_dedup_reduces_count(self, processed_adata):
        """Dedup should not increase count."""
        all_clusters = select_clusters(processed_adata)
        deduped = select_clusters(processed_adata, dedup=True)
        assert len(deduped) <= len(all_clusters)


class TestSelectProjections:
    """对应原R: test_that("select_projections selects reductions", ...)"""

    def test_returns_dict(self, processed_adata):
        projs = select_projections(processed_adata)
        assert isinstance(projs, dict)

    def test_only_2d_projections(self, processed_adata):
        projs = select_projections(processed_adata)
        for name, arr in projs.items():
            assert arr.ndim == 2
            assert arr.shape[1] == 2

    def test_umap_is_2d(self, processed_adata):
        """After running scanpy UMAP, X_umap should be 2D."""
        if "X_umap" in processed_adata.obsm:
            projs = select_projections(processed_adata)
            assert "X_umap" in projs


class TestDeduplicateClusters:
    """对应原R: test_that("deduplicate_clusters removes duplicates", ...)"""

    def test_removes_duplicates(self):
        cell_types = np.array(["c1", "c3", "c2", "c2"])
        clusters = {"cell_types": cell_types, "clusters": cell_types}
        result = deduplicate_clusters(clusters)
        assert len(result) == 1

    def test_prefers_word_like(self):
        """Clusters with word-like (non-numeric) level names should be preferred."""
        cell_types = np.array(["c1", "c3", "c2", "c2"])
        numeric_cluster = np.array(["1", "3", "2", "2"])
        clusters = {"cell_types": cell_types, "numeric": numeric_cluster}
        result = deduplicate_clusters(clusters)
        assert len(result) == 1
        # Should prefer cell_types over numeric
        assert "cell_types" in result


class TestClustersIdentical:
    def test_identical(self):
        assert clusters_identical(
            np.array(["a", "b", "a"]),
            np.array(["x", "y", "x"]),
        ) is True

    def test_different(self):
        assert clusters_identical(
            np.array(["a", "b", "a"]),
            np.array(["a", "a", "a"]),
        ) is False

    def test_different_length(self):
        assert clusters_identical(
            np.array(["a", "b"]),
            np.array(["a", "b", "c"]),
        ) is False


class TestClusterLevelsWordLike:
    def test_word_like(self):
        assert cluster_levels_word_like(np.array(["B_cell", "T_cell", "NK"])) is True

    def test_numeric_levels(self):
        assert cluster_levels_word_like(np.array(["0", "1", "2"])) is False

    def test_mixed(self):
        assert cluster_levels_word_like(np.array(["0", "1", "unknown"])) is True


class TestReadFeatureIds:
    def test_basic(self, tmp_path):
        import gzip

        tsv_path = tmp_path / "features.tsv.gz"
        content = "ENSG000001\tgene1\tGene Expression\nENSG000002\tgene2\tGene Expression\n"
        with gzip.open(tsv_path, "wt") as f:
            f.write(content)

        ids = read_feature_ids_from_tsv(str(tsv_path))
        assert len(ids) == 2
        assert ids[0] == "ENSG000001"
        assert ids[1] == "ENSG000002"


class TestOSDetection:
    def test_returns_known_os(self):
        os_name = get_system_os()
        assert os_name in ("windows", "mac", "unix")

    def test_is_string(self):
        assert isinstance(get_system_os(), str)


class TestUserDataDir:
    def test_returns_path(self):
        path = get_user_data_dir()
        assert isinstance(path, str)
        assert len(path) > 0

    def test_env_override(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LOUPER_USER_DATA_DIR", str(tmp_path))
        path = get_user_data_dir()
        assert path == str(tmp_path)


class TestLogMsg:
    def test_no_crash(self, caplog):
        log_msg("test", "message")
        # May or may not log depending on logger level; just ensure no crash

    def test_empty_no_crash(self):
        log_msg()  # Should not crash
