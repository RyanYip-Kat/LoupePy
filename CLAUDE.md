# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`loupeR` is an R package (v1.1.5) by 10x Genomics that converts Seurat single-cell objects into `.cloupe` files for visualization in Loupe Browser. The package is inside the `loupeR/` subdirectory.

## Build, Test, and Lint

```bash
# Install dependencies
R -e 'install.packages(c("hdf5r", "Seurat", "testthat", "Matrix", "lintr", "cyclocomp"))'

# Run all tests (from the loupeR directory)
cd loupeR && R -e 'testthat::test_local()'

# Run a single test file
cd loupeR && R -e 'testthat::test_file("tests/testthat/test-validate.R")'

# Lint the package
cd loupeR && R -e 'lintr::lint_dir()'

# Build and check the package
cd loupeR && R CMD build . && R CMD check loupeR_*.tar.gz

# Generate documentation (if roxygen comments changed)
cd loupeR && R -e 'roxygen2::roxygenize()'
```

## Architecture

### Conversion Pipeline

```
Seurat object
  → select_assay() + counts_matrix_from_assay()  →  dgCMatrix or IterableMatrix (BPCells)
  → select_clusters()                             →  list of factors
  → select_projections()                          →  list of (barcode × 2) matrices
  → validate_*()                                  →  correctness checks
  → create_hdf5()                                 →  HDF5 interchange file (temp)
  → louper_create_cloupe()                        →  invokes external `louper` binary
  → .cloupe file
```

### Key Source Files (`loupeR/R/`)

| File | Purpose |
|------|---------|
| `lib.R` | Public API: `create_loupe_from_seurat()` (high-level, takes Seurat object) and `create_loupe()` (low-level, takes raw matrices/clusters/projections) |
| `cmd.R` | Invokes the external `louper` platform-specific binary via `system2()` |
| `hdf5.R` | Writes the HDF5 interchange file. Supports both standard `dgCMatrix` and `BPCells::IterableMatrix` (for large datasets). Writes matrix data, clusters, projections, and metadata groups |
| `validate.R` | Validation functions for count matrices, barcodes (regex-based, supports 10x GEM, Visium HD, Xenium, and Loupe cell ID formats), clusters, and projections |
| `util.R` | Helpers: `select_assay()` (prioritizes active assay > RNA > rest), `select_clusters()`, `select_projections()`, `read_feature_ids_from_tsv()`, OS detection |
| `setup.R` | Downloads, installs, and verifies the platform-specific `louper` binary. Checks `GITHUB_PAT`/`GITHUB_TOKEN` for authenticated downloads. Supports user-customizable data dir via `LOUPER_USER_DATA_DIR` env var |
| `eula.R` | Interactive EULA acceptance. Can be bypassed with `AUTO_ACCEPT_EULA=true` env var |
| `err.R` | Error helper (`err()` returns `list(success=FALSE, msg=...)`; `SUCCESS` is the success constant). Also `create_bugreport()` and `create_bugreport_from_seurat()` for diagnostics |
| `zzz.R` | `.onLoad()` calls `needs_setup()` and warns if setup is incomplete |

### Error Handling Pattern

Functions return `list(success = TRUE/FALSE, msg = NULL/error_string)` rather than throwing exceptions. The top-level `create_loupe()` converts these to `stop()` calls with user-friendly messages that link to 10x support docs.

### External Binary

The `louper` executable is platform-specific (Linux/macOS/Windows), downloaded from GitHub Releases. Its MD5 checksum is verified after download. Tests use mock shell scripts (`mock_louper` / `mock_louper.bat`) that emulate the CLI interface without producing real output.

### Tests

Uses **testthat edition 3**. Test files:
- `test-validate.R` — exhaustive validation tests including barcode format regexes
- `test-hdf5.R` — HDF5 file structure verification (both dgCMatrix and BPCells paths)
- `test-lib.R` — end-to-end tests using mock louper executable
- `test-util.R` — assay/cluster/projection selection and deduplication logic

The `helper.R` file provides factory functions (`create_count_mat`, `create_dense_mat`, `create_dim_reduction`, `get_executable_path`) used across test files.

### CI

- `check.yml` — `R CMD check` on PRs targeting `main`, runs on macOS/Windows/Ubuntu with R release
- `lint-project.yaml` — `lintr::lint_dir()` on pushes to `main` and PRs. Lint config in `.lintr` sets 120-char line length, disables commented-code and object-usage linters, enables cyclocomp linter
