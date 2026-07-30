# loupepy

Convert AnnData single-cell objects to 10x Genomics Loupe files for visualization in [Loupe Browser](https://www.10xgenomics.com/products/loupe-browser).

<p align="center">
  <b>AnnData (.h5ad) → .cloupe</b>
</p>

## Installation
Install via uv
```bash
git clone https://github.com/RyanYip-Kat/LoupePy.git
cd LoupePy
uv venv --python 3.12
uv sync
```

Louper Configure

**executable_path** setup
[louper-linux-x64](https://github.com/10XGenomics/loupeR/releases/download/v1.1.5/louper-linux-x64)

**Requirements:** Python ≥ 3.9, and the `louper` platform binary from 10x Genomics (see [Setup](#setup)).

Dependencies are installed automatically: `anndata`, `scanpy`, `h5py`, `scipy`, `numpy`, `pandas`.

## Quick Start

```python
import scanpy as sc
import loupepy

# Load your single-cell data
adata = sc.read_h5ad("pbmc3k.h5ad")

# One-line conversion
loupepy.create_loupe_from_anndata(adata, output_name="pbmc3k")
# → pbmc3k.cloupe
```

Open the `.cloupe` file in [Loupe Browser](https://www.10xgenomics.com/products/loupe-browser) to interactively explore clusters, gene expression, and projections.

## Example Usage
```bash
uv run python convert.py
```

## Setup

The `louper` executable performs the final conversion from an intermediate HDF5 file to `.cloupe`. It is a platform-specific binary provided by 10x Genomics.

### Option 1: auto-install (recommended)

```python
import os
os.environ["AUTO_ACCEPT_EULA"] = "true"    # skip interactive license prompt
os.environ["GITHUB_TOKEN"] = "ghp_xxxx"     # GitHub token for download

import loupepy
loupepy.setup()  # downloads louper, accepts 10x EULA
```

### Option 2: use an existing binary

```python
loupepy.create_loupe_from_anndata(
    adata,
    executable_path="/path/to/louper",
    output_name="my_data",
)
```

### Option 3: skip checks (CI / development)

```python
os.environ["LOUPEPY_SKIP_SETUP"] = "true"
```

Skips EULA and executable checks. The intermediate HDF5 file is still produced, but the final `.cloupe` conversion step requires a valid `louper` binary.

### Environment variables

| Variable | Effect |
|----------|--------|
| `LOUPEPY_SKIP_SETUP` | Bypass EULA + executable checks (`true`/`1`/`yes`) |
| `AUTO_ACCEPT_EULA` | Accept 10x EULA non-interactively |
| `GITHUB_TOKEN` / `GITHUB_PAT` | GitHub auth for louper binary download |
| `LOUPER_USER_DATA_DIR` | Custom directory for louper binary & EULA lock file |

## API Reference

### High-level API

```python
loupepy.create_loupe_from_anndata(
    adata,                    # AnnData object (required)
    output_dir=None,          # output directory
    output_name=None,         # output filename stem (default "converted")
    metadata_cols=None,       # whitelist of .obs columns to include as clusters
    dedup_clusters=False,     # remove numerically duplicate clusters
    feature_ids=None,         # array of Ensembl IDs for the count matrix
    executable_path=None,     # path to louper binary
    force=False,              # overwrite existing .cloupe file
)
```

Automatically extracts the count matrix from `.X` (or `.raw` / `.layers`), clusters from categorical columns in `.obs`, and 2D projections from `.obsm`, then generates a `.cloupe` file. This is the recommended function for most use cases.

### Low-level API

```python
loupepy.create_loupe(
    count_mat,                # scipy sparse matrix, shape (n_barcodes, n_features)
    clusters={},              # dict of name → 1D array of cluster assignments
    projections={},           # dict of name → (n_barcodes, 2) ndarray
    output_dir=None,
    output_name=None,
    feature_ids=None,
    feature_names=None,       # list of feature names (required for sparse matrices)
    barcode_names=None,       # list of barcode names (required for sparse matrices)
    executable_path=None,
    force=False,
)
```

Full control over every component. Use when you need to hand-pick clusters and projections, or work with raw matrices outside of AnnData.

### Utility functions

```python
loupepy.select_assay(adata)            # Pick best matrix: .X > .raw.X > .layers
loupepy.select_clusters(adata)         # Extract clusters from .obs categorical columns
loupepy.select_projections(adata)      # Extract 2D embeddings from .obsm
loupepy.counts_matrix_from_anndata(adata)  # Extract count matrix
loupepy.read_feature_ids_from_tsv(path)     # Read 10x features.tsv.gz
loupepy.create_hdf5(...)               # Write intermediate HDF5 file (no louper needed)
```

### Validation

```python
loupepy.validate_count_mat(mat, ...)   # Validate sparse matrix
loupepy.validate_barcodes(barcodes)    # Check 10x barcode formatting
loupepy.validate_clusters(clusters, n) # Validate cluster assignments
loupepy.validate_projections(projs, n) # Validate projection matrices
```

### Debugging

```python
loupepy.create_bugreport_from_anndata(adata)  # Print diagnostics for support
loupepy.create_bugreport(mat, clusters, ...)  # Raw-data diagnostics
```

## Pipeline

```
AnnData (.h5ad)
  │
  ├─ select_assay()         → scipy sparse CSC matrix
  ├─ select_clusters()      → dict of cluster assignments
  ├─ select_projections()   → dict of 2D embeddings
  │
  ├─ validate_count_mat()
  ├─ validate_clusters()
  ├─ validate_projections()
  │
  ├─ create_hdf5()          → temporary HDF5 interchange file
  └─ louper binary          → .cloupe file
```

## Barcode Formats

Barcodes must follow 10x Genomics conventions. Valid formats include:

```
AAACCCAAGAAATTGC             # standard 10x GEM barcode
AAACCCAAGAAATTGC-1           # with GEM well suffix
prefix_AAACCCAAGAAATTGC      # underscore-delimited prefix
prefix:AAACCCAAGAAATTGC      # colon-delimited prefix
s_008um_00425_00829          # Visium HD
ffkpbaba-1                   # Xenium cell ID
cellid_000000001             # Loupe cell barcode
```

Prefixes and suffixes must use `_` or `:` as delimiters (not `-`).

## Compatibility

| loupepy | Loupe Browser |
|---------|--------------|
| v0.1.x  | ≥ 7.0 |

## License

The louper executable is subject to the [10x End User Software License](https://10xgen.com/EULA).
