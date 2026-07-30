import scanpy as sc
import loupepy

data_file = "./pbmc3k_data.h5ad"
output_name = "pbmc3k_biomni"

# data_file = "pbmc3k_processed.h5ad" # adata=sc.datasets.pbmc3k_processed()
# output_name = "pbmc3k"
adata = sc.read_h5ad(data_file)
# adata=sc.datasets.pbmc3k_processed()
loupepy.create_loupe_from_anndata(
    adata,                          # AnnData object (required)
    executable_path="./louper-linux-x64",  
    output_dir="./",                # output directory
    output_name=output_name,               # output filename stem (default "converted")
)
