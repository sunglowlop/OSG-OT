import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.io as sio
import anndata
from paths import EMT_H5AD, EMT_MAT

adata = anndata.read_h5ad(str(EMT_H5AD))
print(f"adata: {adata.shape}（{adata.n_obs} 细胞 × {adata.n_vars} 高变基因）")

ae_coords = adata.obsm["ae"]
time_labels = adata.obs["Time"].values.astype(object)
pseudotime = adata.obs["Pseudotime"].values
X_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
clusters = adata.obs["seurat_clusters"].values.astype(int)

var_names = adata.var_names.values.astype(object)
var_metadata = adata.var[["highly_variable_rank", "means", "variances", "variances_norm"]]
var_meta_cols = list(var_metadata.columns)
var_meta_data = var_metadata.values

pca_coords = adata.obsm["pca"]
umap_coords = adata.obsm["umap"]
umap_pseudo = adata.obsm["umap_pseudo"]

s_score = adata.obs["S.Score"].values
g2m_score = adata.obs["G2M.Score"].values
phase = adata.obs["Phase"].values.astype(object)
treatment = adata.obs["Treatment"].values.astype(object)
sample = adata.obs["Sample"].values.astype(object)

mat_data = {
    "ae": ae_coords, "time": time_labels, "pseudotime": pseudotime, "X": X_dense, "clusters": clusters,
    "var_names": var_names, "var_meta": var_meta_data, "var_meta_cols": np.array(var_meta_cols, dtype=object),
    "pca": pca_coords, "umap": umap_coords, "umap_pseudo": umap_pseudo,
    "s_score": s_score, "g2m_score": g2m_score, "phase": phase,
    "treatment": treatment, "sample": sample,
}
EMT_MAT.parent.mkdir(parents=True, exist_ok=True)
sio.savemat(str(EMT_MAT), mat_data, do_compression=True)
print(f"已写入 {EMT_MAT}：X {X_dense.shape}, ae {ae_coords.shape}, var_names {var_names.shape}")
