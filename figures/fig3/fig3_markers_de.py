import sys, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, anndata as ad, scipy.sparse as sp
from paths import EMT_H5AD

_HERE = Path(__file__).resolve().parent
MARK_CSV = _HERE / "de_markers_4state.csv"
CL2STATE = {"3": "E", "1": "I1", "2": "I2", "0": "M"}
ORDER = ["E", "I1", "I2", "M"]
TOPN = 15


def main():
    A = ad.read_h5ad(str(EMT_H5AD))
    hvg = set(map(str, A.var_names))
    R = A.raw.to_adata()
    C = R.X.tocsr() if sp.issparse(R.X) else sp.csr_matrix(R.X)
    tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    L = C.multiply((1e4 / tot)[:, None]).tocsr(); L.data = np.log1p(L.data)
    F = ad.AnnData(X=L, obs=A.obs.copy()); F.var_names = R.var_names.astype(str)
    cl = F.obs["seurat_clusters"].astype(str).values
    import pandas as pd
    F.obs["state4"] = pd.Categorical([CL2STATE[c] for c in cl])
    print(f"[markers] 全基因 log-norm shape={F.shape}(counts 来自 adata.raw) | 3000 HVG 全在其中={len(hvg & set(F.var_names))==3000} | VIM 在全基因={'VIM' in set(F.var_names)}")

    import scanpy as sc
    sc.tl.rank_genes_groups(F, "state4", groups=ORDER, method="wilcoxon", use_raw=False)
    rg = F.uns["rank_genes_groups"]; names = rg["names"]; lfc = rg["logfoldchanges"]

    rows = []
    vim_report = {}
    for st in ORDER:
        col_names = np.array([r[st] for r in names])
        col_lfc = np.array([r[st] for r in lfc])
        up = [(g, f) for g, f in zip(col_names, col_lfc) if f > 0]
        for rk, (g, f) in enumerate(up[:TOPN], 1):
            rows.append([st, rk, g, f])
        if "VIM" in col_names:
            vi = int(np.where(col_names == "VIM")[0][0])
            vim_report[st] = (vi + 1, float(col_lfc[vi]))
            if col_names[vi] not in [r[2] for r in rows if r[0] == st]:
                rows.append([st, vi + 1, "VIM", float(col_lfc[vi])])

    with open(MARK_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["state", "rank", "gene", "logFC", "in_hvg3000"])
        for st in ORDER:
            for r in sorted([x for x in rows if x[0] == st], key=lambda x: x[1]):
                w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", r[2] in hvg])

    print(f"\n=== 纯 DE(wilcoxon, 全基因 {F.n_vars} log-norm)top{TOPN}；★=不在 3000 HVG ===")
    for st in ORDER:
        gs = [r[2] if r[2] in hvg else "★" + r[2] for r in rows if r[0] == st and r[1] <= TOPN]
        print(f"  {st}: {gs}")
    print("\n=== VIM 验证(纯 DE 下自然排名,越靠前=越是该态 marker)===")
    for st in ORDER:
        rk, f = vim_report.get(st, (None, None))
        tag = "  <- M/间质 marker" if st in ("M", "I2") and f and f > 0 else ""
        print(f"  {st}: VIM rank={rk}/{F.n_vars} logFC={f:+.2f}{tag}")
    print(f"\n存: {MARK_CSV}")


if __name__ == "__main__":
    main()
