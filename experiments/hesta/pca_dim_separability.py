import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")

from paths import FIGS
from experiments.hesta.common import RAW_H5AD, N_HVG, CTS, CCOL, celltype_of
from figures.style import apply_style; apply_style()
OUT_CSV = Path(__file__).resolve().parent / "pca_dim_separability.csv"
OUT_FIG = FIGS / "fig4" / "fig4_dim_separability.pdf"
OUT_SI = FIGS / "SI" / "SI_dim_recall.pdf"
K, SEEDS, NMAX = 15, (0, 1, 2), 30000


def pca30(organ):
    a = ad.read_h5ad(RAW_H5AD[organ]); a.var_names_make_unique()
    a.X = a.layers["counts"].copy()
    ct = celltype_of(organ, a.obs["substructure"].astype(str)).to_numpy()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG)
    ah = a[:, a.var.highly_variable].copy(); sc.pp.scale(ah, max_value=10)
    sc.tl.pca(ah, n_comps=30, random_state=0)
    return np.asarray(ah.obsm["X_pca"], np.float64), ct, ah.uns["pca"]["variance_ratio"]


def main(dims, replot):
    if replot:
        plot(pd.read_csv(OUT_CSV), dims); return
    rows = []
    for organ in ("heart", "liver"):
        Z, ct, vr = pca30(organ)
        if len(ct) > NMAX:
            keep, _ = train_test_split(np.arange(len(ct)), train_size=NMAX, stratify=ct, random_state=0)
            Z, ct = Z[keep], ct[keep]
        types = CTS[organ]
        base = pd.Series(ct).value_counts(normalize=True).max()
        for d in dims:
            for s in SEEDS:
                pred = cross_val_predict(KNeighborsClassifier(K), Z[:, :d], ct, cv=StratifiedKFold(5, shuffle=True, random_state=s))
                r = dict(organ=organ, ncomp=d, seed=s, acc=float(np.mean(pred == ct)), baseline=float(base), cum_var=float(vr[:d].sum()))
                r.update({f"recall:{t}": float(np.mean(pred[ct == t] == t)) for t in types})
                rows.append(r)
            m = pd.DataFrame([x for x in rows if x["organ"] == organ and x["ncomp"] == d])
            print(f"[{organ}] PCA-{d:<2d} 准确率 {m.acc.mean():.3f}±{m.acc.std():.3f}  累计方差 {vr[:d].sum():.3f}  召回 " +
                  " ".join(f"{t[:10]} {m[f'recall:{t}'].mean():.2f}" for t in types), flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT_CSV, index=False); print(f"[saved] {OUT_CSV}")
    plot(df, dims)


def plot(df, dims):
    OUT_SI.parent.mkdir(exist_ok=True)
    fa, a0 = plt.subplots(figsize=(5, 4.2)); fr, ar = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = [a0, *ar]; fa.patch.set_facecolor("white"); fr.patch.set_facecolor("white")
    for organ, colr in (("heart", "#e34948"), ("liver", "#3987e5")):
        g = df[df.organ == organ].groupby("ncomp")
        ax[0].errorbar(g.acc.mean().index, g.acc.mean(), yerr=g.acc.std(), color=colr, marker="o", ms=4, lw=1.8, capsize=2, label=organ)
        ax[0].axhline(df[df.organ == organ].baseline.iloc[0], color=colr, ls=":", lw=1)
        for j, organ_ax in ((1, "heart"), (2, "liver")):
            if organ != organ_ax: continue
            for t in CTS[organ]:
                ax[j].plot(g[f"recall:{t}"].mean().index, g[f"recall:{t}"].mean(), marker="o", ms=3, lw=1.6, color=CCOL[organ][t], label=t)
    ax[0].set_title("kNN accuracy (dotted = majority class)", fontsize=10); ax[0].set_ylabel("5-fold accuracy")
    ax[1].set_title("heart recall per cell type", fontsize=10); ax[2].set_title("liver recall per cell type", fontsize=10)
    for a in ax:
        a.set_xlabel("PCA dimensions"); a.set_xticks(dims); a.set_ylim(0, 1)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.legend(fontsize=7, frameon=False, loc="lower right")
    fa.tight_layout(); fa.savefig(OUT_FIG, bbox_inches="tight"); plt.close(fa); print(f"[saved] {OUT_FIG}")
    fr.tight_layout(); fr.savefig(OUT_SI, bbox_inches="tight"); plt.close(fr); print(f"[saved] {OUT_SI}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30])
    ap.add_argument("--replot", action="store_true")
    a = ap.parse_args(); main(a.dims, a.replot)
