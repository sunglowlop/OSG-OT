import sys, csv, argparse, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paths import EMT_H5AD, CKPT

OUT = Path(__file__).resolve().parent
AE_RUN = CKPT / "emt" / "ae3"
DATA_CSV = OUT / "fig3a_umap_data.csv"
LABELS = ["0d", "8h", "1d", "3d", "7d"]
PALETTE = ["#a3c7a7", "#d89d63", "#E69493", "#d4bf62", "#1B77DE"]
DELTA = 0.1


def plain_cosine(dX, Vi):
    n = np.linalg.norm(dX, axis=1) * np.linalg.norm(Vi)
    return np.divide(dX @ Vi, n, out=np.zeros(len(dX)), where=n > 0)


def velocity_graph_ae(A):
    vg = importlib.import_module("scvelo.tools.velocity_graph")
    G = vg.VelocityGraph(A, vkey="velocity", xkey="Ms")
    orig = vg.cosine_correlation
    G.V = G.V_raw.copy()
    vg.cosine_correlation = plain_cosine
    try:
        G.compute_cosines(n_jobs=1, show_progress_bar=False)
    finally:
        vg.cosine_correlation = orig
    A.uns["velocity_graph"], A.uns["velocity_graph_neg"] = G.graph, G.graph_neg
    A.obs["velocity_self_transition"] = G.self_prob
    A.uns["velocity_params"] = {"mode_neighbors": "distances", "n_recurse_neighbors": G.n_recurse_neighbors}
    return G


def embed(A):
    import scvelo as scv
    G = velocity_graph_ae(A)
    scv.tl.velocity_embedding(A, basis="umap")
    return np.asarray(A.obsm["velocity_umap"]).copy(), G


def load():
    import torch, anndata as ad
    torch.set_default_dtype(torch.float64)
    src = ad.read_h5ad(str(EMT_H5AD))
    ae = np.asarray(src.obsm["ae"], float); U = np.asarray(src.obsm["umap"], float); Time = src.obs["Time"].astype(str).values
    st = np.load(AE_RUN / "norm_stats.npz"); center, rng_safe = st["center"], st["rng_safe"]
    osg = torch.load(AE_RUN / "osg_net", map_location="cpu", weights_only=False).eval()
    dn = 2 * (np.log10(DELTA) - 0.5 * (osg.tmax + osg.tmin)) / (osg.tmax - osg.tmin)
    with torch.no_grad():
        x = torch.tensor(2.0 * (ae - center) / rng_safe)
        v = (osg(torch.cat([x, torch.full((len(x), 1), dn)], -1)) - x).numpy() / DELTA * rng_safe / 2.0
    return ae, v, U, Time


def make_adata(ae, v, U):
    import anndata as ad, scvelo as scv
    A = ad.AnnData(X=ae.copy()); A.layers["Ms"] = ae.copy(); A.layers["velocity"] = v.copy(); A.var["velocity_genes"] = True
    A.obsm["X_umap"] = U
    scv.pp.neighbors(A, n_neighbors=30, use_rep="X")
    return A


def plot(Time, U, V, title, name):
    import anndata as ad, scvelo as scv
    from figures.style import AXIS_LW
    A = ad.AnnData(X=np.zeros((len(U), 1))); A.obs["Time"] = Time
    A.obs["Time"] = A.obs["Time"].astype("category").cat.reorder_categories(LABELS); A.uns["Time_colors"] = PALETTE
    A.obsm["X_umap"] = U; A.obsm["velocity_umap"] = V
    hd = [Line2D([0], [0], marker="o", ls="none", markerfacecolor=PALETTE[i], markeredgecolor=PALETTE[i], markersize=7, label=LABELS[i]) for i in range(5)]
    ax = scv.pl.velocity_embedding_stream(
        A, basis="umap", color="Time", size=30, alpha=0.5, legend_loc="none", title=title,
        frameon=True, xlabel="UMAP1", ylabel="UMAP2", show=False, figsize=(6.4, 5.6), fontsize=10,
        density=1.2, linewidth=0.8, arrow_size=1.0)
    for c in ax.collections:
        lw = np.asarray(c.get_linewidths(), float)
        if np.isnan(lw).any(): c.set_linewidths(np.nan_to_num(lw, nan=0.0))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_visible(True); ax.spines[s].set_linewidth(AXIS_LW); ax.spines[s].set_color("black")
    ax.legend(handles=hd, loc="best", frameon=False, fontsize=9, labelspacing=0.5)
    plt.gcf().savefig(OUT / f"{name}.pdf", bbox_inches="tight", dpi=130)
    plt.close("all"); print(f"saved {name}.pdf", flush=True)


def compute():
    ae, v, U, Time = load()
    A = make_adata(ae, v, U)
    Vp, Gp = embed(A)
    with open(DATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["cell", "time", "umap1", "umap2", "vx", "vy"])
        for i in range(len(U)):
            w.writerow([i, Time[i]] + [f"{t:.6g}" for t in (U[i, 0], U[i, 1], Vp[i, 0], Vp[i, 1])])
    print(f"[fig3a] 存 {DATA_CSV.name}；每细胞转移对象数中位={int(np.median(np.diff((Gp.graph + Gp.graph_neg).tocsr().indptr)))}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute", action="store_true"); args = ap.parse_args()
    from figures.style import apply_style; apply_style()
    if args.recompute or not DATA_CSV.exists(): compute()
    else: print(f"[fig3a] 直接读 CSV {DATA_CSV.name}(不碰模型)", flush=True)
    rows = list(csv.DictReader(open(DATA_CSV, encoding="utf-8-sig")))
    plot(np.array([r["time"] for r in rows]), np.array([[float(r["umap1"]), float(r["umap2"])] for r in rows]),
         np.array([[float(r["vx"]), float(r["vy"])] for r in rows]), "(a) velocity field", "fig3a")


if __name__ == "__main__":
    main()
