import sys, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, anndata as ad
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from figures.style import apply_style, thin_spines, thin_cbar
from figures import figsave
from paths import EMT_H5AD, CKPT
apply_style()
torch.set_default_dtype(torch.float64)

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
RUN = CKPT / "emt" / "ae3"
DATA_CSV = _HERE / "fig3bcd_growth_data.csv"
LABELS = ["0d", "8h", "1d", "3d", "7d"]
TABS = {"0d": 0.0, "8h": 8/24, "1d": 1.0, "3d": 3.0, "7d": 7.0}
T_TOTAL = 7.0
CL2STATE = {"3": "E", "1": "I1", "2": "I2", "0": "M"}
STATE_ORDER = ["E", "I1", "I2", "M"]
G_DIV = ["#5271AE", "#70ACDE", "#F5CC7D", "#FFA660", "#D85B59"]
TIME_PAL = ["#BE9DC7", "#AC9EB8", "#99799E", "#826364", "#531656"]
STATE_PAL = ["#DBA3B4", "#ACD1BE", "#D3B0DE", "#A7B8DB"]
G_CMAP = LinearSegmentedColormap.from_list("g_div", G_DIV)


@torch.no_grad()
def compute():
    A = ad.read_h5ad(str(EMT_H5AD))
    umap = np.asarray(A.obsm["umap"], float)
    ae = np.asarray(A.obsm["ae"], float)
    Time = A.obs["Time"].astype(str).values
    cl = A.obs["seurat_clusters"].astype(str).values
    st = np.load(RUN / "norm_stats.npz")
    gnet = torch.load(RUN / "g_net", map_location="cpu", weights_only=False).eval()
    Xn = 2.0 * (ae - st["center"]) / st["rng_safe"]
    g = np.full(len(Time), np.nan)
    for lab in LABELS:
        idx = np.where(Time == lab)[0]
        if len(idx) == 0:
            continue
        tn = float(2 * TABS[lab] / T_TOTAL - 1)
        g[idx] = gnet(torch.tensor(Xn[idx]), tn).numpy()
    state = np.array([CL2STATE.get(c, "?") for c in cl])
    with open(DATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["cell", "Time", "state", "umap1", "umap2", "g"])
        for i in range(len(g)):
            w.writerow([i, Time[i], state[i], f"{umap[i,0]:.6g}", f"{umap[i,1]:.6g}", f"{g[i]:.6g}"])
    print(f"[fig3bcd] g 数据已存 {DATA_CSV.name}(源模型 {RUN.name},未训练)", flush=True)
    return umap, Time, state, g


def read_csv():
    rows = list(csv.reader(open(DATA_CSV, encoding="utf-8-sig")))[1:]
    umap = np.array([[float(r[3]), float(r[4])] for r in rows])
    Time = np.array([r[1] for r in rows]); state = np.array([r[2] for r in rows])
    g = np.array([float(r[5]) for r in rows])
    return umap, Time, state, g


def panel_b(umap, g, ax):
    vmax = np.nanpercentile(np.abs(g), 98)
    ax.scatter(umap[:, 0], umap[:, 1], c=g, cmap=G_CMAP, s=7, vmin=-vmax, vmax=vmax,
               linewidths=0, alpha=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("UMAP1", fontsize=10); ax.set_ylabel("UMAP2", fontsize=10)
    ax.set_title("(b) growth rate g", fontsize=11)
    return vmax


def iqr_violin(ax, cats, order, values, palette, width=0.8):
    from scipy.stats import gaussian_kde
    cats = np.asarray(cats); values = np.asarray(values, float)
    for i, gname in enumerate(order):
        vals = values[cats == gname]; vals = vals[np.isfinite(vals)]
        if len(vals) < 2:
            continue
        kde = gaussian_kde(vals)
        bw = kde.factor * vals.std()
        ys = np.linspace(vals.min() - 2 * bw, vals.max() + 2 * bw, 256)
        dr = kde(ys); scale = (width / 2) / dr.max(); dens = dr * scale
        col = palette[i]
        ax.plot(np.r_[i - dens, (i + dens)[::-1], i - dens[0]], np.r_[ys, ys[::-1], ys[0]],
                color="0.55", lw=0.6, zorder=2)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        msk = (ys >= q1) & (ys <= q3)
        ax.fill_betweenx(ys[msk], i - dens[msk], i + dens[msk], color=col, alpha=0.9, linewidth=0, zorder=1)
        dm = float(kde([med])[0]) * scale
        ax.plot([i - dm, i + dm], [med, med], color="0.2", lw=1.0, zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)


def panel_violin(ax, cats, order, values, palette, title, xlabel, ylim=None, mode="seaborn"):
    if mode == "iqr":
        iqr_violin(ax, cats, order, values, palette)
    else:
        sns.violinplot(x=cats, y=values, order=order, hue=cats, hue_order=order,
                       palette=palette, legend=False, inner="quartile", cut=2,
                       linewidth=0.9, density_norm="width", ax=ax)
    ax.axhline(0, color="0.5", ls=":", lw=0.8)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, fontsize=10); ax.set_ylabel("learned g", fontsize=10)
    ax.set_title(title, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if DATA_CSV.exists() and not args.recompute:
        umap, Time, state, g = read_csv()
        print(f"[fig3bcd] 直接读 CSV {DATA_CSV.name}(不碰模型)", flush=True)
    else:
        umap, Time, state, g = compute()

    YL = None
    print(f"[fig3bcd] g 全范围=[{g.min():.2f},{g.max():.2f}] → violin 不裁(全range)")

    figb, axb = plt.subplots(figsize=(5.6, 4.8)); figb.patch.set_facecolor("white")
    vmax = panel_b(umap, g, axb)
    sm = ScalarMappable(norm=Normalize(-vmax, vmax), cmap=G_CMAP); sm.set_array([])
    cax = figb.add_axes([0.88, 0.22, 0.025, 0.56])
    cb = figb.colorbar(sm, cax=cax); cb.set_label("growth rate g", fontsize=9); cb.ax.tick_params(labelsize=8); thin_cbar(cb)
    cb.outline.set_visible(False)
    axb.set_position([0.02, 0.08, 0.82, 0.84])
    figsave.save(figb, "fig3b", bbox_inches="tight"); plt.close(figb)

    figc, axc = plt.subplots(figsize=(5.2, 4.6)); figc.patch.set_facecolor("white")
    panel_violin(axc, Time, LABELS, g, TIME_PAL, "(c) g over time", "time", ylim=YL)
    figc.tight_layout(); figsave.save(figc, "fig3c", bbox_inches="tight"); plt.close(figc)

    figd, axd = plt.subplots(figsize=(4.8, 4.6)); figd.patch.set_facecolor("white")
    m = np.isin(state, STATE_ORDER)
    panel_violin(axd, state[m], STATE_ORDER, g[m], STATE_PAL, "(d) g over cell state", "cell state", ylim=YL)
    figd.tight_layout(); figsave.save(figd, "fig3d", bbox_inches="tight"); plt.close(figd)

    print("\n=== g by time ===")
    for lab in LABELS:
        gi = g[Time == lab]; print(f"  {lab}: n={len(gi):4d} mean={gi.mean():+.3f} >0={np.mean(gi>0)*100:3.0f}%")
    print("=== g by state ===")
    for s in STATE_ORDER:
        gi = g[state == s]; print(f"  {s}: n={len(gi):4d} mean={gi.mean():+.3f}")
    print("[fig3bcd] 存 fig3b/fig3c/fig3d .pdf", flush=True)


if __name__ == "__main__":
    main()
