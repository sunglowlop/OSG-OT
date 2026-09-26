import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['font.family'] = 'sans-serif'; matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import seaborn as sns; sns.set_style("white")
for _k in ("axes.linewidth", "xtick.major.width", "ytick.major.width"): matplotlib.rcParams[_k] = 0.25

from experiments.hesta.common import RAW_H5AD, SUB2MAJOR
import experiments.hesta.lowdim as ol
from experiments.hesta.marker_provenance import H_GROUPS
HERE = Path(__file__).resolve().parent
SHORT = {"Ventricular myocardium": "Ventricular", "Atrial myocardium": "Atrial", "Hepatoblasts": "Hepatoblasts", "Hepatocytes & Erythrocytes": "Hepatocytes\n& Erythrocytes"}
BLOCK = {("heart_ventricular", "A"): "early ventricular", ("heart_ventricular", "B"): "mature ventricular", ("heart_atrial", "A"): "early atrial", ("heart_atrial", "B"): "mature atrial",
         ("liver_hepatoblast", "A"): "early hepatoblast", ("liver_hepatoblast", "B"): "late hepatoblast", ("liver_hepatocyte", "A"): "early hepatocyte", ("liver_hepatocyte", "B"): "late hepatocyte"}
VMAX = 1.5
TITLE = {"heart_ventricular": "ventricular early vs late markers", "heart_atrial": "atrial early vs late markers",
         "liver_hepatoblast": "hepatoblast early vs late markers", "liver_hepatocyte": "hepatocyte early vs late markers"}


def draw(ax, d, nmax):
    cols = list(dict.fromkeys(d.column)); nc = len(cols); keys = list(dict.fromkeys(zip(d.block, d.gene)))
    P = d.pivot_table(index=["block", "gene"], columns="column", values=["mean_z", "frac_expr"]).loc[keys]
    xx, yy = np.meshgrid(range(nc), range(len(keys)))
    sc = ax.scatter(xx.ravel(), yy.ravel(), s=P["frac_expr"][cols].to_numpy().ravel() * 560 + 18, c=P["mean_z"][cols].to_numpy().ravel(),
                    cmap=matplotlib.colormaps["BrBG"], vmin=-VMAX, vmax=VMAX, edgecolors="none")
    ax.set_xticks(range(nc)); ax.set_xticklabels(cols, fontsize=8.5); ax.set_yticks(range(len(keys))); ax.set_yticklabels([g for _, g in keys], fontsize=8)
    ax.set_xlim(-0.6, nc + (1.3 if nc == 2 else 2.0)); ax.set_ylim(-0.6, nmax - 0.4); ax.invert_yaxis(); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.text(nc - 0.25, -0.95, "t", fontsize=8.5, color="0.35", ha="center", style="italic")
    tt = d.drop_duplicates(["block", "gene"]).set_index(["block", "gene"]).t
    for i, key in enumerate(keys): ax.text(nc - 0.25, i, f"{tt[key]:.1f}", fontsize=7.5, color="0.35", ha="center", va="center")
    b = 0
    for blk in dict.fromkeys(k[0] for k in keys):
        n = sum(1 for k in keys if k[0] == blk)
        if b > 0: ax.plot([-0.6, nc + 0.1], [b - 0.5, b - 0.5], color="0.85", lw=0.8)
        ax.text(nc + 0.2, b + n / 2 - 0.5, blk, fontsize=9, va="center", ha="left"); b += n
    return sc


def main(organ, nrow):
    a = ad.read_h5ad(RAW_H5AD[organ]); a.var_names_make_unique()
    sub = a.obs["substructure"].astype(str); ct = (sub.map(SUB2MAJOR) if organ == "heart" else sub).to_numpy(); stage = a.obs["stage"].astype(str).to_numpy()
    tot = np.asarray(a.layers["counts"].sum(1)).ravel()
    expr = lambda g: np.log1p(np.asarray(a.layers["counts"][:, a.var_names.get_loc(g)].todense()).ravel() / tot * 1e4)
    groups = [G for G in H_GROUPS if G["organ"] == organ]
    H = pd.read_csv(HERE / "h_candidates.csv"); rows = []
    cols = [(G["group"], f"{SHORT[G[k][1]]}\n{G[k][0]}", (stage == G[k][0]) & (ct == G[k][1])) for G in groups for k in ("A", "B")]
    for G in groups:
        for side in ("A", "B"):
            h = H[(H.group == G["group"]) & (H.side == side) & (H.t_AvsB > 0)].sort_values("t_AvsB", ascending=False).head(nrow)
            for r in h.itertuples():
                x = expr(r.gene); zx = (x - x.mean()) / (x.std() + 1e-9)
                rows += [dict(group=G["group"], block=BLOCK[G["group"], side], gene=r.gene, column=c, own=int(g2 == G["group"]), mean_expr=x[m].mean(), frac_expr=float((x[m] > 0).mean()),
                              mean_z=zx[m].mean(), t=r.t_AvsB, rank=r.rank, used_in_h=r.selected, source=r.source) for g2, c, m in cols]
    D = pd.DataFrame(rows); D.to_csv(HERE / f"fig4_bubble_earlylate_{organ}_data.csv", index=False)
    D = D[D.own == 1]

    nmax = max(d.drop_duplicates(["block", "gene"]).shape[0] for _, d in D.groupby("group"))
    for pn, (g, d) in zip(("e1", "e2"), D.groupby("group", sort=False)):
        fig, ax = plt.subplots(figsize=(4.4, 0.42 * nmax + 1.6)); fig.patch.set_facecolor("white"); draw(ax, d, nmax)
        ax.set_title(TITLE[g], fontsize=11, pad=22); fig.savefig(ol.figdir(organ) / f"{ol.figname(organ, pn)}.pdf", bbox_inches="tight"); plt.close(fig)
    fig = plt.figure(figsize=(1.6, 3.8)); fig.patch.set_facecolor("white")
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-VMAX, VMAX), cmap="BrBG"), cax=fig.add_axes([0.2, 0.5, 0.12, 0.46])); cb.set_label("mean z-score", fontsize=9)
    cb.ax.tick_params(labelsize=8, length=0); cb.outline.set_visible(False)
    lax = fig.add_axes([0, 0, 1, 0.44]); lax.axis("off")
    for fr in (0.25, 0.5, 1.0): lax.scatter([], [], s=fr * 560 + 18, c="0.3", edgecolors="0.3", label=f"{int(fr*100)}%")
    lax.legend(title="% expressing", loc="center", fontsize=8, title_fontsize=8, frameon=False, labelspacing=2.4, handletextpad=1.4, borderpad=1.0)
    fig.savefig(ol.figdir(organ) / f"{ol.figname(organ, 'e')}_colorbar.pdf", bbox_inches="tight"); plt.close(fig)
    top = D.drop_duplicates(["block", "gene"])
    print(f"[e {organ}] {ol.figname(organ, 'e1')}/{ol.figname(organ, 'e2')}：" + " | ".join(f"{blk}: " + ", ".join(f"{g}{'*' if u else ''}" for g, u in zip(d.gene, d.used_in_h)) for blk, d in top.groupby("block", sort=False)) + "   (* = h 面板用的基因)")
    print(f"   |mean z| 最大 = {D.mean_z.abs().max():.2f}（色阶 ±{VMAX}，超出的截断）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--organ", nargs="+", default=["heart", "liver"]); ap.add_argument("--nrow", type=int, default=6)
    a_ = ap.parse_args()
    for organ in a_.organ: main(organ, a_.nrow)
