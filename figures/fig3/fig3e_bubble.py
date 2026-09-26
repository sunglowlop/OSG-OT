import sys, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, anndata as ad, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures.style import apply_style
from figures import figsave
from paths import EMT_H5AD
apply_style()

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
MARK_CSV = _HERE / "de_markers_4state.csv"
DATA_CSV = _HERE / "fig3e_bubble_data.csv"
ORDER = ["E", "I1", "I2", "M"]
STATE2CL = {"E": "3", "I1": "1", "I2": "2", "M": "0"}
TOP = 6
G_CMAP = matplotlib.colormaps["RdBu"]


def read_markers(topn):
    mk = {s: [] for s in ORDER}
    for r in csv.DictReader(open(MARK_CSV, encoding="utf-8-sig")):
        if int(r["rank"]) <= topn and r["state"] in mk:
            mk[r["state"]].append((int(r["rank"]), r["gene"]))
    return {s: [g for _, g in sorted(v)] for s, v in mk.items()}


def compute():
    A = ad.read_h5ad(str(EMT_H5AD))
    X = A.X.toarray() if sp.issparse(A.X) else np.asarray(A.X)
    gidx = {g: i for i, g in enumerate(A.var_names)}
    cl = A.obs["seurat_clusters"].astype(str).values
    mk = read_markers(TOP)
    rows = []
    for st in ORDER:
        for g in mk[st]:
            if g in gidx:
                rows.append((st, g))
    recs = []
    for grp, g in rows:
        col = X[:, gidx[g]]
        means = {st: float(col[cl == STATE2CL[st]].mean()) for st in ORDER}
        mu = np.array([means[st] for st in ORDER])
        z = (mu - mu.mean()) / (mu.std() + 1e-9)
        for j, st in enumerate(ORDER):
            v = col[cl == STATE2CL[st]]
            recs.append(dict(marker_group=grp, gene=g, state=st,
                             mean_expr=means[st], frac_expr=float(np.mean(v > 0)), rowz=float(z[j])))
    with open(DATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["marker_group", "gene", "state", "mean_expr", "frac_expr", "rowz"])
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in w.fieldnames})
    print(f"[fig3e] 气泡数据已存 {DATA_CSV.name}", flush=True)
    return recs


def read_csv():
    return [dict(marker_group=r["marker_group"], gene=r["gene"], state=r["state"],
                 mean_expr=float(r["mean_expr"]), frac_expr=float(r["frac_expr"]), rowz=float(r["rowz"]))
            for r in csv.DictReader(open(DATA_CSV, encoding="utf-8-sig"))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    recs = compute() if (args.recompute or not DATA_CSV.exists()) else read_csv()
    if not args.recompute and DATA_CSV.exists():
        print(f"[fig3e] 直接读 CSV {DATA_CSV.name}", flush=True)

    row_keys = list(dict.fromkeys((r["marker_group"], r["gene"]) for r in recs))
    ri = {k: i for i, k in enumerate(row_keys)}; si = {s: j for j, s in enumerate(ORDER)}
    ng, nc = len(row_keys), len(ORDER)
    frac = np.zeros((ng, nc)); z = np.zeros((ng, nc))
    for r in recs:
        k = (r["marker_group"], r["gene"])
        frac[ri[k], si[r["state"]]] = r["frac_expr"]; z[ri[k], si[r["state"]]] = r["rowz"]
    genes = [g for (grp, g) in row_keys]
    row_grp = [grp for (grp, g) in row_keys]

    fig, ax = plt.subplots(figsize=(5.6, 0.42 * ng + 1.8)); fig.patch.set_facecolor("white")
    xx, yy = np.meshgrid(np.arange(nc), np.arange(ng))
    sizes = frac.ravel() * 560 + 18
    sc = ax.scatter(xx.ravel(), yy.ravel(), s=sizes, c=z.ravel(), cmap=G_CMAP,
                    vmin=-1.5, vmax=1.5, edgecolors="none")
    ax.set_xticks(range(nc)); ax.set_xticklabels(ORDER, fontsize=11)
    ax.set_yticks(range(ng)); ax.set_yticklabels(genes, fontsize=8)
    ax.set_ylim(-0.6, ng - 0.4); ax.invert_yaxis()
    ax.set_xlim(-0.6, nc - 0.4)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("cell state", fontsize=10)
    ax.set_title("(e) top DE markers", fontsize=11)
    b = 0
    for k, st in enumerate(ORDER):
        n = sum(1 for grp in row_grp if grp == st)
        if n == 0:
            continue
        if b > 0:
            ax.axhline(b - 0.5, color="0.85", lw=0.8)
        ax.text(nc - 0.35, b + n / 2 - 0.5, st, color="black", rotation=0,
                va="center", ha="left", fontsize=11)
        b += n
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.16); cb.set_label("row z-score", fontsize=9)
    cb.ax.tick_params(labelsize=8, length=0); cb.outline.set_visible(False)
    for fr in (0.25, 0.5, 1.0):
        ax.scatter([], [], s=fr * 560 + 18, c="0.3", edgecolors="0.3", label=f"{int(fr*100)}%")
    ax.legend(title="% expressing", loc="upper left", bbox_to_anchor=(1.04, 1.0),
              fontsize=8, title_fontsize=8, frameon=False,
              labelspacing=2.4, handletextpad=1.4, borderpad=1.0)
    fig.tight_layout()
    figsave.save(fig, "fig3e", bbox_inches="tight")
    print("=== 每个 marker 峰值态(应=归属态)===")
    for i, (grp, g) in enumerate(row_keys):
        zz = z[i]; print(f"  {grp:3s} {g:10s} 峰在 {ORDER[int(np.argmax(zz))]}")


if __name__ == "__main__":
    main()
