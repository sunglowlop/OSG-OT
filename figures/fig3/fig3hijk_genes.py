import sys, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, anndata as ad, scipy.sparse as sp, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures.style import apply_style
from figures import figsave
from paths import EMT_H5AD, CKPT
from experiments.emt.common import normalize_fit
from fig3_rollout import stepwise
apply_style()
torch.set_default_dtype(torch.float64)

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
X_RUN = CKPT / "emt" / "hvg3000"
MARK_CSV = _HERE / "de_markers_4state.csv"
DATA_CSV = _HERE / "fig3hijk_genes_data.csv"
PANEL = [("h", "E"), ("i", "M"), ("j", "I1"), ("k", "I2")]
ORDER = ["E", "I1", "I2", "M"]
TOP = 6
N_CELL = 40
GENE_PALETTE = [
    "#D85B59", "#F38E04", "#F8C641", "#57947A", "#1B77DE", "#C68DC0",
    "#826364", "#00CFE2", "#CF8D93", "#416095", "#9AA082", "#D3B0DE",
    "#FFA660", "#3D5CB8", "#62BE9F", "#DBA3B4", "#6C734F", "#6ABEEC",
    "#531656", "#F5CC7D", "#3F4656", "#93A8A7", "#0183CF", "#8D9FCD",
]


def build_color_map(mk):
    order = []
    for st in ORDER:
        for g in mk[st]:
            if g not in order:
                order.append(g)
    cmap = {}
    for i, g in enumerate(order):
        if i < len(GENE_PALETTE):
            cmap[g] = GENE_PALETTE[i]
        else:
            import matplotlib.cm as _cm
            cmap[g] = _cm.tab20((i - len(GENE_PALETTE)) % 20)
    print(f"[fig3hijk] 4 态 top6 并集共 {len(order)} 个基因,各分配唯一色", flush=True)
    return cmap


def rowmajor(n, ncol=2):
    nrow = (n + ncol - 1) // ncol
    return [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < n]


def read_markers(topn):
    mk = {s: [] for s in ORDER}
    for r in csv.DictReader(open(MARK_CSV, encoding="utf-8-sig")):
        if int(r["rank"]) <= topn and r["state"] in mk:
            mk[r["state"]].append((int(r["rank"]), r["gene"]))
    return {s: [g for _, g in sorted(v)] for s, v in mk.items()}


@torch.no_grad()
def compute():
    A = ad.read_h5ad(str(EMT_H5AD))
    Xg = A.X.toarray() if sp.issparse(A.X) else np.asarray(A.X, float)
    ae = np.asarray(A.obsm["ae"], float)
    Time = A.obs["Time"].astype(str).values
    gidx = {g: i for i, g in enumerate(A.var_names)}
    mk = read_markers(TOP)
    genes = [g for st in ORDER for g in mk[st] if g in gidx]
    rng = np.random.default_rng(0)
    samp = rng.choice(np.where(Time == "0d")[0], N_CELL, replace=False)

    Xn, stats_x = normalize_fit(Xg)
    osg_x = torch.load(X_RUN / "osg_net", map_location="cpu", weights_only=False).eval()
    center_x, rng_x = stats_x["center"], stats_x["rng_safe"]; mu, sd = Xg.mean(0), Xg.std(0) + 1e-9
    ts, posx = stepwise(osg_x, torch.tensor(Xn[samp]))
    mcols = sorted({gidx[g] for g in genes}); cpos = {c: i for i, c in enumerate(mcols)}
    zx = np.stack([(((p * rng_x / 2.0 + center_x) - mu) / sd)[:, mcols] for p in posx])

    rows = []
    for st in ORDER:
        for g in mk[st]:
            if g not in gidx:
                continue
            hv = zx[:, :, cpos[gidx[g]]]
            for i, tau in enumerate(ts):
                rows.append([st, g, f"{tau:.6g}", f"{hv[i].mean():.6g}", f"{hv[i].std():.6g}"])
    with open(DATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["state", "gene", "tau_days", "z", "z_std"]); w.writerows(rows)
    print(f"[fig3hijk] 单基因曲线(AE+kNN & 3000维直接读,逐步复合 {len(ts)} 点)已存 {DATA_CSV.name}", flush=True)


def read_csv():
    D = {s: {} for s in ORDER}; taus = set()
    for r in csv.DictReader(open(DATA_CSV, encoding="utf-8-sig")):
        D[r["state"]].setdefault(r["gene"], []).append((float(r["tau_days"]), float(r["z"]), float(r["z_std"])))
        taus.add(float(r["tau_days"]))
    taus = np.array(sorted(taus))
    out = {s: {g: (np.array([x for _, x, _ in sorted(v)]), np.array([sd for _, _, sd in sorted(v)]))
               for g, v in D[s].items()} for s in ORDER}
    return taus, out


def _panel(ax, taus, genes, title, cmap):
    handles = []
    for g, (mu, sd) in genes.items():
        col = cmap.get(g, "0.4")
        (h,) = ax.plot(taus, mu, "-", lw=1.9, color=col, label=g)
        handles.append(h)
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("trajectory time (days)", fontsize=9)
    ax.set_ylabel("expression z-score", fontsize=9)
    ax.set_title(title, fontsize=11)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    o = rowmajor(len(handles), 2)
    ax.legend([handles[i] for i in o], [handles[i].get_label() for i in o],
              fontsize=7.5, frameon=False, ncol=2, loc="best", columnspacing=1.0, handlelength=1.4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if args.recompute or not DATA_CSV.exists():
        compute()
    else:
        print(f"[fig3hijk] 直接读 CSV {DATA_CSV.name}", flush=True)
    taus, out = read_csv()
    cmap = build_color_map(read_markers(TOP))

    for pn, st in PANEL:
        fig, ax = plt.subplots(figsize=(5.2, 4.2)); fig.patch.set_facecolor("white")
        _panel(ax, taus, out[st], f"({pn}) {st} markers", cmap)
        fig.tight_layout(); figsave.save(fig, f"fig3{pn}", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
