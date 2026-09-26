import sys, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, anndata as ad, scipy.sparse as sp, torch
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figures.style import apply_style
from figures import figsave
from paths import EMT_H5AD, CKPT
from experiments.emt.common import normalize_fit
from fig3_rollout import stepwise
apply_style()
torch.set_default_dtype(torch.float64)

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
AE_RUN = CKPT / "emt" / "ae3"
X_RUN = CKPT / "emt" / "hvg3000"
MARK_CSV = _HERE / "de_markers_4state.csv"
DATA_CSV = _HERE / "fig3fg_scores_data.csv"
ORDER = ["E", "I1", "I2", "M"]
STATE_PAL = {"E": "#C9607F", "I1": "#4F9A6E", "I2": "#8E63B5", "M": "#3F6FB5"}
TOP = 6
CL2STATE = {"3": "E", "1": "I1", "2": "I2", "0": "M"}
K_NN = 10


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
    lab = {st: [gidx[g] for g in mk[st] if g in gidx] for st in ORDER}
    rng = np.random.default_rng(0); samp = rng.choice(np.where(Time == "0d")[0], 40, replace=False)

    st_ae = np.load(AE_RUN / "norm_stats.npz")
    osg_ae = torch.load(AE_RUN / "osg_net", map_location="cpu", weights_only=False).eval()
    aen = 2.0 * (ae - st_ae["center"]) / st_ae["rng_safe"]; tree = cKDTree(aen)
    state = np.array([CL2STATE[c] for c in A.obs["seurat_clusters"].astype(str)])
    ts, pos = stepwise(osg_ae, torch.tensor(aen[samp]))
    score_ae = {st: [] for st in ORDER}
    for p in pos:
        _, nn = tree.query(p, k=K_NN)
        for st in ORDER:
            score_ae[st].append(float(np.mean(state[nn] == st)))

    Xn, stats_x = normalize_fit(Xg)
    osg_x = torch.load(X_RUN / "osg_net", map_location="cpu", weights_only=False).eval()
    center_x, rng_x, lo_x = stats_x["center"], stats_x["rng_safe"], np.asarray(stats_x["lo"]); mu, sd = Xg.mean(0), Xg.std(0) + 1e-9
    _, posx = stepwise(osg_x, torch.tensor(Xn[samp]))
    score_x = {st: [] for st in ORDER}; off_x = []
    for p in posx:
        off_x.append(float(np.mean((p < lo_x) | (p > lo_x + 2.0))))
        z = ((p * rng_x / 2.0 + center_x) - mu) / sd
        for st in ORDER:
            score_x[st].append(float(np.mean([z[:, c] for c in lab[st]])))

    with open(DATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["model", "tau_days"] + ORDER + ["offman"])
        for i, tau in enumerate(ts):
            w.writerow(["AE", f"{tau:.6g}"] + [f"{score_ae[st][i]:.6g}" for st in ORDER] + [""])
        for i, tau in enumerate(ts):
            w.writerow(["HVG3000", f"{tau:.6g}"] + [f"{score_x[st][i]:.6g}" for st in ORDER] + [f"{off_x[i]:.6g}"])
    print(f"[fig3fg] 曲线数据已存 {DATA_CSV.name}(逐步复合,{len(ts)} 点)", flush=True)


def read_csv():
    taus, AE, HVG, off = [], {s: [] for s in ORDER}, {s: [] for s in ORDER}, []
    for r in csv.DictReader(open(DATA_CSV, encoding="utf-8-sig")):
        if r["model"] == "AE":
            taus.append(float(r["tau_days"]))
            for s in ORDER: AE[s].append(float(r[s]))
        else:
            for s in ORDER: HVG[s].append(float(r[s]))
            off.append(float(r["offman"]) if r["offman"] not in ("", "nan") else np.nan)
    return np.array(taus), AE, HVG, off


def _plot(taus, scores, title, outname, off_end=None, ylabel="state score (z)", zero_line=True):
    fig, ax = plt.subplots(figsize=(5.6, 4.4)); fig.patch.set_facecolor("white")
    for st in ORDER:
        ax.plot(taus, scores[st], "-", lw=2.4, color=STATE_PAL[st], label=st)
    if zero_line: ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("trajectory time (days)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(title="state", fontsize=9, title_fontsize=9, frameon=False, loc="best")
    if off_end is not None:
        ax.text(0.03, 0.03, f"off-manifold @end: {off_end*100:.0f}%", transform=ax.transAxes,
                fontsize=8, color="0.4")
    fig.tight_layout(); figsave.save(fig, outname, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if args.recompute or not DATA_CSV.exists():
        compute()
    else:
        print(f"[fig3fg] 直接读 CSV {DATA_CSV.name}", flush=True)
    taus, AE, HVG, off = read_csv()
    _plot(taus, AE, f"(f) cell-type score (AE, kNN k={K_NN})", "fig3f",
          ylabel="cell-type score (neighbour fraction)", zero_line=False)
    _plot(taus, HVG, "(g) state scores (3000 HVG)", "fig3g",
          off_end=off[-1] if len(off) else None)
    print("=== 末端得分(f=邻居占比 应 E↓ / M↑;g=z 分 I2 中期峰)===")
    for tag, sc in [("f/AE", AE), ("g/HVG", HVG)]:
        print(f"  {tag}: " + "  ".join(f"{st} {sc[st][0]:+.2f}->{sc[st][-1]:+.2f}" for st in ORDER))
    if len(off): print(f"  g/HVG offman@end={off[-1]*100:.1f}%")


if __name__ == "__main__":
    main()
