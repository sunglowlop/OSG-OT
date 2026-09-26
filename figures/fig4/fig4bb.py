import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
import matplotlib.patches as patches
import warnings; warnings.filterwarnings("ignore")

from figures.style import apply_style
import experiments.hesta.lowdim as ol
apply_style()
HERE = Path(__file__).resolve().parent
MAIN = 12
NCOMP, K = MAIN, 15
PS = ""


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.42):
    xm = 0.5 * (x0 + x1)
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(patches.PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=1))


def compute(organ, dev):
    import torch
    from sklearn.neighbors import KNeighborsClassifier
    model, ctx, present, idx, Zn = ol.load_model(organ, NCOMP, dev)
    cts, celltype = ol.CTS[organ], ctx["celltype"]
    knn = {st: KNeighborsClassifier(K).fit(Zn[i], celltype[i]) for st, i in zip(present, idx)}
    si = present.index("CS14-15"); track = present[si:]
    idx0 = idx[si]

    def proba(st, X):
        P = np.zeros((len(X), len(cts))); pr = knn[st].predict_proba(X)
        for j, c in enumerate(knn[st].classes_): P[:, cts.index(c)] = pr[:, j]
        return P

    with torch.no_grad():
        states, _ = model._rollout_from(torch.tensor(Zn[idx0], device=model.device), si)
    P = [proba(track[0], Zn[idx0])] + [proba(st, states[j][0].cpu().numpy()) for j, st in enumerate(track[1:])]
    W = [np.ones(len(idx0)) / len(idx0)] + [states[j][1].detach().cpu().numpy() for j in range(len(track) - 1)]
    nodes = [dict(stage_idx=i, stage=st, celltype=c, mass=float((W[i] * P[i][:, ci]).sum()))
             for i, st in enumerate(track) for ci, c in enumerate(cts)]
    flows = []
    for k in range(len(track) - 1):
        for a in cts:
            for b in cts:
                pab = P[k][:, cts.index(a)] * P[k + 1][:, cts.index(b)]
                s, d = float((W[k] * pab).sum()), float((W[k + 1] * pab).sum())
                if s > 0 or d > 0: flows.append(dict(k=k, src=a, dst=b, src_mass=s, dst_mass=d))
    pd.DataFrame(nodes).to_csv(HERE / f"fig4bb_{organ}{PS}_nodes.csv", index=False)
    pd.DataFrame(flows).to_csv(HERE / f"fig4bb_{organ}{PS}_flows.csv", index=False)
    print(f"[bb {organ}] 存 CSV；列总质量 " + " ".join(f"{st}={sum(n['mass'] for n in nodes if n['stage']==st):.2f}" for st in track))


def draw(organ):
    dn = pd.read_csv(HERE / f"fig4bb_{organ}{PS}_nodes.csv").sort_values("stage_idx"); dfl = pd.read_csv(HERE / f"fig4bb_{organ}{PS}_flows.csv")
    cts, col = ol.CTS[organ], ol.CCOL[organ]
    track = list(dict.fromkeys(dn.stage))
    mass = {(r.stage, r.celltype): r.mass for r in dn.itertuples()}
    total = {st: sum(mass[(st, c)] for c in cts) for st in track}
    ns = len(track); xw = 0.022; GAP = 0.008
    xs = np.linspace(0.07, 0.93, ns); unit = 0.82 / max(total.values())
    yr = {}
    for st in track:
        nz = [c for c in cts if mass[(st, c)] > 0]
        y = 0.5 + (total[st] * unit + GAP * max(0, len(nz) - 1)) / 2
        for c in cts:
            h = mass[(st, c)] * unit; yr[(st, c)] = (y - h, y)
            if h > 0: y -= h + GAP
    out_cur = {k: v[1] for k, v in yr.items()}; in_cur = dict(out_cur)
    fig, ax = plt.subplots(figsize=(2.15 * ns, 6.6)); fig.patch.set_facecolor("white")
    for r in dfl.itertuples():
        st, nx = track[r.k], track[r.k + 1]; hs, hd_ = r.src_mass * unit, r.dst_mass * unit
        y0b = out_cur[(st, r.src)]; y0a = y0b - hs; out_cur[(st, r.src)] = y0a
        y1b = in_cur[(nx, r.dst)]; y1a = y1b - hd_; in_cur[(nx, r.dst)] = y1a
        ribbon(ax, xs[r.k] + xw / 2, y0a, y0b, xs[r.k + 1] - xw / 2, y1a, y1b, col[r.src])
    for i, st in enumerate(track):
        for c in cts:
            y0, y1 = yr[(st, c)]
            if y1 > y0: ax.add_patch(patches.Rectangle((xs[i] - xw / 2, y0), xw, y1 - y0, facecolor=col[c], edgecolor="white", lw=0.7, zorder=3))
        ax.text(xs[i], 0.03, ol.stage_label(st), ha="center", va="top", fontsize=10)
    ax.legend(handles=[patches.Patch(color=col[c], label=c) for c in cts], loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=8, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.axis("off")
    ax.set_title(f"{organ} sankey" + ("" if not PS else f" (PCA-{NCOMP})"), fontsize=13, pad=26)
    fig.tight_layout(); fig.savefig(ol.figdir(organ) / f"{ol.figname(organ, 'b', PS)}.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"[bb {organ}] {ol.FIGDIR[organ]}/{ol.figname(organ, 'b', PS)}.pdf; 各阶段构成:")
    for st in track: print(f"  {st}: " + ", ".join(f"{c[:12]} {100*mass[(st,c)]/total[st]:.0f}%" for c in cts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", nargs="+", default=["heart", "liver"])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--ncomp", type=int, default=MAIN)
    args = ap.parse_args()
    NCOMP = args.ncomp; PS = "" if NCOMP == MAIN else f"_p{NCOMP}"
    for organ in args.organ:
        if args.recompute or not (HERE / f"fig4bb_{organ}{PS}_nodes.csv").exists():
            import torch; torch.set_default_dtype(torch.float64)
            compute(organ, "cuda" if torch.cuda.is_available() else "cpu")
        draw(organ)
