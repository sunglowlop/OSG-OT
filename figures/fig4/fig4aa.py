import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgb
import warnings; warnings.filterwarnings("ignore")

from paths import HESTA_SECTIONS
from figures.style import apply_style
import experiments.hesta.lowdim as ol
apply_style()
HERE = Path(__file__).resolve().parent
MAIN = 12
NCOMP, K = MAIN, 15
PS = ""
ORGAN_LABEL = {"heart": "Heart", "liver": "Liver"}
BIN = 50
START = "CS14-15"
ORIENT = {"CS17_E1S10": (270, 0), "CS18_E1S4": (180, 1), "CS19_E2S2": (0, 1), "CS20_E2S3": (90, 1), "CS23_E1S1": (180, 1),
          "CS12-13_E1S2": (180, 0), "CS17_E1S3": (180, 0), "CS18_E1S2": (180, 1), "CS19_E1S2": (0, 1), "CS20_E1S7": (270, 1), "CS23_E2S10": (90, 0)}


def orient(section, xy, center=None):
    angle, flip = ORIENT.get(section, (0, 0))
    P = np.asarray(xy, float) - (np.asarray(xy, float).mean(0) if center is None else center)
    if flip: P[:, 0] = -P[:, 0]
    t = np.deg2rad(angle); Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return P @ Rm.T


def section_file(sec):
    p = HESTA_SECTIONS / f"{sec}_HESTA.h5ad"
    return p if (p.exists() and p.stat().st_size > 5e7) else None


def read_section(sec):
    with h5py.File(section_file(sec), "r") as h:
        g = h["obs"]["celltype"]; cats = g["categories"].asstr()[:]
        lab = cats[g["codes"][:]]; xy = np.asarray(h["obsm"]["spatial"][:], float)
        cols = dict(zip(cats, h["uns"]["celltype_colors"].asstr()[:]))
    return xy, lab, {k: v[:7] for k, v in cols.items()}


def grid(P, lo, shape, rgb, img=None):
    if img is None: img = np.ones(shape + (4,)); img[..., 3] = 0
    ij = np.rint((P - lo) / BIN).astype(int); img[ij[:, 1], ij[:, 0], :3] = rgb; img[ij[:, 1], ij[:, 0], 3] = 1
    return img


def compute(organ, dev, stages):
    import torch
    from sklearn.neighbors import KNeighborsClassifier
    from scipy.spatial import cKDTree
    model, ctx, present, idx, Zn = ol.load_model(organ, NCOMP, dev)
    stage, celltype, xy = ctx["stage"], ctx["celltype"], ctx["xy"]
    si = present.index("CS14-15")
    days, states = ol.push(model, torch.tensor(Zn[idx[si]], device=model.device), present)
    rows = []
    for k, st in enumerate(present[si + 1:], start=1):
        if stages and st not in stages: continue
        X = states[2 * k]
        ref = np.flatnonzero(stage == st)
        _, nn = cKDTree(Zn[ref]).query(X, k=1)
        ct = KNeighborsClassifier(K).fit(Zn[ref], celltype[ref]).predict(X)
        sec = ctx["sample"][ref[0]].replace(" ", "_")
        rows += [dict(stage=st, section=sec, x=xy[ref[j], 0], y=xy[ref[j], 1], celltype=c) for j, c in zip(nn, ct)]
        print(f"[aa {organ}] {st} {sec}: {len(X)} 预测细胞 → 类型 " + ", ".join(f"{c[:10]} {np.mean(ct==c):.0%}" for c in ol.CTS[organ] if (ct == c).any()))
    pd.DataFrame(rows).to_csv(HERE / f"fig4aa_{organ}{PS}_land.csv", index=False)


def draw(organ, stages):
    land = pd.read_csv(HERE / f"fig4aa_{organ}{PS}_land.csv")
    meta = pd.read_csv(ol.multi(organ) / f"{organ}_lowd_meta.csv", index_col=0)
    col = ol.CCOL[organ]; cts = ol.CTS[organ]; org = ORGAN_LABEL[organ]; fd = ol.figdir(organ)
    ctx = ol.prepare(organ, NCOMP); present, idx, _ = ol.snapshots(ctx); i0 = idx[present.index(START)]
    land = pd.concat([pd.DataFrame(dict(stage=START, section=ctx["sample"][i0[0]].replace(" ", "_"), x=ctx["xy"][i0, 0], y=ctx["xy"][i0, 1],
                                        celltype=ctx["celltype"][i0])), land[land.stage != START]], ignore_index=True)
    todo = [(st, sec) for st, sec in land.groupby("stage", sort=False).section.first().items() if (not stages or st in stages or st == START)]
    todo = [(st, sec) for st, sec in todo if section_file(sec)]; skipped = [s for s in land.stage.unique() if s not in [t[0] for t in todo]]
    if skipped: print(f"[aa {organ}] 缺整切片，跳过: {skipped}")
    if not todo: return
    cols = []
    for st, sec in todo:
        bxy, _, _ = read_section(sec); c0 = bxy.mean(0)
        m = meta[meta.stage == st]; L = land[land.stage == st]
        B, O = orient(sec, bxy, c0), orient(sec, m[["x", "y"]].to_numpy(float), c0)
        lo = B.min(0); shape = tuple(np.rint((B.max(0) - lo) / BIN).astype(int)[::-1] + 1)
        oc = np.array([to_rgb(col[c]) for c in m.celltype])
        cols.append(dict(st=st, sec=sec, ext=[lo[0] - BIN / 2, B[:, 0].max() + BIN / 2, lo[1] - BIN / 2, B[:, 1].max() + BIN / 2],
                         gray=grid(B, lo, shape, to_rgb("#e6e6e6")), org=grid(O, lo, shape, oc),
                         lxy=orient(sec, L[["x", "y"]].to_numpy(float), c0), lc=[col[c] for c in L.celltype]))

    def row(pred, axes):
        for a, c in zip(axes, cols):
            a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
            for sp in a.spines.values(): sp.set_visible(False)
            a.imshow(c["gray"], origin="lower", extent=c["ext"], interpolation="antialiased")
            if pred: a.scatter(c["lxy"][:, 0], c["lxy"][:, 1], s=2.5, c=c["lc"], linewidths=0, rasterized=True)
            else: a.imshow(c["org"], origin="lower", extent=c["ext"], interpolation="antialiased")
            a.set_title(f"{c['st']}  {c['sec']}" + ("  (start)" if c["st"] == START else ""), fontsize=9)
        axes[0].set_ylabel("model, kNN to organ bins" if pred else f"data, {org} cell types", fontsize=9)

    legend = [patches.Patch(color=col[c], label=c) for c in cts]
    for pred, name in ((False, "a_data"), (True, "a_pred")):
        f1, a1 = plt.subplots(1, len(todo), figsize=(3.0 * len(todo) + 0.6, 3.4), squeeze=False); f1.patch.set_facecolor("white")
        row(pred, a1[0])
        f1.legend(handles=legend, loc="lower center", ncol=min(6, len(cts)), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
        f1.tight_layout(rect=[0, 0.06, 1, 1])
        f1.savefig(fd / f"{ol.figname(organ, name, PS)}.pdf", dpi=200, bbox_inches="tight"); plt.close(f1)
    print(f"[aa {organ}] {ol.FIGDIR[organ]}/{ol.figname(organ, 'a_data', PS)} + {ol.figname(organ, 'a_pred', PS)}（{len(todo)} 个阶段）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", nargs="+", default=["heart", "liver"])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--stages", nargs="*", default=[])
    ap.add_argument("--ncomp", type=int, default=MAIN)
    args = ap.parse_args()
    NCOMP = args.ncomp; PS = "" if NCOMP == MAIN else f"_p{NCOMP}"
    for organ in args.organ:
        if args.recompute or not (HERE / f"fig4aa_{organ}{PS}_land.csv").exists():
            import torch; torch.set_default_dtype(torch.float64)
            compute(organ, "cuda" if torch.cuda.is_available() else "cpu", args.stages)
        draw(organ, args.stages)
