import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.patches as patches
from matplotlib.colors import to_rgb
import fig4aa as fa
import experiments.hesta.lowdim as ol

ap = argparse.ArgumentParser(); ap.add_argument("--organ", nargs="+", default=["heart", "liver"]); ap.add_argument("--dpi", type=int, default=300)
args = ap.parse_args()
for organ in args.organ:
    meta = pd.read_csv(ol.multi(organ) / f"{organ}_lowd_meta.csv", index_col=0); m = meta[meta.stage == fa.START]
    sec = m["sample"].iloc[0].replace(" ", "_"); col = ol.CCOL[organ]
    if fa.section_file(sec) is None:
        print(f"[a start {organ}] 缺整切片 {sec}，跳过"); continue
    bxy, _, _ = fa.read_section(sec); c0 = bxy.mean(0)
    B, O = fa.orient(sec, bxy, c0), fa.orient(sec, m[["x", "y"]].to_numpy(float), c0)
    lo = B.min(0); shape = tuple(np.rint((B.max(0) - lo) / fa.BIN).astype(int)[::-1] + 1)
    ext = [lo[0] - fa.BIN / 2, B[:, 0].max() + fa.BIN / 2, lo[1] - fa.BIN / 2, B[:, 1].max() + fa.BIN / 2]
    fig, ax = plt.subplots(figsize=(3.6, 3.4)); fig.patch.set_facecolor("white")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.imshow(fa.grid(B, lo, shape, to_rgb("#e6e6e6")), origin="lower", extent=ext, interpolation="antialiased")
    ax.imshow(fa.grid(O, lo, shape, np.array([to_rgb(col[c]) for c in m.celltype])), origin="lower", extent=ext, interpolation="antialiased")
    ax.set_title(f"{fa.START}  {sec}  (start)", fontsize=9)
    fig.legend(handles=[patches.Patch(color=col[c], label=c) for c in ol.CTS[organ]], loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    out = ol.figdir(organ) / f"{ol.figname(organ, 'a')}_start.png"; fig.savefig(out, dpi=args.dpi, bbox_inches="tight"); plt.close(fig)
    print(f"[a start {organ}] {out.parent.name}/{out.name}：{sec}，{len(m)} 个 {fa.ORGAN_LABEL[organ]} bin，" + ", ".join(f"{c} {n}" for c, n in m.celltype.value_counts().items()))
