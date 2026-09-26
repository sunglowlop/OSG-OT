import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt

from paths import FIGS
from figures.style import apply_style
import experiments.hesta.lowdim as ol
apply_style()
HERE = Path(__file__).resolve().parent
MAIN = 12
NCOMP, K = MAIN, 10
PS = ""
FOCUS = {"heart": ["Ventricular myocardium", "Atrial myocardium"], "liver": ["Hepatoblasts", "Hepatocytes & Erythrocytes"]}
SI = FIGS / "SI"
WINDOW = {"liver": {"Hepatoblasts": ("CS14-15", "CS23"), "Hepatocytes & Erythrocytes": ("CS18", "CS23")}}


def compute(organ, dev):
    import torch
    model, ctx, present, idx, Zn = ol.load_model(organ, NCOMP, dev)
    cts, celltype = ol.CTS[organ], ctx["celltype"]
    tree = cKDTree(Zn)
    x0 = torch.tensor(Zn[idx[present.index("CS14-15")]], device=model.device)
    days, states = ol.push(model, x0, present)
    rows = []
    for d, X in zip(days, states):
        _, nn = tree.query(X, k=K)
        for c in cts:
            rows.append(dict(tau_days=d, celltype=c, frac=float(np.mean(celltype[nn] == c))))
    pd.DataFrame(rows).to_csv(HERE / f"fig4ff_{organ}{PS}_data.csv", index=False)
    print(f"[ff {organ}] {len(days)} 个时刻, 起点 {len(x0)} 条轨迹, kNN k={K}; 起→终占比: " +
          ", ".join(f"{c[:10]} {rows[i]['frac']:.2f}→{rows[-len(cts)+i]['frac']:.2f}" for i, c in enumerate(cts)))


def draw(organ):
    d = pd.read_csv(HERE / f"fig4ff_{organ}{PS}_data.csv"); cts, col = ol.CTS[organ], ol.CCOL[organ]
    win = WINDOW.get(organ, {}); SI.mkdir(exist_ok=True)
    if win:
        main, other, si_name, si_title = list(win), list(cts), "all_types_full_range", "all types, full range"
        meta = pd.read_csv(ol.multi(organ) / f"{organ}_lowd_meta.csv", index_col=0)
        pd.crosstab(meta.celltype, meta.stage).reindex(index=cts, columns=[s for s in ol.STAGES if s in set(meta.stage)], fill_value=0).to_csv(HERE / f"fig4ff_{organ}_real_bin_counts.csv")
    else:
        main = FOCUS[organ]; other, si_name, si_title = [c for c in cts if c not in main], "other_types", "other types"
    for sub, out, title, w in ((main, ol.figdir(organ) / f"{ol.figname(organ, 'f', PS)}.pdf", f"{organ} cell-type score", win),
                               (other, SI / f"SI_{ol.figname(organ, 'f', PS)}_{si_name}.pdf", f"{organ} cell-type score ({si_title})", {})):
        fig, ax = plt.subplots(figsize=(5.6, 4.4)); fig.patch.set_facecolor("white")
        for c in sub:
            s = d[d.celltype == c].sort_values("tau_days")
            if c in w: s = s[(s.tau_days >= ol.DAYS[w[c][0]] - 1e-9) & (s.tau_days <= ol.DAYS[w[c][1]] + 1e-9)]
            ax.plot(s.tau_days, s.frac, "-", lw=2.4, color=col[c], label=c)
        ax.set_xlabel("trajectory time (days)", fontsize=10); ax.set_ylabel(f"cell-type score (kNN k={K})", fontsize=10)
        ax.set_ylim(0, 1); ax.set_title(title + ("" if not PS else f" (PCA-{NCOMP})"), fontsize=11)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="best")
        fig.tight_layout(); fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print(f"[ff {organ}] {ol.FIGDIR[organ]}/{ol.figname(organ, 'f', PS)}.pdf（{main}{'，截取窗口 ' + str(win) if win else ''}）+ SI/SI_{ol.figname(organ, 'f', PS)}_{si_name}.pdf（{other}）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", nargs="+", default=["heart", "liver"])
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--ncomp", type=int, default=MAIN)
    args = ap.parse_args()
    NCOMP = args.ncomp; PS = "" if NCOMP == MAIN else f"_p{NCOMP}"
    for organ in args.organ:
        if args.recompute or not (HERE / f"fig4ff_{organ}{PS}_data.csv").exists():
            import torch; torch.set_default_dtype(torch.float64)
            compute(organ, "cuda" if torch.cuda.is_available() else "cpu")
        draw(organ)
