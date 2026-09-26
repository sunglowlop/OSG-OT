import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from figures.style import apply_style
import experiments.hesta.lowdim as ol
apply_style()
HERE = Path(__file__).resolve().parent
MAIN = 12
PS = ""


def stacked(ax, stages, frac, cts, col, title):
    bottom = np.zeros(len(stages))
    for c in cts:
        h = np.array([frac[(s, c)] for s in stages])
        ax.bar(range(len(stages)), h, 0.7, bottom=bottom, color=col[c], edgecolor="white", lw=0.5)
        bottom += h
    ax.set_xticks(range(len(stages))); ax.set_xticklabels([ol.stage_label(s, "\n") for s in stages], fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("fraction", fontsize=9); ax.set_title(title, fontsize=11)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def main(organ):
    global PS
    cts, col = ol.CTS[organ], ol.CCOL[organ]
    dn = pd.read_csv(HERE / f"fig4bb_{organ}{PS}_nodes.csv").sort_values("stage_idx")
    stages = list(dict.fromkeys(dn.stage))
    tot = dn.groupby("stage").mass.sum()
    pred = {(r.stage, r.celltype): r.mass / tot[r.stage] for r in dn.itertuples()}
    meta = pd.read_csv(ol.multi(organ) / f"{organ}_lowd_meta.csv", index_col=0)
    ct = pd.crosstab(meta.stage, meta.celltype).reindex(index=stages, columns=cts, fill_value=0)
    real = {(s, c): ct.loc[s, c] / ct.loc[s].sum() for s in stages for c in cts}
    pd.DataFrame([dict(stage=s, celltype=c, pred_frac=pred[(s, c)], real_frac=real[(s, c)]) for s in stages for c in cts]
                 ).to_csv(HERE / f"fig4cd_{organ}{PS}_data.csv", index=False)
    for name, frac, title in (("c", pred, f"{organ} composition, model" + ("" if not PS else f" (PCA-{PS[2:]})")), ("d", real, f"{organ} composition, data")):
        fig, ax = plt.subplots(figsize=(0.9 * len(stages) + 1.2, 3.6)); fig.patch.set_facecolor("white")
        stacked(ax, stages, frac, cts, col, title)
        fig.tight_layout(); fig.savefig(ol.figdir(organ) / f"{ol.figname(organ, name, PS)}.pdf", bbox_inches="tight"); plt.close(fig)
    if not PS:
        lg, la = plt.subplots(figsize=(2.4, 0.26 * len(cts))); la.axis("off")
        la.legend(handles=[patches.Patch(color=col[c], label=c) for c in cts], loc="center", fontsize=7, frameon=False)
        lg.savefig(ol.figdir(organ) / f"{ol.figname(organ, 'cd')}_legend.pdf", bbox_inches="tight"); plt.close(lg)
    print(f"[cd {organ}] {ol.figname(organ, 'c', PS)} / {ol.figname(organ, 'd', PS)}；模型% vs 真实%:")
    for s in stages: print(f"  {s}: " + ", ".join(f"{c[:10]} {100*pred[(s,c)]:.0f}/{100*real[(s,c)]:.0f}" for c in cts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--organ", nargs="+", default=["heart", "liver"]); ap.add_argument("--ncomp", type=int, default=MAIN)
    a = ap.parse_args(); PS = "" if a.ncomp == MAIN else f"_p{a.ncomp}"
    for organ in a.organ: main(organ)
