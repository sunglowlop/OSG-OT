import sys, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['font.family'] = 'sans-serif'; matplotlib.rcParams['font.sans-serif'] = ['Arial']
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import seaborn as sns; sns.set_style("white")
for _k in ("axes.linewidth", "xtick.major.width", "ytick.major.width"):
    matplotlib.rcParams[_k] = 0.25
from paths import FIGS

FIG4 = FIGS / "fig4"; OUT = FIGS / "SI"
ORGANS = {
    "heart": dict(csv="fig4_bubble_heart_data_full.csv", out="SI_fig4e_full_bubble", title="heart curated markers (all candidate pools)",
                  order=["Ventricular myocardium", "Atrial myocardium", "Endocardium", "Epicardium",
                         "Outflow & cushions", "Vessels & mesenchyme"],
                  short={"Ventricular myocardium": "Ventricular", "Atrial myocardium": "Atrial",
                         "Endocardium": "Endocardium", "Epicardium": "Epicardium",
                         "Outflow & cushions": "Outflow/cushion", "Vessels & mesenchyme": "Vessel/mesench."}),
    "liver": dict(csv="fig4_bubble_liver_data_hestalabels.csv", out="SI_fig5e_full_bubble", title="liver curated markers (all candidate pools)",
                  order=["Hepatoblasts", "Fetal hepatocytes", "Cholangiocytes", "Hepatic stellate cells"],
                  short={"Hepatoblasts": "Hepatoblasts", "Fetal hepatocytes": "Hepatocytes & Erythrocytes",
                         "Cholangiocytes": "Cholangiocytes", "Hepatic stellate cells": "Hepatic stellate cells"}),
}
G_CMAP = matplotlib.colormaps["BrBG"]


def read_csv(p):
    return [dict(marker_group=r["marker_group"], gene=r["gene"], state=r["state"],
                 mean_expr=float(r["mean_expr"]), frac_expr=float(r["frac_expr"]), rowz=float(r["rowz"]),
                 in_2b=int(float(r.get("in_2b", 1) or 1)))
            for r in csv.DictReader(open(p, encoding="utf-8-sig"))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--organ", choices=list(ORGANS), required=True)
    args = ap.parse_args(); cfg = ORGANS[args.organ]
    ORDER, SHORT = cfg["order"], cfg["short"]
    recs = read_csv(FIG4 / cfg["csv"])
    row_keys = []
    for st in ORDER:
        seen = []
        for r in recs:
            if r["marker_group"] == st and r["gene"] not in seen:
                seen.append(r["gene"])
        row_keys += [(st, g) for g in seen]
    ri = {k: i for i, k in enumerate(row_keys)}; si = {s: j for j, s in enumerate(ORDER)}
    ng, nc = len(row_keys), len(ORDER)
    frac = np.zeros((ng, nc)); z = np.zeros((ng, nc))
    for r in recs:
        k = (r["marker_group"], r["gene"])
        if k in ri and r["state"] in si:
            frac[ri[k], si[r["state"]]] = r["frac_expr"]; z[ri[k], si[r["state"]]] = r["rowz"]
    genes = [g for (_, g) in row_keys]; row_grp = [grp for (grp, _) in row_keys]

    fig, ax = plt.subplots(figsize=(1.25 * nc + 1.8, 0.42 * ng + 1.8)); fig.patch.set_facecolor("white")
    xx, yy = np.meshgrid(np.arange(nc), np.arange(ng))
    sizes = frac.ravel() * 560 + 18
    sc = ax.scatter(xx.ravel(), yy.ravel(), s=sizes, c=z.ravel(), cmap=G_CMAP, vmin=-1.5, vmax=1.5, edgecolors="none")
    ax.set_xticks(range(nc)); ax.set_xticklabels([SHORT[s] for s in ORDER], fontsize=9, rotation=30, ha="right")
    ax.set_yticks(range(ng)); ax.set_yticklabels(genes, fontsize=8)
    ax.set_ylim(-0.6, ng - 0.4); ax.invert_yaxis(); ax.set_xlim(-0.6, nc - 0.4)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("cell type", fontsize=10); ax.set_title(cfg["title"], fontsize=11)
    b = 0
    for st in ORDER:
        n = sum(1 for grp in row_grp if grp == st)
        if n == 0:
            continue
        if b > 0:
            ax.axhline(b - 0.5, color="0.85", lw=0.8)
        ax.text(nc - 0.35, b + n / 2 - 0.5, SHORT[st], color="black", va="center", ha="left", fontsize=9)
        b += n
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.32, shrink=0.55, anchor=(0.0, 1.0)); cb.set_label("row z-score", fontsize=9)
    cb.ax.tick_params(labelsize=8, length=0); cb.outline.set_visible(False)
    for fr in (0.25, 0.5, 1.0):
        ax.scatter([], [], s=fr * 560 + 18, c="0.3", edgecolors="0.3", label=f"{int(fr*100)}%")
    ax.legend(title="% expressing", loc="lower left", bbox_to_anchor=(1.36, 0.0),
              fontsize=8, title_fontsize=8, frameon=False, labelspacing=2.4, handletextpad=1.4, borderpad=1.0)
    fig.tight_layout()
    out = OUT / f"{cfg['out']}.pdf"
    try:
        fig.savefig(out, dpi=140, bbox_inches="tight"); print(f"[saved] {out}")
    except PermissionError:
        print(f"SKIP (PDF 被打开锁住,先关掉再重出): {out}")
    print("=== 每个 marker 峰值类型(应=归属类型) ===")
    ok = 0
    for i, (grp, g) in enumerate(row_keys):
        pk = ORDER[int(np.argmax(z[i]))]; ok += (pk == grp)
        print(f"  {SHORT[grp]:16s} {g:10s} 峰在 {SHORT[pk]}{'' if pk == grp else '  <-- 不在归属类'}")
    print(f"[峰值=归属类] {ok}/{ng}")


if __name__ == "__main__":
    main()
