import sys, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42; matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore")

from figures.style import apply_style
import experiments.hesta.highdim as ht
import experiments.hesta.lowdim as ol
import experiments.hesta.marker_pools as mp
apply_style()

HERE = Path(__file__).resolve().parent
HCAND = HERE / "h_candidates.csv"
MODEL = mp.FORMAL
GROUPS = [
    dict(group="heart_ventricular", organ="heart", A=("CS14-15", "Ventricular myocardium"),
         panels=(("A", "h1", "early ventricular markers"), ("B", "h2", "mature ventricular markers"))),
    dict(group="liver_hepatoblast", organ="liver", A=("CS17", "Hepatoblasts"),
         panels=(("A", "h1", "early hepatoblast markers"), ("B", "h2", "late hepatoblast markers"))),
    dict(group="heart_atrial", organ="heart", A=("CS14-15", "Atrial myocardium"),
         panels=(("A", "h3", "early atrial markers"), ("B", "h4", "mature atrial markers"))),
    dict(group="liver_hepatocyte", organ="liver", A=("CS18", "Hepatocytes & Erythrocytes"),
         panels=(("A", "h3", "early hepatocyte markers"), ("B", "h4", "late hepatocyte markers"))),
]
GENE_PALETTE = [
    "#D85B59", "#F38E04", "#F8C641", "#57947A", "#1B77DE", "#C68DC0",
    "#826364", "#00CFE2", "#CF8D93", "#416095", "#9AA082", "#D3B0DE",
    "#FFA660", "#3D5CB8", "#62BE9F", "#DBA3B4", "#6C734F", "#6ABEEC",
    "#531656", "#F5CC7D", "#3F4656", "#93A8A7", "#0183CF", "#8D9FCD",
]


def rowmajor(n, ncol=2):
    nrow = (n + ncol - 1) // ncol
    return [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < n]


@torch.no_grad()
def compute(tag, dev):
    ht.ENC = "mean"
    data, marks = [], []
    for organ in MODEL:
        ht.TAG, ht.STAGE_FROM, ht.GENES_FILE = MODEL[organ]["tag"], MODEL[organ]["stage_from"], MODEL[organ]["genes_file"]
        ctx = ht.prepare(organ)
        E, stage, celltype, genes, present = ctx["E"], ctx["stage"], ctx["celltype"], ctx["genes"], ctx["present"]
        model, *_ = ht.make_model(ctx, 1, dev)
        ckpt = Path(model.save_path)
        assert list(np.load(ckpt / "norm_stats.npz", allow_pickle=True)["genes"]) == genes
        model.osg_net = torch.load(ckpt / "osg_net", map_location=dev, weights_only=False).eval()
        model.g_net = torch.load(ckpt / "g_net", map_location=dev, weights_only=False).eval()
        mu, sd = E.mean(0), E.std(0) + 1e-9
        gi = {g: j for j, g in enumerate(genes)}
        for G in [G for G in GROUPS if G["organ"] == organ]:
            iA = (stage == G["A"][0]) & (celltype == G["A"][1])
            hc = pd.read_csv(HCAND); hc = hc[(hc.group == G["group"]) & (hc.selected == 1)].sort_values(["side", "rank"])
            top = {side: list(hc[hc.side == side].gene) for side, _, _ in G["panels"]}
            assert all(g in genes for side in top for g in top[side]), "h 入选基因不在模型基因集，需重训"
            marks += [dict(organ=organ, group=G["group"], panel=r.side, rank=r["rank"], gene=r.gene, score=r.t_AvsB, source=r.source) for _, r in hc.iterrows()]
            print(f"[{G['group']}] 起始群 {G['A']} n={iA.sum()} " + " | ".join(f"{side}: {top[side]}" for side in top))
            days, states = ht.push(model, torch.tensor(ctx["Xn"][np.flatnonzero(iA)], device=dev), present, start=G["A"][0])
            for side in top:
                for r, g in enumerate(top[side]):
                    j = gi[g]
                    for d, xn in zip(days, states):
                        z = (np.clip(xn[:, j] * ctx["rng_safe"][j] / 2 + ctx["vmin"][j], 0, None) - mu[j]) / sd[j]
                        data.append(dict(organ=organ, group=G["group"], panel=side, rank=r + 1, gene=g, tau_days=d, z=z.mean(), z_std=z.std()))
        del ctx, E, model, states; gc.collect()
    pd.DataFrame(data).to_csv(HERE / f"fig4hh_{tag}_genes_data.csv", index=False)
    pd.DataFrame(marks).to_csv(HERE / f"fig4hh_{tag}_markers.csv", index=False)
    print(f"[fig4hh] 存 fig4hh_{tag}_genes_data.csv / fig4hh_{tag}_markers.csv")


def panel(ax, d, title, cmap, shade):
    handles = []
    for g, c in d.sort_values(["rank", "tau_days"]).groupby("gene", sort=False):
        (h,) = ax.plot(c.tau_days, c.z, "-", lw=1.9, color=cmap[g], label=g)
        if shade:
            ax.fill_between(c.tau_days, c.z - c.z_std, c.z + c.z_std, color=cmap[g], alpha=0.12, linewidth=0)
        handles.append(h)
    ax.axhline(0, color="0.6", ls=":", lw=0.8)
    ax.set_xlabel("trajectory time (days)", fontsize=9); ax.set_ylabel("expression z-score", fontsize=9)
    ax.set_title(title, fontsize=11)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    o = rowmajor(len(handles), 2)
    ax.legend([handles[i] for i in o], [handles[i].get_label() for i in o],
              fontsize=7.5, frameon=False, ncol=2, loc="best", columnspacing=1.0, handlelength=1.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="highdm", help="CSV/产物名用的标签；实际 checkpoint 见 MODEL")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    suf = "" if args.tag == "highdm" else "_" + args.tag
    csv = HERE / f"fig4hh_{args.tag}_genes_data.csv"
    if args.recompute or not csv.exists():
        torch.set_default_dtype(torch.float64)
        compute(args.tag, "cuda" if torch.cuda.is_available() else "cpu")
    D = pd.read_csv(csv)
    order = [g for G in GROUPS for side, _, _ in G["panels"]
             for g in D[(D.group == G["group"]) & (D.panel == side)].sort_values("rank").gene.drop_duplicates()]
    cmap = {g: GENE_PALETTE[i] if i < len(GENE_PALETTE) else plt.cm.tab20(i % 20) for i, g in enumerate(dict.fromkeys(order))}

    for G in GROUPS:
        for side, pn, title in G["panels"]:
            d = D[(D.group == G["group"]) & (D.panel == side)]
            fig, ax = plt.subplots(figsize=(5.2, 4.2)); fig.patch.set_facecolor("white")
            panel(ax, d, title, cmap, False)
            fig.tight_layout(); fig.savefig(ol.figdir(G["organ"]) / f"{ol.figname(G['organ'], pn, suf)}.pdf", bbox_inches="tight"); plt.close(fig)
            s = d.sort_values("tau_days").groupby("gene", sort=False).z.agg(["first", "last"])
            want = -1 if side == "A" else 1
            ok = int((np.sign(s["last"] - s["first"]) == want).sum())
            print(f"[{ol.figname(G['organ'], pn, suf)} {title}] 方向({'↓' if want < 0 else '↑'})符合 {ok}/{len(s)}: " + ", ".join(f"{g} {a:+.2f}→{b:+.2f}" for g, (a, b) in s.iterrows()))


if __name__ == "__main__":
    main()
