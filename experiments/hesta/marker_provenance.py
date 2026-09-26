import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.sparse as sp
import warnings; warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

from paths import FIGS
from experiments.hesta import common as hd
from experiments.hesta.common import RAW_H5AD
import experiments.hesta.marker_pools as mp

HERE = FIGS / "fig4"
TOPN = 3
GUO_PU = "PMID 32271675 (Guo & Pu 2020 Circ Res)"


def _2b(s):
    t = pd.read_csv(mp.T2B); return mp.genes_of(t[(t.Organ == "Heart") & (t.Substructure == s)].Genes.iloc[0])


SRC_FETAL = {GUO_PU + " fetal-type": ["MYH6", "MYL7", "TNNI1"], "PMID 22955375 (England & Loughna 2013 Cell Mol Life Sci) cardiac myosin light chains": ["MYL4"],
             "PMID 23851052 (Sergeeva & Christoffels 2013 BBA) natriuretic peptides in heart development": ["NPPA", "NPPB"]}
SRC_MATURE = {GUO_PU + " mature-type": ["MYL2", "TNNI3", "RYR2", "ATP2A2"], "PMID 22955375 (England & Loughna 2013 Cell Mol Life Sci) cardiac myosin light chains": ["MYL3"]}
ATRIAL_POOL = {"2b row 1 Atrial myocardium": _2b("Atrial myocardium")}
for _d in (SRC_FETAL, SRC_MATURE):
    for _k, _v in _d.items(): ATRIAL_POOL[_k] = ATRIAL_POOL.get(_k, []) + _v
H_GROUPS = [
    dict(group="heart_ventricular", organ="heart", A=("CS14-15", "Ventricular myocardium"), B=("CS23", "Ventricular myocardium"),
         early={"2b row 23 Trabecular ventricular myocardium": _2b("Trabecular ventricular myocardium"), **SRC_FETAL},
         mature={"2b rows 25/7/22 Ventricular / Compact ventricular / Trabecular myocardium":
                 list(dict.fromkeys(g for s in ("Ventricular myocardium", "Compact ventricular myocardium", "Trabecular myocardium") for g in _2b(s))),
                 **SRC_MATURE}),
    dict(group="heart_atrial", organ="heart", A=("CS14-15", "Atrial myocardium"), B=("CS23", "Atrial myocardium"), early=ATRIAL_POOL, mature=ATRIAL_POOL),
    dict(group="liver_hepatoblast", organ="liver", A=("CS17", "Hepatoblasts"), B=("CS23", "Hepatoblasts"),
         early={"pool Hepatoblasts": mp.pool("liver")["Hepatoblasts"]}, mature={"pool Hepatocytes & Erythrocytes": mp.pool("liver")["Hepatocytes & Erythrocytes"]}),
    dict(group="liver_hepatocyte", organ="liver", A=("CS18", "Hepatocytes & Erythrocytes"), B=("CS23", "Hepatocytes & Erythrocytes"),
         early={"pool Hepatocytes & Erythrocytes": mp.pool("liver")["Hepatocytes & Erythrocytes"]}, mature={"pool Hepatocytes & Erythrocytes": mp.pool("liver")["Hepatocytes & Erythrocytes"]}),
]


def lognorm(a):
    raw = a.layers["counts"]; c = raw.tocsr() if sp.issparse(raw) else sp.csr_matrix(raw)
    tot = np.asarray(c.sum(1)).ravel(); tot[tot == 0] = 1
    X = c.multiply((1e4 / tot)[:, None]).tocsr(); X.data = np.log1p(X.data); return X


def ttest(X, labels, var_names):
    b = ad.AnnData(X=X, obs=pd.DataFrame({"g": pd.Categorical(labels)}), var=pd.DataFrame(index=var_names))
    sc.tl.rank_genes_groups(b, "g", method="t-test", n_genes=b.n_vars)
    return {g: dict(zip(sc.get.rank_genes_groups_df(b, g)["names"].astype(str), sc.get.rank_genes_groups_df(b, g)["scores"].astype(float)))
            for g in b.obs.g.cat.categories}


def source_of(organ, cls, gene, t2b_heart):
    if organ == "heart":
        hit = [(i + 1, s, r) for i, (s, gs, r) in enumerate(zip(t2b_heart.Substructure, t2b_heart.Genes, t2b_heart.Ref))
               if s in hd.MERGE[cls] and gene in mp.genes_of(gs)]
        return "2b", "; ".join(f"{i} {s}" for i, s, _ in hit), " | ".join(f"2b row {i}: {r}" for i, _, r in hit)
    if gene in mp.LIVER_2B[cls]:
        return "2b", f"2b Liver {cls}", "PMID 36109670 (Wesley 2022 Nat Cell Biol)"
    return "literature", "", mp.LIVER_LIT[cls][gene]


def main():
    t2b = pd.read_csv(mp.T2B); t2b_heart = t2b[t2b.Organ == "Heart"].reset_index(drop=True)
    prov, hrows = [], []
    for organ in ("heart", "liver"):
        a = ad.read_h5ad(RAW_H5AD[organ]); a.var_names_make_unique()
        sub = a.obs["substructure"].astype(str)
        ct = sub.map(hd.SUB2MAJOR).to_numpy() if organ == "heart" else sub.to_numpy()
        stage = a.obs["stage"].astype(str).to_numpy()
        X = lognorm(a); var = pd.Index(a.var_names.astype(str)); MG = mp.model_genes(organ)
        pool = mp.pool(organ); classes = list(pool)
        groups = [G for G in H_GROUPS if G["organ"] == organ]
        allg = sorted(set(g for gs in pool.values() for g in gs) | set(g for G in groups for key in ("early", "mature") if G[key] for gs in G[key].values() for g in gs))
        missing = [g for g in allg if g not in var]
        if missing: print(f"[{organ}] 数据里没有的候选基因（原始矩阵就没有）: {missing}")
        keep = [g for g in allg if g in var]; gi = {g: j for j, g in enumerate(keep)}
        Xs = X[:, var.get_indexer(keep)].toarray()
        S = ttest(sp.csr_matrix(Xs), ct, keep)
        mean = {c: Xs[ct == c].mean(0) for c in classes}; pct = {c: (Xs[ct == c] > 0).mean(0) for c in classes}
        for c in classes:
            rows = []
            for g in pool[c]:
                if g not in gi: continue
                j = gi[g]; st, row2b, ref = source_of(organ, c, g, t2b_heart)
                peak = max(classes, key=lambda k: mean[k][j])
                rows.append(dict(organ=organ, plotted_class=c, gene=g, source_type=st, table2b_row=row2b, verified_ref=ref,
                                 t_score=S[c][g], pct_expr=pct[c][j], mean_expr=mean[c][j], peak_class=peak, in_model_geneset=int(g in MG)))
            d = pd.DataFrame(rows).sort_values("t_score", ascending=False); d["rank"] = range(1, len(d) + 1)
            d["selected"] = 1
            prov.append(d)
        for H in groups:
            iA = (stage == H["A"][0]) & (ct == H["A"][1])
            if H["B"] is not None:
                iB = (stage == H["B"][0]) & (ct == H["B"][1]); SAB = ttest(sp.csr_matrix(Xs[iA | iB]), np.where(iA[iA | iB], "A", "B"), keep); kind = "A_vs_B"
            else:
                iB = np.zeros(len(ct), bool); SAB = {"A": S[H["A"][1]]}; kind = "one_vs_rest"
            for side, key in (("A", "early"), ("B", "mature")):
                if not H[key]: continue
                rows = []
                for src, gs in H[key].items():
                    for g in gs:
                        if g not in gi: rows.append(dict(organ=organ, group=H["group"], side=side, gene=g, source=src, t_AvsB=np.nan, in_model_geneset=0, note="not in raw matrix")); continue
                        rows.append(dict(organ=organ, group=H["group"], side=side, gene=g, source=src, t_AvsB=SAB[side][g], t_kind=kind,
                                         mean_A=Xs[iA, gi[g]].mean(), mean_B=Xs[iB, gi[g]].mean() if iB.any() else np.nan, in_model_geneset=int(g in MG), note=""))
                d = pd.DataFrame(rows).drop_duplicates("gene").sort_values("t_AvsB", ascending=False); d["rank"] = range(1, len(d) + 1)
                ok = (d.t_AvsB > 0) & (d.in_model_geneset == 1)
                d["selected"] = 0; d.loc[d[ok].index[:TOPN], "selected"] = 1
                skipped = d[(d.t_AvsB > 0) & (d.in_model_geneset == 0) & (d["rank"] < d.loc[d.selected == 1, "rank"].max())]
                if len(skipped): print(f"[{H['group']} {side}] 排名在入选基因之前、但不在模型基因集（未画）: {list(skipped.gene)}")
                hrows.append(d)
            print(f"[{H['group']}] A={H['A']} n={iA.sum()}  B={H['B']} n={iB.sum()}  ({kind})")
    P = pd.concat(prov); P.to_csv(HERE / "marker_provenance.csv", index=False)
    Hc = pd.concat(hrows); Hc.to_csv(HERE / "h_candidates.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== bubble 候选池诊断（每类按 t 分排序）===")
    print(P[["organ", "plotted_class", "gene", "source_type", "t_score", "pct_expr", "peak_class", "in_model_geneset", "rank", "selected"]].round(3).to_string(index=False))
    print("\n=== h 候选（A=起始群侧 应↓, B=终点群侧 应↑）===")
    Hc["source"] = Hc.source.str.slice(0, 34)
    print(Hc[["group", "side", "gene", "source", "t_AvsB", "mean_A", "mean_B", "in_model_geneset", "rank", "selected"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
