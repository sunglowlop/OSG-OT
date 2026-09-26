import sys, argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.sparse as sp
import warnings; warnings.filterwarnings("ignore")
sc.settings.verbosity = 1
from paths import FIGS
from experiments.hesta.common import RAW_H5AD, MERGE, HEART_CTS, SUB2MAJOR, derived
import experiments.hesta.marker_pools as mp

FIG4 = FIGS / "fig4"

ap = argparse.ArgumentParser(); ap.add_argument("--organ", choices=["heart", "liver"], required=True)
ap.add_argument("--with-h-pools", dest="with_h", action="store_true", help="SI 全长版：心室肌/心房肌块并入 h 面板的候选池；不写 marker JSON")
args = ap.parse_args()


def hesta_lognorm(a):
    raw = a.layers["counts"] if "counts" in a.layers else a.X
    c = raw.tocsr() if sp.issparse(raw) else sp.csr_matrix(raw)
    tot = np.asarray(c.sum(1)).ravel(); tot[tot == 0] = 1
    Xn = c.multiply((1e4 / tot)[:, None]).tocsr(); Xn.data = np.log1p(Xn.data)
    return Xn


def ttest_scores(b, types):
    sc.tl.rank_genes_groups(b, "ct", method="t-test", n_genes=b.n_vars)
    out = {}
    for g in types:
        d = sc.get.rank_genes_groups_df(b, group=g)
        out[g] = dict(zip(d["names"].astype(str), d["scores"].astype(float)))
    return out


MG = mp.model_genes(args.organ)
a = ad.read_h5ad(RAW_H5AD[args.organ]); a.var_names_make_unique()
if args.organ == "heart":
    ct = a.obs["substructure"].astype(str).map(SUB2MAJOR).to_numpy(); TYPES = list(HEART_CTS)
    cand = mp.pool("heart"); J2C = {m: m for m in TYPES}
    if args.with_h:
        from experiments.hesta.marker_provenance import H_GROUPS
        for G, c in (("heart_ventricular", "Ventricular myocardium"), ("heart_atrial", "Atrial myocardium")):
            H = next(x for x in H_GROUPS if x["group"] == G)
            cand[c] = list(dict.fromkeys(cand[c] + [g for key in ("early", "mature") for gs in H[key].values() for g in gs]))
    pool2b = mp.pool("heart"); in2b = lambda grp, g: int(g in pool2b[grp])
else:
    ct = a.obs["clusters"].astype(str).to_numpy()
    TYPES = ["Hepatoblasts", "Fetal hepatocytes", "Cholangiocytes", "Hepatic stellate cells"]
    L2C = {"Hepatoblasts": "Hepatoblasts", "Hepatocytes & Erythrocytes": "Fetal hepatocytes",
           "Cholangiocytes": "Cholangiocytes", "Hepatic stellate cells": "Hepatic stellate cells"}
    J2C = {v: k for k, v in L2C.items()}
    cand = {L2C[k]: v for k, v in mp.pool("liver").items()}
    in2b = lambda grp, g: mp.in_2b("liver", J2C[grp], g)
print(f"[{args.organ}] {a.shape}  类型: {{" + ", ".join(f"{t}: {int((ct == t).sum())}" for t in TYPES) + "}")

vn = {g: i for i, g in enumerate(map(str, a.var_names))}
miss = {m: [g for g in gs if g not in vn] for m, gs in cand.items()}
if any(miss.values()): print("  [warn] 数据里没有的候选基因:", {k: v for k, v in miss.items() if v})
cand = {m: [g for g in gs if g in vn] for m, gs in cand.items()}

Xn = hesta_lognorm(a)
b = ad.AnnData(X=Xn, obs=pd.DataFrame({"ct": pd.Categorical(ct)}, index=a.obs_names), var=a.var[[]].copy())
print("  t-test(HESTA 口径, 全基因) ...")
S = ttest_scores(b, TYPES)

sel = []
print("=== 候选池全部基因，按本数据 one-vs-rest t-test 得分排序（只排序不筛选）===")
for m in TYPES:
    ranked = sorted(cand[m], key=lambda g: -S[m].get(g, -np.inf))
    print(f"  {m} (候选 {len(ranked)}): " + ", ".join(f"{g}({S[m].get(g, float('nan')):.1f})" for g in ranked))
    sel += [(m, g, i + 1, S[m].get(g, np.nan)) for i, g in enumerate(ranked)]

genes = sorted(set(g for _, g, _, _ in sel)); X = Xn[:, [vn[g] for g in genes]].toarray(); col = {g: j for j, g in enumerate(genes)}
rows = []
for grp, g, rk, scr in sel:
    j = col[g]
    for st in TYPES:
        v = X[ct == st, j]
        rows.append(dict(marker_group=grp, gene=g, state=st, mean_expr=float(v.mean()), frac_expr=float((v > 0).mean()),
                         in_2b=in2b(grp, g), cand_rank=rk, tt_score=float(scr)))
df = pd.DataFrame(rows)
df["rowz"] = df.groupby(["marker_group", "gene"])["mean_expr"].transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0)
df = df[["marker_group", "gene", "state", "mean_expr", "frac_expr", "rowz", "in_2b", "cand_rank", "tt_score"]]

suffix = ("_hestalabels" if args.organ == "liver" else "") + ("_full" if args.with_h else "")
out = FIG4 / f"fig4_bubble_{args.organ}_data{suffix}.csv"
df.to_csv(out, index=False); print(f"[saved] {out} ({len(df)} 行)")

pk = df.loc[df.groupby(["marker_group", "gene"])["rowz"].idxmax()]
ok = int((pk.marker_group == pk.state).sum()); print(f"[峰值=归属类] {ok}/{len(pk)}")
for r in pk[pk.marker_group != pk.state].itertuples(): print(f"    {r.marker_group:24s} {r.gene:9s} 峰在 {r.state}")

if args.with_h: sys.exit()
mk = {J2C[m]: [g for g in cand[m] if g in MG] for m in TYPES}
print("  不在模型基因集:", {m: [g for g in cand[m] if g not in MG] for m in TYPES if any(g not in MG for g in cand[m])})
jp = derived(args.organ) / f"{args.organ}_markers.json"
jp.write_text(json.dumps(mk, indent=2, ensure_ascii=False), encoding="utf-8"); print(f"[saved] {jp}")
