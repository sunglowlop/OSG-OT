import sys, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, torch
import warnings; warnings.filterwarnings("ignore")

from osgot import osgnet, growth_net, ODE_OSG_g_MultiStart
from experiments.hesta.common import DAYS, STAGES, SUB2MAJOR, RAW_H5AD, HEART_H5AD, LIVER_H5AD, ckpt, markers, ot_pseudo_v

RAW_LIVER = LIVER_H5AD
CANDIDATE_GENES = Path(__file__).resolve().parent / "spatial_candidate_genes.txt"
CAP, SEED, N_HVG = 2000, 0, 3000
TAG = "highdm"
ENC = "mean"
GENES_FILE = None
STAGE_FROM = None
PANEL = {
    "heart": ["MYH7", "TTN", "SLC8A1", "SORBS2", "TNNT2", "FGF12", "MYH6", "PAM", "EPHA4"],
    "liver": ["SPINK1", "DLK1", "HNF4A", "PROX1", "ALB", "APOC3", "APOA1", "AHSG", "CYP3A7"],
}


def lognorm(counts, gi):
    tot = np.asarray(counts.sum(1)).ravel(); tot[tot == 0] = 1
    E = counts[:, gi].multiply((1e4 / tot)[:, None]).tocsr(); E.data = np.log1p(E.data)
    return E.toarray().astype(np.float64)


def prepare(organ):
    a = ad.read_h5ad(RAW_H5AD[organ]); a.var_names_make_unique()
    counts = a.layers["counts"].tocsr()
    stage = a.obs["stage"].astype(str).to_numpy()
    if organ == "heart":
        celltype = a.obs["substructure"].astype(str).map(SUB2MAJOR).to_numpy()
        start_type, lineage, organ_name = "Ventricular myocardium", {"Ventricular myocardium"}, "Heart"
    else:
        celltype = a.obs["substructure"].astype(str).to_numpy()
        start_type, lineage, organ_name = "Hepatoblasts", {"Hepatoblasts", "Hepatocytes & Erythrocytes"}, "Liver"
    mk_json = markers(organ)
    var = pd.Index(a.var_names.astype(str))
    del a; gc.collect()
    mk = set(PANEL[organ]) | {g for gs in mk_json.values() for g in gs}
    ns = ckpt(organ, TAG) / "norm_stats.npz"
    if GENES_FILE:
        genes = Path(GENES_FILE).read_text(encoding="utf-8").split()
        assert not ns.exists() or list(np.load(ns, allow_pickle=True)["genes"].astype(str)) == genes, f"{ns} 里的名单与 --genes-file 不同：换新 --tag"
    elif ns.exists():
        genes = list(np.load(ns, allow_pickle=True)["genes"].astype(str))
    else:
        cand = set(CANDIDATE_GENES.read_text(encoding="utf-8").split())
        insp = var.isin(cand)
        b = ad.AnnData(X=counts[:, insp]); b.var_names = var[insp]
        sc.pp.highly_variable_genes(b, flavor="seurat_v3", n_top_genes=N_HVG)
        genes = list(b.var_names[b.var["highly_variable"].to_numpy() | b.var_names.isin(list(mk))])
    E = lognorm(counts, var.get_indexer(genes))

    vmin, vmax = E.min(0), E.max(0)
    rng_safe = np.where(vmax > vmin, vmax - vmin, 1.0)
    off = E.mean(0) if ENC == "mean" else vmin
    Xn = E - off; Xn *= 2.0; Xn /= rng_safe

    present = [s for s in STAGES if s in set(stage)]
    if STAGE_FROM: present = present[present.index(STAGE_FROM):]
    rng = np.random.default_rng(SEED)
    snap_idx = []
    for s in present:
        i = np.flatnonzero(stage == s)
        snap_idx.append(i if len(i) <= CAP else rng.choice(i, CAP, replace=False))
    print(f"[{organ}] 细胞={len(stage)} 基因={len(genes)}(HVG {N_HVG} ∪ marker {len(mk)}) 各阶段={[len(i) for i in snap_idx]}")
    return dict(organ=organ, genes=genes, E=E, Xn=Xn, vmin=off, rng_safe=rng_safe, stage=stage, celltype=celltype,
                markers=mk_json, start_type=start_type, lineage=lineage, organ_name=organ_name,
                present=present, snap_idx=snap_idx)


def make_model(ctx, epochs, dev):
    present, D = ctx["present"], ctx["Xn"].shape[1]
    snaps_np = [ctx["Xn"][i] for i in ctx["snap_idx"]]
    dts = [DAYS[present[k + 1]] - DAYS[present[k]] for k in range(len(present) - 1)]
    d0 = snaps_np[present.index("CS14-15") if "CS14-15" in present else 0]; gm = d0 @ d0.T; sq = np.diag(gm)
    rms = float(np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * gm, 0, None)[np.triu_indices(len(d0), 1)].mean()))
    conf_net = dict(dtype="double", problem_dim=D, depth=3, width=64, activation="gelu", seed=SEED, memory=0, device=dev)
    conf_train = dict(seed=SEED, dtype="double", device=dev, epochs=epochs, batch_size=256,
        learning_rate=5e-4, optimizer="adam", scheduler="cosine", verbose=max(1, epochs // 10),
        sg_pairing=256, sg_weight=1.0, mass_weight=0.0, fr_weight=0.0, g_reg_weight=0.0,
        g_substep_days=1.0, g_substep_max=8, time_unit="carnegie_days", state_substeps=2,
        val_batches=5, grad_clip=0.0, geomloss_blur=0.065 * rms, geomloss_scaling=0.5,
        geomloss_backend="auto", geomloss_debias=True, geomloss_reach=0.65 * rms,
        save_path=str(ckpt(ctx["organ"], TAG)))
    net = osgnet(vmin=-np.ones(D), vmax=np.ones(D), tmin=-1.0, tmax=1.0, config=conf_net, multiscale=True)
    model = ODE_OSG_g_MultiStart(snaps_train=[torch.tensor(x) for x in snaps_np], dts=dts, osg_net=net,
                                 g_net=growth_net(conf_net), config=conf_train,
                                 counts=[int((ctx["stage"] == s).sum()) for s in present])
    model.action_config = {"weight": 0.01, "alpha": 1.0, "delta": 0.1, "warmup_frac": 0.0, "ramp_frac": 0.15}
    print(f"[{ctx['organ']}] D={D} stages={present} RMS(起始快照)={rms:.2f} blur={0.065 * rms:.2f} reach={0.65 * rms:.2f}")
    return model, snaps_np, dts, rms


def push(model, x, present, start="CS14-15"):
    m = model.state_substeps
    days, states = [DAYS[start]], [x.cpu().numpy()]
    with torch.no_grad():
        for k in range(present.index(start), len(present) - 1):
            h = (DAYS[present[k + 1]] - DAYS[present[k]]) / m
            for _ in range(m):
                x = model._osg_step(x, model._dt_to_norm(h)); days.append(days[-1] + h); states.append(x.cpu().numpy())
    return np.array(days), states


def main():
    global TAG, ENC, STAGE_FROM, GENES_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", nargs="+", default=["heart", "liver"])
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--enc", default=ENC, choices=["zero", "mean"])
    ap.add_argument("--stage-from", dest="stage_from", default=None, help="只用该阶段起的快照（肝正式模型 CS17）")
    ap.add_argument("--genes-file", dest="genes_file", default=None, help="显式基因名单；必须配对应的 --tag")
    args = ap.parse_args()
    TAG, ENC, STAGE_FROM, GENES_FILE = args.tag, args.enc, args.stage_from, args.genes_file
    torch.set_default_dtype(torch.float64); torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for organ in args.organ:
        ctx = prepare(organ)
        model, snaps_np, dts, rms = make_model(ctx, args.epochs, dev)
        ck = Path(model.save_path)
        pv = [torch.tensor(ot_pseudo_v(snaps_np[i], snaps_np[i + 1], dts[i], reg=0.1 * rms ** 2, reg_m=rms ** 2), device=dev)
              for i in range(len(snaps_np) - 1)]
        model.dir_config = dict(weight=1.0, pseudo_v=pv, delta=0.1)
        np.savez(ck / "norm_stats.npz", genes=np.array(ctx["genes"]), vmin=ctx["vmin"], rng_safe=ctx["rng_safe"])
        model.train(); model.save_hist()
        print(f"[{organ}] done → {ck}")


if __name__ == "__main__":
    main()
