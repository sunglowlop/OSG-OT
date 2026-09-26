import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, anndata as ad, torch
import warnings; warnings.filterwarnings("ignore")

from osgot import osgnet, growth_net, ODE_OSG_g_MultiStart
from paths import HESTA_RAW
from experiments.hesta.common import (DAYS, STAGES, CAP, SEED, N_HVG, CTS, CCOL, FIGDIR, RAW_H5AD,
                          figdir, figname, stage_label, celltype_of, derived, ckpt, ot_pseudo_v)

RAW = HESTA_RAW
multi = derived


def prep(organ, ncomp):
    import scanpy as sc
    a = ad.read_h5ad(RAW_H5AD[organ]); a.var_names_make_unique()
    a.X = a.layers["counts"].copy()
    sub = a.obs["substructure"].astype(str)
    ct = celltype_of(organ, sub)
    assert not ct.isna().any(), f"有 substructure 没映射: {sorted(set(sub[ct.isna()]))}"
    xy = np.array([list(map(float, c.split("_")[-1].split("x"))) for c in a.obs["cellid"].astype(str)])
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG)
    ah = a[:, a.var.highly_variable].copy(); sc.pp.scale(ah, max_value=10)
    sc.tl.pca(ah, n_comps=ncomp, random_state=SEED)
    Z = np.asarray(ah.obsm["X_pca"], dtype=np.float64)
    out = derived(organ); out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"Z{organ}_pca{ncomp}.npy", Z)
    meta = pd.DataFrame(dict(stage=a.obs["stage"].astype(str).to_numpy(), sample=a.obs["sample"].astype(str).to_numpy(),
                             substructure=sub.to_numpy(), celltype=ct.to_numpy(), x=xy[:, 0], y=xy[:, 1]), index=a.obs_names)
    meta.to_csv(out / f"{organ}_lowd_meta.csv")
    vr = ah.uns["pca"]["variance_ratio"]
    print(f"[{organ}] {a.n_obs} bin  PCA{ncomp} 解释方差 {vr.round(3).tolist()} 累计 {vr.sum():.3f}")
    print(pd.crosstab(meta.celltype, meta.stage)[[s for s in STAGES if s in set(meta.stage)]].to_string())
    return Z, meta


def prepare(organ, ncomp):
    meta = pd.read_csv(derived(organ) / f"{organ}_lowd_meta.csv", index_col=0)
    Z = np.load(derived(organ) / f"Z{organ}_pca{ncomp}.npy").astype(np.float64)
    assert len(meta) == len(Z)
    return dict(Z=Z, stage=meta.stage.to_numpy(), celltype=meta.celltype.to_numpy(), sample=meta["sample"].to_numpy(),
                xy=meta[["x", "y"]].to_numpy(), cellid=meta.index.to_numpy(), cts=CTS[organ])


def make_model(organ, snaps, dts, Zdim, rms, dev, epochs, tag):
    conf_net = dict(dtype="double", problem_dim=Zdim, depth=3, width=64, activation="gelu", seed=SEED, memory=0, device=dev)
    conf_train = dict(seed=SEED, dtype="double", device=dev, epochs=epochs, batch_size=256,
        learning_rate=5e-4, optimizer="adam", scheduler="cosine", verbose=max(1, epochs // 6),
        sg_pairing=256, sg_weight=1.0, mass_weight=0.0, fr_weight=0.0, g_reg_weight=0.0,
        g_substep_days=1.0, g_substep_max=8, time_unit="carnegie_days", state_substeps=2,
        val_batches=5, grad_clip=0.0, geomloss_blur=0.065 * rms, geomloss_scaling=0.5,
        geomloss_backend="auto", geomloss_debias=True, geomloss_reach=0.65 * rms,
        save_path=str(ckpt(organ, tag)))
    net = osgnet(vmin=-np.ones(Zdim), vmax=np.ones(Zdim), tmin=-1.0, tmax=1.0, config=conf_net, multiscale=True)
    m = ODE_OSG_g_MultiStart(snaps_train=snaps, dts=dts, osg_net=net, g_net=growth_net(conf_net), config=conf_train)
    m.action_config = {"weight": 0.01, "alpha": 1.0, "delta": 0.1, "warmup_frac": 0.0, "ramp_frac": 0.15}
    return m


def snapshots(ctx):
    Z, stage = ctx["Z"], ctx["stage"]
    present = [s for s in STAGES if s in set(stage)]
    rng = np.random.default_rng(SEED)
    idx = []
    for s in present:
        i = np.flatnonzero(stage == s)
        idx.append(i if len(i) <= CAP else np.sort(rng.choice(i, CAP, replace=False)))
    used = np.concatenate(idx)
    lo, hi = Z[used].min(0), Z[used].max(0); cen = 0.5 * (lo + hi); span = np.where(hi > lo, hi - lo, 1.0)
    Zn = 2.0 * (Z - cen) / span
    return present, idx, Zn


def _rms(d0):
    gm = d0 @ d0.T; sq = np.diag(gm)
    return float(np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * gm, 0, None)[np.triu_indices(len(d0), 1)].mean()))


def train(organ, ncomp, epochs, dev):
    ctx = prepare(organ, ncomp)
    present, idx, Zn = snapshots(ctx)
    snaps_np = [Zn[i] for i in idx]
    dts = [DAYS[present[k + 1]] - DAYS[present[k]] for k in range(len(present) - 1)]
    rms = _rms(snaps_np[present.index("CS14-15")])
    pv = [torch.tensor(ot_pseudo_v(snaps_np[i], snaps_np[i + 1], dts[i]), device=dev) for i in range(len(snaps_np) - 1)]
    torch.manual_seed(SEED)
    model = make_model(organ, [torch.tensor(x) for x in snaps_np], dts, ncomp, rms, dev, epochs, f"lowd{ncomp}")
    model.counts = [int(np.sum(ctx["stage"] == s)) for s in present]
    model.dir_config = dict(weight=1.0, pseudo_v=pv, delta=0.1)
    print(f"[{organ}] stages={present} 每阶段 bin={[len(i) for i in idx]} 目标质量={model.counts} RMS(CS14-15)={rms:.3f}")
    print(f"[{organ}] 训练 {epochs}ep on {dev} → {model.save_path}", flush=True)
    model.train(); model.save_hist()
    print(f"[{organ}] done")


def load_model(organ, ncomp, dev):
    ctx = prepare(organ, ncomp)
    present, idx, Zn = snapshots(ctx)
    snaps_np = [Zn[i] for i in idx]
    dts = [DAYS[present[k + 1]] - DAYS[present[k]] for k in range(len(present) - 1)]
    rms = _rms(snaps_np[present.index("CS14-15")])
    model = make_model(organ, [torch.tensor(x) for x in snaps_np], dts, ncomp, rms, dev, 1, f"lowd{ncomp}")
    ck = Path(model.save_path)
    model.osg_net = torch.load(ck / "osg_net", map_location=dev, weights_only=False).eval()
    model.g_net = torch.load(ck / "g_net", map_location=dev, weights_only=False).eval()
    return model, ctx, present, idx, Zn


def push(model, x, present, start="CS14-15"):
    m = model.state_substeps
    days, states = [DAYS[start]], [x.cpu().numpy()]
    with torch.no_grad():
        for k in range(present.index(start), len(present) - 1):
            h = (DAYS[present[k + 1]] - DAYS[present[k]]) / m
            for _ in range(m):
                x = model._osg_step(x, model._dt_to_norm(h)); days.append(days[-1] + h); states.append(x.cpu().numpy())
    return np.array(days), states


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", nargs="+", default=["heart", "liver"])
    ap.add_argument("--ncomp", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for organ in args.organ:
        if not args.train_only:
            prep(organ, args.ncomp)
        if not args.prep_only:
            train(organ, args.ncomp, args.epochs, dev)
