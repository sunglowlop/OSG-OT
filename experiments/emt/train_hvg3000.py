import sys, argparse, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, anndata as ad, scipy.sparse as sp, torch

from osgot import osgnet, growth_net, ODE_OSG_g_MultiStart
from paths import EMT_H5AD, CKPT
from experiments.emt.common import LABELS, DTS, normalize_fit, split_tv, rms_pdist, ot_pseudo_v

torch.set_default_dtype(torch.float64)


def train_hvg(Xsub, Time, epochs, seed, dev, save_path, dir_weight=1.0, wfr=0.01, state_substeps=2,
              blur_coef=0.065, reach_coef=0.65, val_frac=0.0):
    N = Xsub.shape[1]
    Xn, stats = normalize_fit(Xsub)
    snaps = {lab: torch.tensor(Xn[Time == lab]) for lab in LABELS}
    tr, va = {}, {}
    for k, lab in enumerate(LABELS):
        if val_frac > 0:
            tr[lab], va[lab] = split_tv(snaps[lab], val_frac, seed + k)
        else:
            tr[lab], va[lab] = snaps[lab], snaps[lab]
    x0_tr, x0_va = tr["0d"], va["0d"]
    ck_tr = [tr[l] for l in LABELS[1:]]; ck_va = [va[l] for l in LABELS[1:]]
    n0 = x0_tr.shape[0]
    d_rms = rms_pdist(x0_tr.numpy())
    reach_abs, blur_abs = reach_coef * d_rms, blur_coef * d_rms
    conf_net = dict(dtype="double", problem_dim=N, depth=3, width=64, activation="gelu", seed=seed, memory=0, device=dev)
    conf_train = dict(seed=seed, dtype="double", device=dev, epochs=epochs,
                      batch_size=min(256, n0), learning_rate=5e-4, optimizer="adam",
                      scheduler="cosine", verbose=max(1, epochs // 10), sg_pairing=256, sg_weight=1.0,
                      mass_weight=0.0, fr_weight=0.0, g_reg_weight=0.0,
                      g_substep_days=0.2, g_substep_max=8, state_substeps=state_substeps,
                      val_batches=5, grad_clip=0.0,
                      geomloss_blur=blur_abs, geomloss_scaling=0.5, geomloss_backend="auto",
                      geomloss_debias=True, geomloss_reach=reach_abs,
                      save_path=str(save_path))
    osg = osgnet(vmin=-np.ones(N), vmax=np.ones(N), tmin=-1.0, tmax=1.0, config=conf_net, multiscale=True)
    snaps_tr = [x0_tr] + ck_tr; snaps_va = [x0_va] + ck_va
    model = ODE_OSG_g_MultiStart(snaps_train=snaps_tr, dts=DTS, osg_net=osg, g_net=growth_net(conf_net),
                                 config=conf_train, snaps_val=snaps_va, counts=[s.shape[0] for s in snaps_tr])
    if wfr > 0:
        model.action_config = {"weight": float(wfr), "alpha": 1.0, "delta": 0.1, "warmup_frac": 0.0, "ramp_frac": 0.15}
    if dir_weight > 0:
        pv_list = []
        for i in range(len(snaps_tr) - 1):
            X0 = snaps_tr[i].numpy(); X1 = snaps_tr[i + 1].numpy()
            pv = ot_pseudo_v(X0, X1, DTS[i], 0.1 * d_rms**2, d_rms**2)
            pv_list.append(torch.tensor(pv, device=model.device, dtype=torch.float64))
        model.dir_config = dict(weight=float(dir_weight), pseudo_v=pv_list, delta=0.1)
    np.savez(Path(save_path) / "norm_stats.npz", **stats)
    model.train(); model.save_hist()
    return model, stats, d_rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="hvg3000", help="checkpoint 目录名（checkpoints/emt/<name>）")
    ap.add_argument("--dir_weight", type=float, default=1.0)
    ap.add_argument("--wfr", type=float, default=0.01)
    ap.add_argument("--val_frac", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    A = ad.read_h5ad(str(EMT_H5AD))
    Xg = A.X.toarray() if sp.issparse(A.X) else np.asarray(A.X, float)
    Time = A.obs["Time"].astype(str).values
    save_path = CKPT / "emt" / args.name; save_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, stats, d_rms = train_hvg(Xg, Time, args.epochs, args.seed, args.device, save_path,
                                    dir_weight=args.dir_weight, wfr=args.wfr, val_frac=args.val_frac)
    h = model.hist[:, 0].numpy()
    print(f"[hvg3000] N={Xg.shape[1]} epochs={args.epochs} 耗时 {time.time()-t0:.0f}s | loss ep1={h[0]:.3f} 末={h[-1]:.3f} | RMS={d_rms:.3f} 存 {save_path}")


if __name__ == "__main__":
    main()
