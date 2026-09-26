import os, sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy.io as sio
import torch

from osgot import osgnet, growth_net, ODE_OSG_g_Geomloss, ODE_OSG_g_MultiStart
from paths import EMT_MAT, CKPT
from experiments.emt.common import LABELS, DTS, normalize_fit, split_tv, rms_pdist, ot_pseudo_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="ae", help="ae=3维AE / X=3000维 HVG")
    ap.add_argument("--data", default=str(EMT_MAT), help="数据 .mat 路径")
    ap.add_argument("--name", default=None, help="checkpoint 目录名（checkpoints/emt/<name>）；默认 ae3 / hvg3000_ae-params")
    ap.add_argument("--no_norm", action="store_true", help="不做每轴归一化(PCA坐标已按自然方差缩放时用)")
    ap.add_argument("--reach", type=float, default=0.65, help="reach=RMS点距的比例(默认0.65→3D绝对≈0.5)")
    ap.add_argument("--blur", type=float, default=0.065, help="blur=RMS点距的比例(默认0.065→3D绝对≈0.05)")
    ap.add_argument("--abs", action="store_true", help="reach/blur 当绝对值(不按RMS缩放)")
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--val_frac", type=float, default=0.0, help="每时间点留出比例；默认 0=全部细胞训练（论文）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dir_weight", type=float, default=0.0, help=">0 开启 OT 伪速度方向监督；论文用 1.0")
    ap.add_argument("--dir_delta", type=float, default=8/24, help="单起点模式下方向项的割线步长(天)")
    ap.add_argument("--ot_reg", type=float, default=0.1, help="unbalanced Sinkhorn 熵正则(多起点全模型里 ×0d RMS²)")
    ap.add_argument("--ot_reg_m", type=float, default=1.0, help="unbalanced 边际 KL 松弛")
    ap.add_argument("--wfr", type=float, default=0.0, help="小系数显式 WFR 作用量 ∫(v²+αg²) 权重；论文用 0.01")
    ap.add_argument("--single_start", action="store_true", help="退回单起点 ODE_OSG_g_Geomloss(默认关：用多起点+m=2 全模型)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)

    mat = sio.loadmat(args.data)
    X = np.asarray(mat[args.field], dtype=np.float64)
    dim = X.shape[1]
    print(f"[emt] data={Path(args.data).name} field={args.field} dim={dim} 细胞={X.shape[0]}")

    if args.no_norm:
        Xn = X.copy()
        stats = dict(center=np.zeros(dim), rng_safe=2.0*np.ones(dim))
    else:
        Xn, stats = normalize_fit(X)

    tl = mat['time']
    clean = [str(t[0]).strip() if isinstance(t, (np.ndarray, list)) else str(t).strip() for t in tl.flatten()]
    idx = {lab: [i for i, t in enumerate(clean) if t == lab] for lab in LABELS}
    print(f"[emt] 各时间点细胞数: {[(lab, len(idx[lab])) for lab in LABELS]}")
    snaps = {lab: torch.tensor(Xn[idx[lab]]) for lab in LABELS}

    vf = args.val_frac
    tr, va = {}, {}
    for k, lab in enumerate(LABELS):
        if vf > 0:
            tr[lab], va[lab] = split_tv(snaps[lab], vf, args.seed + k)
        else:
            tr[lab], va[lab] = snaps[lab], snaps[lab]

    x0_tr, x0_va = tr["0d"], va["0d"]
    ck_tr = [tr[l] for l in LABELS[1:]]
    ck_va = [va[l] for l in LABELS[1:]]
    n0 = x0_tr.shape[0]
    mass_ratios = [c.shape[0]/n0 for c in ck_tr]
    print(f"[emt] 质量比(N_ckpt/N_0d): {[f'{r:.3f}' for r in mass_ratios]}")

    d_rms = rms_pdist(x0_tr.numpy())
    reach_abs = args.reach if args.abs else args.reach*d_rms
    blur_abs = args.blur if args.abs else args.blur*d_rms
    print(f"[emt] 0d RMS点距={d_rms:.3f} | reach={reach_abs:.3f} blur={blur_abs:.3f}")

    epochs = 15 if args.smoke else args.epochs
    bs = min(256, n0)
    name = args.name or (("ae3" if args.field == "ae" else f"{args.field}") + ("_smoke" if args.smoke else ""))
    save_path = CKPT / "emt" / name
    conf_net = dict(dtype="double", problem_dim=dim, depth=3, width=64,
                    activation="gelu", seed=args.seed, memory=0, device=args.device)
    conf_train = dict(
        seed=args.seed, dtype="double", device=args.device,
        epochs=epochs, batch_size=bs, learning_rate=5e-4,
        optimizer="adam", scheduler="cosine", verbose=max(1, epochs//10),
        sg_pairing=256, sg_weight=1.0,
        mass_weight=0.0, fr_weight=0.0, g_reg_weight=0.0,
        g_substep_days=0.2, g_substep_max=8, val_batches=5, grad_clip=0.0,
        state_substeps=(1 if args.single_start else 2),
        geomloss_blur=blur_abs, geomloss_scaling=0.5, geomloss_backend="auto",
        geomloss_debias=True, geomloss_reach=reach_abs,
        save_path=str(save_path),
    )
    os.makedirs(save_path, exist_ok=True)
    np.savez(save_path / "norm_stats.npz", **stats)

    osg = osgnet(vmin=-np.ones(dim), vmax=np.ones(dim), tmin=-1.0, tmax=1.0, config=conf_net, multiscale=True)
    g_net = growth_net(conf_net)
    FS = not args.single_start
    if FS:
        snaps_tr = [x0_tr] + ck_tr
        snaps_va = [x0_va] + ck_va
        model = ODE_OSG_g_MultiStart(
            snaps_train=snaps_tr, dts=DTS, osg_net=osg, g_net=g_net, config=conf_train,
            snaps_val=snaps_va, counts=[s.shape[0] for s in snaps_tr])
        print(f"[emt] 全模型: 多起点 ODE_OSG_g_MultiStart, m={conf_train['state_substeps']}, snaps={[s.shape[0] for s in snaps_tr]}")
    else:
        model = ODE_OSG_g_Geomloss(
            x0_train=x0_tr, checkpoints_train=ck_tr, dts=DTS,
            osg_net=osg, g_net=g_net, config=conf_train,
            x0_val=x0_va, checkpoints_val=ck_va, mass_ratios=mass_ratios)

    if args.dir_weight > 0 and FS:
        pv_list = []
        for i in range(len(snaps_tr) - 1):
            pv = ot_pseudo_v(snaps_tr[i].numpy(), snaps_tr[i + 1].numpy(),
                             DTS[i], args.ot_reg * d_rms**2, args.ot_reg_m * d_rms**2)
            pv_list.append(torch.tensor(pv, device=model.device, dtype=torch.float64))
        model.dir_config = dict(weight=float(args.dir_weight), pseudo_v=pv_list, delta=0.1)
        print(f"[emt][dir] 多起点 OT伪速度方向监督 λ={args.dir_weight} segs={len(pv_list)} 各段N={[p.shape[0] for p in pv_list]}")
    elif args.dir_weight > 0:
        X0r = X[idx["0d"]]; X1r = X[idx["8h"]]
        pv_full = ot_pseudo_v(X0r, X1r, args.dir_delta, args.ot_reg, args.ot_reg_m)
        g0 = torch.Generator(); g0.manual_seed(int(args.seed + 0))
        perm0 = torch.randperm(len(idx["0d"]), generator=g0)
        ntr0 = max(1, min(len(idx["0d"]) - 1, int(round((1 - vf) * len(idx["0d"])))))
        pv_tr = pv_full if vf == 0 else pv_full[perm0[:ntr0].numpy()]
        assert pv_tr.shape[0] == x0_tr.shape[0], (pv_tr.shape, tuple(x0_tr.shape))
        model.dir_config = dict(
            weight=args.dir_weight, delta=args.dir_delta,
            scale=torch.tensor(2.0 / stats["rng_safe"], device=model.device, dtype=torch.float64),
            vmin=torch.tensor(stats.get("vmin", np.zeros(dim)), device=model.device, dtype=torch.float64),
            pseudo_v=torch.tensor(pv_tr, device=model.device, dtype=torch.float64),
        )
        print(f"[emt][dir] 单起点 OT伪速度方向监督 λ={args.dir_weight} δ={args.dir_delta:.3f}天")

    if args.wfr > 0:
        model.action_config = {"weight": float(args.wfr), "alpha": 1.0, "delta": 0.1, "warmup_frac": 0.0, "ramp_frac": 0.15}
        print(f"[emt][wfr] 显式 WFR 作用量 λ_wfr={args.wfr}")

    model.train(); model.save_hist()

    with torch.no_grad():
        x0all = torch.tensor(Xn[idx["0d"]], device=model.device)
        g0 = model.g_net(x0all, model._t_to_norm(0.0)).cpu().numpy()
    print(f"\n[emt] 0d 上 g: mean={g0.mean():.4f} std={g0.std():.4f} >0占比={np.mean(g0>0)*100:.1f}%")
    print(f"[emt] 模型存于: {save_path}")


if __name__ == "__main__":
    main()
