import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns; sns.set_theme(style="white", context="talk", font_scale=0.8, font="Arial")
from paths import SIM_MAT, CKPT
from experiments.sim.common import load_scaled, DTS
from figures import figsave
torch.set_default_dtype(torch.float64)

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
SAVED_MODEL = CKPT / "sim" / "seed0"
DATA_NPZ = _HERE / "fig2a_veltraj_data.npz"
N_CELL = 30
STATE_SUBSTEPS = 2
DELTA = 0.1
ARR = 1.0
TIMES = np.array([0., 10., 20., 30., 40.])
TIME_COLORS = ["#B1B5BE", "#6ABEEC", "#637FAB", "#416095", "#36456A"]


def _load_osg():
    p = SAVED_MODEL / "osg_net"
    if not p.exists():
        raise FileNotFoundError(f"存盘 osg_net 不存在：{p}")
    return torch.load(p, map_location="cpu", weights_only=False).eval()


@torch.no_grad()
def _compute():
    snaps, scale, vmin = load_scaled(SIM_MAT)
    unscale = lambda xs: vmin[None, :] + (xs + 2.0) / scale[None, :]
    rng = np.random.default_rng(0)
    sub = rng.choice(snaps[0]["xs"].shape[0], min(N_CELL, snaps[0]["xs"].shape[0]), replace=False)
    osg = _load_osg()
    tmin, tmax = float(osg.tmin), float(osg.tmax)
    dtn_vel = 2 * (np.log10(DELTA) - 0.5 * (tmax + tmin)) / (tmax - tmin)
    m = STATE_SUBSTEPS
    dn_step = 2 * (np.log10(DTS[0] / m) - 0.5 * (tmax + tmin)) / (tmax - tmin)

    def vel_scaled(x):
        xt = torch.tensor(x)
        return ((osg(torch.cat([xt, torch.full((xt.shape[0], 1), dtn_vel)], -1)) - xt) / DELTA).numpy()

    pos_s = [snaps[0]["xs"][sub]]
    x = torch.tensor(pos_s[0])
    for _ in range(len(DTS)):
        for _i in range(m):
            x = osg(torch.cat([x, torch.full((x.shape[0], 1), dn_step)], -1))
        pos_s.append(x.numpy())
    pos_s = np.stack(pos_s)
    pred_traj = np.stack([unscale(p) for p in pos_s])
    vel_raw = np.stack([vel_scaled(p) / scale[None, :] for p in pos_s])
    np.savez(DATA_NPZ, pred_traj=pred_traj, vel_raw=vel_raw, times=TIMES)
    print(f"[fig2a] 出图数组已存 → {DATA_NPZ.name}（源模型 {SAVED_MODEL.name}，未训练）")
    return pred_traj, vel_raw, TIMES


def _tigon_axes(ax, pts, labels=("gene A", "gene B", "gene C"), pad=0.06):
    ax.set_axis_off()
    mn = pts.min(0); mx = pts.max(0); rng = mx - mn; rng[rng == 0] = 1.0
    lo = mn - pad * rng; hi = mx + pad * rng
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    o = lo
    for e, lab in zip([(hi[0], o[1], o[2]), (o[0], hi[1], o[2]), (o[0], o[1], hi[2])], labels):
        ax.quiver(o[0], o[1], o[2], e[0]-o[0], e[1]-o[1], e[2]-o[2],
                  color="black", arrow_length_ratio=0.05, linewidth=1.3)
        ax.text(e[0], e[1], e[2], "  " + lab, fontsize=11, color="black")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    if DATA_NPZ.exists() and not args.recompute:
        d = np.load(DATA_NPZ); pred_traj, vel_raw, times = d["pred_traj"], d["vel_raw"], d["times"]
        print(f"[fig2a] 直接读存盘数组 {DATA_NPZ.name}（不加载模型、不训练）")
    else:
        pred_traj, vel_raw, times = _compute()
    n = pred_traj.shape[1]

    csv = _HERE / "fig2a_veltraj_data.csv"
    rows = [{"time": float(times[k]), "cell": c,
             "gene_A": pred_traj[k, c, 0], "gene_B": pred_traj[k, c, 1], "gene_C": pred_traj[k, c, 2],
             "vel_A": vel_raw[k, c, 0], "vel_B": vel_raw[k, c, 1], "vel_C": vel_raw[k, c, 2]}
            for k in range(len(times)) for c in range(n)]
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"[fig2a] CSV → {csv.name}（{len(rows)} 行：位置 + 速度）")

    fig = plt.figure(figsize=(7.8, 6.6)); fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("white")
    for c in range(n):
        ax.plot(pred_traj[:, c, 0], pred_traj[:, c, 1], pred_traj[:, c, 2],
                "-", color="0.6", lw=0.6, alpha=0.5, zorder=1)
    for k in range(len(times)):
        ax.quiver(pred_traj[k, :, 0], pred_traj[k, :, 1], pred_traj[k, :, 2],
                  vel_raw[k, :, 0], vel_raw[k, :, 1], vel_raw[k, :, 2],
                  length=ARR, normalize=False, color="black", alpha=0.6, linewidth=0.7, zorder=2)
    for k in range(len(times)):
        ax.scatter(pred_traj[k, :, 0], pred_traj[k, :, 1], pred_traj[k, :, 2],
                   color=TIME_COLORS[k], s=22, alpha=0.9, edgecolors="none", depthshade=False, zorder=3)

    tips = np.concatenate([pred_traj.reshape(-1, 3),
                           (pred_traj + vel_raw * ARR).reshape(-1, 3)], 0)
    _tigon_axes(ax, tips)
    ax.view_init(elev=18, azim=15)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7,
                      markerfacecolor=TIME_COLORS[k], markeredgecolor="none", label=f"{int(times[k])}")
               for k in range(len(times))]
    ax.legend(handles=handles, title="time", fontsize=9, title_fontsize=10,
              loc="upper right", frameon=True, borderpad=0.6, handletextpad=0.3)

    fig.suptitle("Velocity and trajectory", fontsize=13)
    figsave.save(fig, "fig2a", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
