import sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import seaborn as sns; sns.set_theme(style="white", context="talk", font_scale=0.8, font="Arial")
matplotlib.rcParams["mathtext.fontset"] = "stixsans"
from paths import SIM_MAT, CKPT
from experiments.sim.common import load_scaled, SIM_T
from figures import figsave
torch.set_default_dtype(torch.float64)

_HERE = Path(__file__).resolve().parent; figsave.set_outdir(_HERE)
SAVED_MODEL = CKPT / "sim" / "seed0"
DATA_NPZ = _HERE / "fig2b_growth_data.npz"
T_TOTAL = 40.0
N_ARROW = 120
CMAP_G = LinearSegmentedColormap.from_list(
    "growth_orange", ["#F4E7D0", "#F4E5A8", "#F8C641", "#F8BE6C", "#F38E04"])


def _load_gnet():
    p = SAVED_MODEL / "g_net"
    if not p.exists():
        raise FileNotFoundError(f"存盘 g_net 不存在：{p}")
    return torch.load(p, map_location="cpu", weights_only=False).eval()


def _compute():
    snaps, scale, _ = load_scaled(SIM_MAT)
    g_net = _load_gnet()
    pos_raw, g_all, grad_raw, t_all = [], [], [], []
    for k, s in enumerate(snaps):
        t_norm = 2.0 * float(SIM_T[k]) / T_TOTAL - 1.0
        x = torch.tensor(s["xs"], requires_grad=True)
        g = g_net(x, t_norm)
        grad = torch.autograd.grad(g.sum(), x)[0].numpy()
        pos_raw.append(s["raw"]); g_all.append(g.detach().numpy())
        grad_raw.append(grad * scale[None, :])
        t_all.append(np.full(s["raw"].shape[0], SIM_T[k]))
    pos_raw = np.concatenate(pos_raw); g_all = np.concatenate(g_all)
    grad_raw = np.concatenate(grad_raw); t_all = np.concatenate(t_all)
    np.savez(DATA_NPZ, pos=pos_raw, g=g_all, grad=grad_raw, t=t_all)
    print(f"[fig2b] 出图数组已存 → {DATA_NPZ.name}（源 g_net {SAVED_MODEL.name}，未训练）"
          f" | g∈[{g_all.min():.3f},{g_all.max():.3f}]")
    return pos_raw, g_all, grad_raw, t_all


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
        d = np.load(DATA_NPZ); pos, g, grad, t = d["pos"], d["g"], d["grad"], d["t"]
        print(f"[fig2b] 直接读存盘数组 {DATA_NPZ.name}（不加载模型、不训练）| g∈[{g.min():.3f},{g.max():.3f}]")
    else:
        pos, g, grad, t = _compute()

    csv = _HERE / "fig2b_growth_data.csv"
    pd.DataFrame({"time": t, "gene_A": pos[:, 0], "gene_B": pos[:, 1], "gene_C": pos[:, 2],
                  "g": g, "gradg_A": grad[:, 0], "gradg_B": grad[:, 1], "gradg_C": grad[:, 2]}
                 ).to_csv(csv, index=False)
    print(f"[fig2b] CSV → {csv.name}（{len(g)} 行：pos + g + grad g + time）")

    fig = plt.figure(figsize=(7.8, 6.6)); fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor("white")
    cmap = CMAP_G; norm = Normalize(vmin=g.min(), vmax=g.max())
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=g, cmap=cmap, norm=norm,
               s=14, alpha=0.85, edgecolors="none", depthshade=False, zorder=2)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(pos), min(N_ARROW, len(pos)), replace=False)
    span = (pos.max(0) - pos.min(0)).max()
    gmax = np.linalg.norm(grad[sub], axis=1).max() + 1e-12
    garr = 0.15 * span / gmax
    ax.quiver(pos[sub, 0], pos[sub, 1], pos[sub, 2],
              grad[sub, 0], grad[sub, 1], grad[sub, 2],
              length=garr, normalize=False, color="red", alpha=0.7, linewidth=0.8, zorder=3)

    tips = np.concatenate([pos, pos[sub] + grad[sub] * garr], 0)
    _tigon_axes(ax, tips)
    ax.view_init(elev=18, azim=15)

    sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cax = fig.add_axes([0.86, 0.30, 0.022, 0.42])
    cb = fig.colorbar(sm, cax=cax); cb.set_label("growth  g", fontsize=10); cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    ax.set_position([0.0, 0.02, 0.82, 0.94])
    ax.legend(handles=[Line2D([0], [0], color="red", lw=2, label=r"$\nabla g$ (gradient)")],
              fontsize=9, loc="upper left")

    fig.suptitle("Growth and gradient of growth", fontsize=13)
    figsave.save(fig, "fig2b", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
