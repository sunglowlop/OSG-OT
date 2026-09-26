import sys, os, io, contextlib, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np, torch, ot, pandas as pd, scipy.io as sio
torch.set_default_dtype(torch.float64)
from osgot import osgnet, growth_net, ODE_OSG_g_MultiStart
from paths import SIM_MAT, BASELINES, CKPT, SIM_RESULTS
from experiments.sim.common import rms_pdist, rhs, ode_traj, load_scaled, DELTA

SIM = SIM_MAT
BDIR = BASELINES
MODEL_DIR = CKPT / "sim"
RES = SIM_RESULTS
DT = 10.0
N_SEED = int(os.environ.get("FB_NSEED", 5))
EPOCHS = int(os.environ.get("FB_EPOCHS", 500))
HALF = 2.0
T_EVAL = np.arange(0.0, 40.0 + 1e-9, 2.0)
STEP_EVAL = [int(round(t / 0.2)) for t in T_EVAL]
T_TRAIN_GRID = np.arange(0.0, 40.0 + 1e-9, 5.0)


def ot_pseudo_v_full_multi(snaps, reg=0.1, reg_m=1.0):
    out = []
    for i in range(len(snaps) - 1):
        X0, X1 = snaps[i]['raw'], snaps[i + 1]['raw']
        a = np.ones(len(X0)) / len(X0); b = np.ones(len(X1)) / len(X1)
        G = ot.unbalanced.sinkhorn_unbalanced(a, b, ot.dist(X0, X1), reg, reg_m, numItermax=2000)
        bary = (G @ X1) / (G.sum(1, keepdims=True) + 1e-12)
        out.append((bary - X0) / DT)
    return out


def make_model(snaps, seed, dev, epochs, save_path):
    snaps_tr = [torch.tensor(s['xs']) for s in snaps]
    x0 = snaps_tr[0]
    d_rms = rms_pdist(x0.numpy())
    conf_net = dict(dtype="double", problem_dim=3, depth=3, width=64, activation="gelu", seed=seed, memory=0, device=dev)
    conf_train = dict(seed=seed, dtype="double", device=dev, epochs=epochs, batch_size=min(256, x0.shape[0]),
        learning_rate=5e-4, optimizer="adam", scheduler="cosine", verbose=0, sg_pairing=256, sg_weight=1.0,
        mass_weight=0.0, fr_weight=0.0, g_reg_weight=0.0, g_substep_days=2.0, g_substep_max=8,
        state_substeps=2, val_batches=5, grad_clip=0.0, geomloss_blur=0.065 * d_rms, geomloss_scaling=0.5,
        geomloss_backend="auto", geomloss_debias=True, geomloss_reach=0.65 * d_rms, save_path=str(save_path))
    osg = osgnet(vmin=-HALF * np.ones(3), vmax=HALF * np.ones(3), tmin=-1.0, tmax=1.5, config=conf_net, multiscale=True)
    g_net = growth_net(conf_net)
    model = ODE_OSG_g_MultiStart(snaps_train=snaps_tr, dts=[DT] * 4, osg_net=osg, g_net=g_net, config=conf_train,
                                 snaps_val=snaps_tr, counts=[s.shape[0] for s in snaps_tr])
    return model, d_rms


def train_full(snaps, scale, seed, dev, epochs, pv_multi):
    model, d_rms = make_model(snaps, seed, dev, epochs, MODEL_DIR / f"seed{seed}")
    sc = np.asarray(scale)
    pv_list = [torch.tensor(np.asarray(pv_multi[i]) * sc[None, :], device=dev, dtype=torch.float64) for i in range(4)]
    model.dir_config = dict(weight=2.0, pseudo_v=pv_list, delta=DELTA)
    model.action_config = {"weight": 0.01, "alpha": 1.0, "delta": DELTA, "warmup_frac": 0.0, "ramp_frac": 0.15}
    with contextlib.redirect_stdout(io.StringIO()):
        model.train()
    return model, d_rms


def load_saved(snaps, seed, dev, path):
    model, _ = make_model(snaps, seed, dev, 1, path)
    model.osg_net = torch.load(Path(path) / "osg_net", map_location=dev, weights_only=False).eval()
    model.g_net = torch.load(Path(path) / "g_net", map_location=dev, weights_only=False).eval()
    model.tmin, model.tmax = float(model.osg_net.tmin), float(model.osg_net.tmax)
    return model


@torch.no_grad()
def rollout_grid(model, x0_scaled, t_grid):
    dev = model.device
    x = torch.tensor(x0_scaled, device=dev)
    logm = torch.zeros(x.shape[0], device=dev)
    xs, lms = [x.clone()], [logm.clone()]
    g_prev = model.g_net(x, model._t_to_norm(float(t_grid[0])))
    for k in range(1, len(t_grid)):
        h = float(t_grid[k] - t_grid[k - 1])
        x = model._osg_step(x, model._dt_to_norm(h))
        g_now = model.g_net(x, model._t_to_norm(float(t_grid[k])))
        logm = logm + 0.5 * h * (g_prev + g_now)
        g_prev = g_now
        xs.append(x.clone()); lms.append(logm.clone())
    return torch.stack(xs).cpu().numpy(), torch.stack(lms).cpu().numpy()


@torch.no_grad()
def rollout_train_grid(model, x0_scaled, t_eval):
    dev = model.device
    xs_node, lm_node = rollout_grid(model, x0_scaled, T_TRAIN_GRID)
    xs, lms = [], []
    for t in t_eval:
        k = int(np.searchsorted(T_TRAIN_GRID, t, side="right") - 1)
        h = float(t - T_TRAIN_GRID[k])
        if h == 0:
            xs.append(xs_node[k]); lms.append(lm_node[k]); continue
        xk = torch.tensor(xs_node[k], device=dev); lk = torch.tensor(lm_node[k], device=dev)
        x = model._osg_step(xk, model._dt_to_norm(h))
        g0 = model.g_net(xk, model._t_to_norm(float(T_TRAIN_GRID[k]))); g1 = model.g_net(x, model._t_to_norm(float(t)))
        xs.append(x.cpu().numpy()); lms.append((lk + 0.5 * h * (g0 + g1)).cpu().numpy())
    return np.stack(xs), np.stack(lms)


@torch.no_grad()
def velocity_raw(model, x_scaled, scale):
    X = torch.tensor(x_scaled, device=model.device)
    v = ((model._osg_step(X, model._dt_to_norm(DELTA)) - X) / DELTA).cpu().numpy()
    return v / np.asarray(scale)[None, :]


def eval_tigon_protocol(model, snaps, scale, vmin, sim_steps):
    sc = np.asarray(scale)
    x0_raw = snaps[0]['raw']; x0_s = snaps[0]['xs']
    trans0 = snaps[0]['C'] < 1.0
    unscale = lambda xs: vmin[None, :] + (xs + HALF) / sc[None, :]
    to_scaled = lambda xr: (xr - vmin[None, :]) * sc[None, :] - HALF

    x_true = np.stack([x0_raw] + ode_traj(x0_raw, list(T_EVAL)))
    xs, logm = rollout_train_grid(model, x0_s, T_EVAL)
    x_pred = np.stack([unscale(x) for x in xs])
    m = np.exp(logm)

    v_true = np.stack([rhs(xt) for xt in x_true])
    v_pred = np.stack([velocity_raw(model, to_scaled(xt), scale) for xt in x_true])
    vp, vt = v_pred.reshape(-1, 3), v_true.reshape(-1, 3)
    cos = np.sum(vp * vt, 1) / (np.linalg.norm(vp, axis=1) * np.linalg.norm(vt, axis=1) + 1e-12)
    mag = np.linalg.norm(vt, axis=1)
    r_pred = m[:, trans0].sum(1) / (m[:, ~trans0].sum(1) + 1e-12)
    r_true = np.array([(sim_steps[s][:, 2] < 1).sum() / max(1, (sim_steps[s][:, 2] >= 1).sum()) for s in STEP_EVAL])
    return dict(vel_mse_ode=float(np.mean(np.sum((v_pred - v_true) ** 2, axis=2))),
                cos_w_ode=float(np.sum(mag * cos) / np.sum(mag)),
                traj_mse_ode=float(np.mean(np.sum((x_pred - x_true) ** 2, axis=2))),
                ratio_mse=float(np.mean((r_pred - r_true) ** 2)))


def _line(seed, r):
    return f"  seed{seed}: velocity {r['vel_mse_ode']:.6f}  cos_w {r['cos_w_ode']:.3f}  trajectory {r['traj_mse_ode']:.5f}  growth {r['ratio_mse']:.5f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-train", action="store_true"); args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    snaps, scale, vmin = load_scaled(SIM)
    Xc = sio.loadmat(str(SIM))['X'].ravel(); sim_steps = {s: np.asarray(Xc[s], float) for s in STEP_EVAL}
    pv_multi = ot_pseudo_v_full_multi(snaps)
    MODEL_DIR.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    label = "osgot"
    print(f"[sim] device={dev} | box=[-{HALF:g},{HALF:g}] RMS(t0)={rms_pdist(snaps[0]['xs']):.3f} | "
          f"train=all cells {[s['raw'].shape[0] for s in snaps]} | eval=TIGON eq.(3)-(6) N=400 K=21 | n={N_SEED} ep={EPOCHS}", flush=True)

    rows = []
    for seed in range(N_SEED):
        if args.no_train and (MODEL_DIR / f"seed{seed}" / "osg_net").exists():
            m = load_saved(snaps, seed, dev, MODEL_DIR / f"seed{seed}")
        else:
            m, _ = train_full(snaps, scale, seed, dev, EPOCHS, pv_multi)
        r = eval_tigon_protocol(m, snaps, scale, vmin, sim_steps)
        rows.append(dict(model=label, seed=seed, **r))
        print(_line(seed, r), flush=True)

    df = pd.DataFrame(rows); df.to_csv(RES / "per_seed.csv", index=False)
    num = [c for c in df.columns if c not in ("model", "seed")]

    panel = {"fig_2h.csv": "velocity", "fig_2i.csv": "growth", "Supplementary_Fig_1f.csv": "trajectory"}
    long_rows = []
    for csv_name, metric in panel.items():
        b = pd.read_csv(BDIR / csv_name)
        for _, r in b.iterrows():
            long_rows.append(dict(method=str(r["Method"]).replace("Balacned", "Balanced"), mse=float(r["MSE"]), metric=metric))
    ours = df[df.model == label]
    for col, metric in [("vel_mse_ode", "velocity"), ("ratio_mse", "growth"), ("traj_mse_ode", "trajectory")]:
        for v in ours[col].values:
            long_rows.append(dict(method="OSG-OT", mse=float(v), metric=metric))
    pd.DataFrame(long_rows).to_csv(RES / "bench_long.csv", index=False)

    print("\n===== mean ± std over seeds =====", flush=True)
    print(ours[num].agg(["mean", "std"]).T.to_string(), flush=True)
    print(f"\n[saved] {RES} (per_seed.csv, bench_long.csv)", flush=True)


if __name__ == "__main__":
    main()
