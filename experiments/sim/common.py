import numpy as np
import scipy.io as sio

D1 = D2 = D3 = 0.4; C1 = 0.5; C2 = 1.0; C3 = 1.0; SIGNAL = 0.8; M1 = M2 = M3 = 1.0; B3 = 10.0
SIM_STEPS = [0, 50, 100, 150, 200]
SIM_T = [0., 10., 20., 30., 40.]
DTS = [10., 10., 10., 10.]
DELTA = 0.1


def rhs(X):
    A, B, C = X[:, 0], X[:, 1], X[:, 2]
    den = 1.0 + C1 * A**2 + C2 * B**2 + B3 * C**2 + SIGNAL
    return np.stack([M1 * (C1 * A**2 + SIGNAL) / den - D1 * A,
                     M2 * (C2 * B**2 + SIGNAL) / den - D2 * B,
                     M3 * C3 * C**2 / (1 + C3 * C**2) - D3 * C], axis=1)


def rms_pdist(P, seed=0):
    rng = np.random.default_rng(seed)
    if len(P) > 500: P = P[rng.choice(len(P), 500, replace=False)]
    G = P @ P.T; sq = np.diag(G); D2 = np.clip(sq[:, None] + sq[None, :] - 2 * G, 0, None)
    return float(np.sqrt(D2[np.triu_indices(len(P), 1)].mean()))


def load_scaled(sim_path, box=4.0):
    m = sio.loadmat(str(sim_path)); Xc = m['X'].ravel()
    raw = [np.asarray(Xc[s], float) for s in SIM_STEPS]
    allp = np.concatenate(raw); vmin = allp.min(0); vmax = allp.max(0); rng = vmax - vmin
    scale = box / rng
    sc = lambda x: box * (x - vmin) / rng - box / 2.0
    snaps = [dict(raw=r, xs=sc(r), C=r[:, 2]) for r in raw]
    return snaps, scale, vmin


def ode_traj(x0_raw, t_targets, dt=0.1):
    x = x0_raw.copy()
    rec = {int(round(t / dt)): None for t in t_targets[1:]}
    out = []
    nsteps = int(round(t_targets[-1] / dt))
    for step in range(1, nsteps + 1):
        k1 = rhs(x); k2 = rhs(x + 0.5 * dt * k1); k3 = rhs(x + 0.5 * dt * k2); k4 = rhs(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if step in rec:
            out.append(x.copy())
    return out
