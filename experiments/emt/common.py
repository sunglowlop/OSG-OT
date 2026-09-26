import numpy as np
import torch

LABELS = ["0d", "8h", "1d", "3d", "7d"]
DTS = [8 / 24, 16 / 24, 2.0, 4.0]
T_TOTAL = 7.0


def normalize_fit(X, mode="mean"):
    vmin = X.min(0); vmax = X.max(0)
    rng = vmax - vmin
    rng_safe = np.where(rng > 0, rng, 1.0)
    if mode == "zero":
        center = vmin
    elif mode == "mean":
        center = X.mean(0)
    elif mode == "legacy":
        center = np.where(rng > 0, 0.5 * (vmin + vmax), vmin)
    else:
        raise ValueError(mode)
    Xn = 2.0 * (X - center) / rng_safe
    lo = 2.0 * (vmin - center) / rng_safe
    return Xn, dict(vmin=vmin, vmax=vmax, center=center, rng_safe=rng_safe, lo=lo, mode=mode)


def split_tv(x, val_frac, seed):
    n = x.shape[0]; g = torch.Generator(); g.manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    ntr = max(1, min(n-1, int(round((1-val_frac)*n))))
    return x[perm[:ntr]], x[perm[ntr:]]


def rms_pdist(P, seed=0):
    P = np.asarray(P); rng = np.random.default_rng(seed)
    if len(P) > 500:
        P = P[rng.choice(len(P), 500, replace=False)]
    G = P @ P.T; sq = np.diag(G)
    D2 = np.clip(sq[:, None] + sq[None, :] - 2*G, 0, None)
    iu = np.triu_indices(len(P), 1)
    return float(np.sqrt(D2[iu].mean()))


def ot_pseudo_v(X0, X1, dt, reg=0.1, reg_m=1.0):
    import ot as pot
    X0 = np.asarray(X0, float); X1 = np.asarray(X1, float)
    a = np.ones(len(X0)) / len(X0); b = np.ones(len(X1)) / len(X1)
    M = pot.dist(X0, X1)
    G = pot.unbalanced.sinkhorn_unbalanced(a, b, M, reg, reg_m, numItermax=2000)
    bary = (G @ X1) / (G.sum(1, keepdims=True) + 1e-12)
    return (bary - X0) / dt
