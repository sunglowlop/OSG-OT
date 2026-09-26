import numpy as np, torch
from experiments.emt.common import DTS
M = 2

BOUNDARY_IDX = [0, 2, 4, 6, 8]


def stepwise(osg, x0):
    tmin, tmax = float(osg.tmin), float(osg.tmax)
    dn = lambda d: 2 * (np.log10(d) - 0.5 * (tmax + tmin)) / (tmax - tmin)
    xs, ts, x, t = [x0.numpy()], [0.0], x0, 0.0
    with torch.no_grad():
        for D in DTS:
            for _ in range(M):
                x = osg(torch.cat([x, torch.full((x.shape[0], 1), dn(D / M))], -1))
                t += D / M; xs.append(x.numpy()); ts.append(t)
    return np.array(ts), np.stack(xs)
