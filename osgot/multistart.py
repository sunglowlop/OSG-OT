import os
import torch
from time import time
from .trainer import ODE_OSG_g_Geomloss
from .utils import get_schedule


class ODE_OSG_g_MultiStart(ODE_OSG_g_Geomloss):
    def __init__(self, snaps_train, dts, osg_net, g_net, config,
                 snaps_val=None, counts=None):
        sv = snaps_val if snaps_val is not None else snaps_train
        super().__init__(x0_train=snaps_train[0], checkpoints_train=snaps_train[1:],
                         dts=dts, osg_net=osg_net, g_net=g_net, config=config,
                         x0_val=sv[0], checkpoints_val=sv[1:], mass_ratios=None)
        self.snaps = [s.to(torch.float64) for s in snaps_train]
        self.snaps_val = [s.to(torch.float64) for s in sv]
        self.counts = list(counts) if counts is not None else [s.shape[0] for s in self.snaps]
        self.scheduler = get_schedule(self.optimizer, config["scheduler"], self.nepochs, self.bsize, self.bsize)

    def _rollout_from(self, x_batch, start_i):
        if self.state_substeps > 1:
            return self._rollout_from_composed(x_batch, start_i)
        x = x_batch
        N = x.shape[0]
        w = torch.ones(N, device=x.device, dtype=x.dtype) / N
        states, g_traces = [], []
        for k in range(start_i, self.K):
            dt_real, dt_norm = self.dts_real[k], self.dts_norm[k]
            n = int(round(dt_real / self.g_substep_days)); n = max(1, min(self.g_substep_max, n))
            h = dt_real / n; t0 = self.t_start[k]; w_k = w
            gs = []
            for j in range(n + 1):
                tau = j * h
                if j == 0:
                    x_j = x
                elif j == n:
                    x_j = self._osg_step(x, dt_norm)
                else:
                    x_j = self._osg_step(x, self._dt_to_norm(tau))
                gs.append((self.g_net(x_j, self._t_to_norm(t0 + tau)), x_j))
            S = 0.5 * gs[0][0] + 0.5 * gs[n][0]
            for j in range(1, n):
                S = S + gs[j][0]
            S = S * h
            w = w_k * torch.exp(S); x = gs[n][1]
            states.append((x, w))
            for j in range(n + 1):
                wt = (0.5 * h) if (j == 0 or j == n) else h
                g_traces.append((gs[j][0], w_k, wt, gs[j][1]))
        return states, g_traces

    def _rollout_from_composed(self, x_batch, start_i):
        m = self.state_substeps
        x = x_batch
        N = x.shape[0]
        w = torch.ones(N, device=x.device, dtype=x.dtype) / N
        states, g_traces = [], []
        for k in range(start_i, self.K):
            dt_real = self.dts_real[k]
            h = dt_real / m
            h_norm = self._dt_to_norm(h)
            t0 = self.t_start[k]; w_k = w
            gs = [(self.g_net(x, self._t_to_norm(t0)), x)]
            xc = x
            for i in range(1, m + 1):
                xc = self._osg_step(xc, h_norm)
                gs.append((self.g_net(xc, self._t_to_norm(t0 + i * h)), xc))
            S = 0.5 * gs[0][0] + 0.5 * gs[m][0]
            for i in range(1, m):
                S = S + gs[i][0]
            S = S * h
            w = w_k * torch.exp(S); x = gs[m][1]
            states.append((x, w))
            for i in range(m + 1):
                wt = (0.5 * h) if (i == 0 or i == m) else h
                g_traces.append((gs[i][0], w_k, wt, gs[i][1]))
        return states, g_traces

    def train(self):
        self.summary()
        print("[multistart] 多起点重建：每 epoch 对每个起点滚到所有更晚检查点")
        opt = self.optimizer
        self.hist = torch.full((self.nepochs, 1), float("nan"))
        start = time()
        for ep in range(self.nepochs):
            self.osg_net.train(); self.g_net.train()
            tot, nb = 0.0, 0
            for start_i in range(self.K):
                src = self.snaps[start_i].to(self.device)
                idx = torch.randperm(src.shape[0])[:self.bsize]
                xx = src[idx]
                states, g_traces = self._rollout_from(xx, start_i)
                ot = 0.0
                for off, (p_x, p_w) in enumerate(states):
                    tgt_i = start_i + 1 + off
                    tgt = self.snaps[tgt_i].to(self.device)
                    target_mass = self.counts[tgt_i] / self.counts[start_i]
                    sl, _ = self._ot_at_checkpoint(p_x, p_w, tgt, target_mass)
                    ot = ot + sl
                ot = ot / max(1, len(states))
                loss = ot + self.sg_weight * self._gdsg_loss() \
                       + self.sobolev_weight * self._sobolev_loss(xx)

                _dc = getattr(self, "dir_config", None)
                if _dc and _dc.get("weight", 0.0) > 0 and start_i < self.K:
                    _d = float(_dc["delta"]) if _dc.get("delta") else self.dts_real[start_i]
                    _vp = (self._osg_step(xx, self._dt_to_norm(_d)) - xx) / _d
                    _vt = _dc["pseudo_v"][start_i][idx].to(self.device)
                    _cos = torch.nn.functional.cosine_similarity(_vp, _vt, dim=1)
                    _mag = _vt.norm(dim=1)
                    loss = loss + _dc["weight"] * (_mag * (1.0 - _cos)).sum() / (_mag.sum() + 1e-12)

                _sc = getattr(self, "spread_config", None)
                if _sc and _sc.get("weight", 0.0) > 0:
                    _sl = 0.0
                    for _off, (_px, _pw) in enumerate(states):
                        _tgt = self.snaps[start_i + 1 + _off].to(self.device)
                        _pv = _px.var(dim=0).sum()
                        _tv = _tgt.var(dim=0).sum()
                        _sl = _sl + torch.relu(_tv - _pv) / (_tv + 1e-12)
                    loss = loss + _sc["weight"] * _sl / max(1, len(states))

                _spc = getattr(self, "spatial_config", None)
                if _spc and _spc.get("weight", 0.0) > 0 and start_i < self.K:
                    _edges = _spc["edges"][start_i]
                    if _edges is not None and _edges.shape[0] > 0:
                        _e = _edges[torch.randperm(_edges.shape[0])[:self.bsize]].to(self.device)
                        _dd = self.dts_real[start_i]
                        _xi = src[_e[:, 0]]; _xj = src[_e[:, 1]]
                        _vi = (self._osg_step(_xi, self._dt_to_norm(_dd)) - _xi) / _dd
                        _vj = (self._osg_step(_xj, self._dt_to_norm(_dd)) - _xj) / _dd
                        loss = loss + _spc["weight"] * ((_vi - _vj) ** 2).sum(1).mean()

                _ac = getattr(self, "action_config", None)
                if _ac and _ac.get("weight", 0.0) > 0:
                    _t0 = int(_ac.get("warmup_frac", 0.0) * self.nepochs)
                    if ep < _t0:
                        _eff = 0.0
                    else:
                        _t1 = _t0 + max(1, int(_ac.get("ramp_frac", 0.15) * self.nepochs))
                        _eff = _ac["weight"] * min(1.0, (ep - _t0) / max(1, _t1 - _t0))
                    if _eff > 0:
                        _kin = self._kinetic_loss(g_traces, _ac.get("delta", 0.1))
                        _fr = self._fisher_rao_loss(g_traces)
                        loss = loss + _eff * (_kin + _ac.get("alpha", 1.0) * _fr)

                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item(); nb += 1
            if self.scheduler is not None:
                self.scheduler.step()
            self.hist[ep, 0] = tot / max(1, nb)
            if ep == 0 or (self.verbose and (ep + 1) % self.verbose == 0):
                print(f"Ep {ep+1:>4d} | loss {tot/nb:.4f} | T:{time()-start:.1f}s")
                start = time()
        self._save_models()
