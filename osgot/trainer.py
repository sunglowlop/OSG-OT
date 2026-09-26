import os
import math
import torch
import torch.nn as nn
from time import time
from numpy import savetxt
import numpy as np

from .utils import get_optimizer, get_schedule
from .sinkhorn import GeomlossOT


class ODE_OSG_g_Geomloss(nn.Module):

    def __init__(self, x0_train, checkpoints_train, dts, osg_net, g_net,
                 config, x0_val=None, checkpoints_val=None,
                 mass_ratios=None):
        super().__init__()

        assert len(checkpoints_train) == len(dts), \
            f"checkpoints 数 {len(checkpoints_train)} 与 dts 数 {len(dts)} 不一致"

        self.x0 = x0_train.to(torch.float64)
        self.checkpoints = [c.to(torch.float64) for c in checkpoints_train]
        self.dts_real = list(map(float, dts))
        self.K = len(self.checkpoints)

        self.x0_val = None if x0_val is None else x0_val.to(torch.float64)
        self.checkpoints_val = (None if checkpoints_val is None
                                else [c.to(torch.float64) for c in checkpoints_val])
        self.has_val = self.x0_val is not None and self.checkpoints_val is not None

        self.set_seed(config["seed"])
        self.device = config["device"]
        self.config = config
        self.nepochs = config["epochs"]
        self.bsize = config["batch_size"]
        self.lr = config["learning_rate"]
        self.verbose = config["verbose"]
        self.val_batches = int(config.get("val_batches", 5))
        self.grad_clip = float(config.get("grad_clip", 0.0))

        self.osg_net = osg_net.to(self.device)
        self.g_net = g_net.to(self.device)

        self.tmin = float(self.osg_net.tmin)
        self.tmax = float(self.osg_net.tmax)
        self.multiscale = bool(self.osg_net.multiscale)
        self.dts_norm = [self._dt_to_norm(d) for d in self.dts_real]
        self.T_total = float(sum(self.dts_real))
        self.t_start = [float(sum(self.dts_real[:k])) for k in range(self.K)]

        if mass_ratios is None:
            mass_ratios = [c.shape[0] / x0_train.shape[0]
                           for c in checkpoints_train]
        self.mass_ratios = list(map(float, mass_ratios))

        self.sg_pairing   = int(config.get("sg_pairing", 1))
        self.sg_weight    = float(config.get("sg_weight", 0.1))
        self.mass_weight  = float(config.get("mass_weight", 1.0))
        self.fr_weight    = float(config.get("fr_weight", 0.01))
        self.g_reg_weight = float(config.get("g_reg_weight", 0.0))
        self.g_substep_days = float(config.get("g_substep_days", 0.2))
        self.g_substep_max  = int(config.get("g_substep_max", 8))
        self.state_substeps = int(config.get("state_substeps", 1))
        self.ot_weights   = list(config.get("ot_weights", [1.0] * self.K))
        assert len(self.ot_weights) == self.K
        self.sobolev_weight = float(config.get("sobolev_weight", 0.0))
        self.sobolev_delta  = float(config.get("sobolev_delta", 0.1))

        self.optimizer = get_optimizer(config["optimizer"], self, self.lr)
        self.scheduler = get_schedule(
            self.optimizer, config["scheduler"],
            self.nepochs, self.bsize, self.x0.shape[0]
        )

        self.save_path = config["save_path"]
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        _reach = config.get("geomloss_reach", None)
        self._reach = None if _reach is None else float(_reach)
        self.use_unbalanced = self._reach is not None

        self.ot_loss = GeomlossOT(
            p=2,
            blur=float(config.get("geomloss_blur", 0.05)),
            scaling=float(config.get("geomloss_scaling", 0.5)),
            backend=str(config.get("geomloss_backend", "auto")),
            debias=bool(config.get("geomloss_debias", True)),
            reach=self._reach,
        )

    def _sobolev_loss(self, x_batch):
        if self.sobolev_weight == 0.0:
            return torch.zeros((), device=x_batch.device, dtype=x_batch.dtype)
        x = x_batch.detach().requires_grad_(True)
        dtn = self._dt_to_norm(self.sobolev_delta)
        v = (self._osg_step(x, dtn) - x) / self.sobolev_delta
        jf = 0.0
        for i in range(v.shape[1]):
            gi = torch.autograd.grad(v[:, i].sum(), x, create_graph=True)[0]
            jf = jf + (gi ** 2).sum(dim=1)
        return jf.mean()

    def _dt_to_norm(self, dt_real: float) -> float:
        if self.multiscale:
            x = math.log10(float(dt_real))
        else:
            x = float(dt_real)
        return float(2 * (x - 0.5*(self.tmax + self.tmin)) / (self.tmax - self.tmin))

    def _osg_step(self, x: torch.Tensor, dt_norm_scalar: float) -> torch.Tensor:
        dt_col = torch.full(
            (x.shape[0], 1), dt_norm_scalar,
            device=x.device, dtype=x.dtype
        )
        return self.osg_net(torch.cat([x, dt_col], dim=-1))

    def _t_to_norm(self, t_abs: float) -> float:
        return float(2.0 * t_abs / self.T_total - 1.0)

    def _rollout(self, x0_batch: torch.Tensor):
        if self.state_substeps > 1:
            return self._rollout_composed(x0_batch)
        N = x0_batch.shape[0]
        x = x0_batch
        w = torch.ones(N, device=x.device, dtype=x.dtype) / N

        states = []
        g_traces = []
        for k, (dt_real, dt_norm) in enumerate(zip(self.dts_real, self.dts_norm)):
            n = int(round(dt_real / self.g_substep_days))
            n = max(1, min(self.g_substep_max, n))
            h = dt_real / n
            t0 = self.t_start[k]
            w_k = w

            gs = []
            for j in range(n + 1):
                tau = j * h
                if j == 0:
                    x_j = x
                elif j == n:
                    x_j = self._osg_step(x, dt_norm)
                else:
                    x_j = self._osg_step(x, self._dt_to_norm(tau))
                t_norm = self._t_to_norm(t0 + tau)
                gs.append((self.g_net(x_j, t_norm), x_j))

            S = 0.5 * gs[0][0] + 0.5 * gs[n][0]
            for j in range(1, n):
                S = S + gs[j][0]
            S = S * h
            w = w_k * torch.exp(S)
            x = gs[n][1]
            states.append((x, w))

            for j in range(n + 1):
                wt = (0.5 * h) if (j == 0 or j == n) else h
                g_traces.append((gs[j][0], w_k, wt, gs[j][1]))
        return states, g_traces

    def _rollout_composed(self, x0_batch: torch.Tensor):
        m = self.state_substeps
        N = x0_batch.shape[0]
        x = x0_batch
        w = torch.ones(N, device=x.device, dtype=x.dtype) / N
        states, g_traces = [], []
        for k, dt_real in enumerate(self.dts_real):
            h = dt_real / m
            h_norm = self._dt_to_norm(h)
            t0 = self.t_start[k]
            w_k = w
            gs = [(self.g_net(x, self._t_to_norm(t0)), x)]
            xc = x
            for i in range(1, m + 1):
                xc = self._osg_step(xc, h_norm)
                gs.append((self.g_net(xc, self._t_to_norm(t0 + i * h)), xc))
            S = 0.5 * gs[0][0] + 0.5 * gs[m][0]
            for i in range(1, m):
                S = S + gs[i][0]
            S = S * h
            w = w_k * torch.exp(S)
            x = gs[m][1]
            states.append((x, w))
            for i in range(m + 1):
                wt = (0.5 * h) if (i == 0 or i == m) else h
                g_traces.append((gs[i][0], w_k, wt, gs[i][1]))
        return states, g_traces

    def _ot_at_checkpoint(self, pred_x, pred_w, target_cloud, target_mass):
        n_target = target_cloud.shape[0]
        bsize = pred_x.shape[0]
        if n_target > bsize:
            idx = torch.randint(0, n_target, (bsize,))
            yy = target_cloud[idx].to(self.device)
        else:
            yy = target_cloud.to(self.device)

        if pred_x.dim() == 3:
            pred_x = pred_x.squeeze(1)
        if yy.dim() == 3:
            yy = yy.squeeze(1)

        pred_mass = pred_w.sum()

        if self.use_unbalanced:
            target_w_scaled = (torch.ones(yy.shape[0], device=yy.device, dtype=yy.dtype)
                               / yy.shape[0] * target_mass)
            spatial_loss = self.ot_loss(pred_x, yy, rho0=pred_w, rho1=target_w_scaled)
        else:
            pred_w_norm = pred_w / (pred_mass + 1e-12)
            target_w_uniform = (torch.ones(yy.shape[0], device=yy.device, dtype=yy.dtype)
                                / yy.shape[0])
            spatial_loss = self.ot_loss(pred_x, yy, rho0=pred_w_norm, rho1=target_w_uniform)

        mass_loss = ((pred_mass - target_mass) / (target_mass + 1e-12)) ** 2

        return spatial_loss, mass_loss

    def _kinetic_loss(self, g_traces, delta=0.1) -> torch.Tensor:
        total = torch.tensor(0.0, dtype=self.x0.dtype, device=self.device)
        dtn = self._dt_to_norm(delta)
        for tr in g_traces:
            if len(tr) < 4:
                continue
            _, w_before_k, dt_k, x_j = tr
            v = (self._osg_step(x_j, dtn) - x_j) / delta
            total = total + dt_k * (w_before_k * (v ** 2).sum(dim=1)).sum()
        return total

    def _fisher_rao_loss(self, g_traces) -> torch.Tensor:
        total = torch.tensor(0.0, dtype=self.x0.dtype, device=self.device)
        for g_k, w_before_k, dt_k, *_ in g_traces:
            total = total + dt_k * (w_before_k * g_k ** 2).sum()
        return total

    def _gdsg_loss(self) -> torch.Tensor:
        if self.sg_pairing <= 0:
            return torch.tensor(0.0, dtype=self.x0.dtype, device=self.device)

        idx = torch.randint(0, self.x0.shape[0], (self.sg_pairing,))
        u = self.x0[idx].to(self.device)

        device = u.device
        dtype = u.dtype
        if self.multiscale:
            lo = 10 ** self.tmin
            hi = (10 ** self.tmax) / 2.0
            t1 = torch.empty(self.sg_pairing, 1, device=device, dtype=dtype).uniform_(lo, hi)
            t2 = torch.empty(self.sg_pairing, 1, device=device, dtype=dtype).uniform_(lo, hi)
            t12 = t1 + t2
            t1_norm  = 2*(torch.log10(t1)  - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)
            t2_norm  = 2*(torch.log10(t2)  - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)
            t12_norm = 2*(torch.log10(t12) - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)
        else:
            half = (self.tmax - self.tmin) / 2.0
            t1 = torch.empty(self.sg_pairing, 1, device=device, dtype=dtype).uniform_(self.tmin, self.tmin + half)
            t2 = torch.empty(self.sg_pairing, 1, device=device, dtype=dtype).uniform_(self.tmin, self.tmin + half)
            t12 = t1 + t2
            t1_norm  = 2*(t1  - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)
            t2_norm  = 2*(t2  - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)
            t12_norm = 2*(t12 - 0.5*(self.tmax+self.tmin))/(self.tmax-self.tmin)

        pred_full  = self.osg_net(torch.cat([u, t12_norm], dim=-1))
        pred_step1 = self.osg_net(torch.cat([u, t1_norm],  dim=-1))
        pred_split = self.osg_net(torch.cat([pred_step1, t2_norm], dim=-1))

        return torch.mean((pred_full - pred_split) ** 2)

    def train(self):
        self.summary()
        ncols = 1 + self.K + self.K + 1 + 1 + 1
        self.hist = torch.full((self.nepochs, ncols), float("nan"))
        start = time()
        min_val = float("inf")
        min_loss = float("inf")

        wsum = float(sum(self.ot_weights))

        for ep in range(self.nepochs):
            self.osg_net.train()
            self.g_net.train()

            tot_step = 0.0
            ot_steps   = [0.0] * self.K
            mass_steps = [0.0] * self.K
            sg_step = 0.0
            fr_step = 0.0

            perm0 = torch.randperm(self.x0.shape[0])
            num_batches = max(1, self.x0.shape[0] // self.bsize)

            for i in range(num_batches):
                idx0 = perm0[i*self.bsize : (i+1)*self.bsize]
                xx = self.x0[idx0].to(self.device)
                if xx.dim() == 3:
                    xx = xx.squeeze(1)

                states, g_traces = self._rollout(xx)

                ot_losses   = []
                mass_losses = []
                for k, ((p_x, p_w), tgt) in enumerate(zip(states, self.checkpoints)):
                    sl, ml = self._ot_at_checkpoint(p_x, p_w, tgt, self.mass_ratios[k])
                    ot_losses.append(sl)
                    mass_losses.append(ml)

                ot_total   = sum(w*l for w, l in zip(self.ot_weights, ot_losses))   / wsum
                mass_total = sum(w*l for w, l in zip(self.ot_weights, mass_losses)) / wsum

                sg_loss = self._gdsg_loss()

                fisher_rao = self._fisher_rao_loss(g_traces)

                g_reg = sum(
                    (g_k ** 2).mean() for g_k, *_ in g_traces
                ) / max(1, len(g_traces))

                if self.use_unbalanced:
                    _mw, _fw, _grw = 0.0, 0.0, 0.0
                else:
                    _mw, _fw, _grw = self.mass_weight, self.fr_weight, self.g_reg_weight

                _dc = getattr(self, "dir_config", None)
                if _dc and _dc.get("weight", 0.0) > 0:
                    _d = _dc["delta"]
                    _vp = (self._osg_step(xx, self._dt_to_norm(_d)) - xx) / _d
                    _vp_raw = _vp / _dc["scale"]
                    _x_raw = _dc["vmin"] + (xx + 2.0) / _dc["scale"]
                    _vt_raw = (_dc["pseudo_v"][idx0] if "pseudo_v" in _dc
                               else _dc["v_true_fn"](_x_raw))
                    _cos = torch.nn.functional.cosine_similarity(_vp_raw, _vt_raw, dim=1)
                    _mag = _vt_raw.norm(dim=1)
                    dir_loss = _dc["weight"] * (_mag * (1.0 - _cos)).sum() / (_mag.sum() + 1e-12)
                else:
                    dir_loss = 0.0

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
                        action_loss = _eff * (_kin + _ac.get("alpha", 1.0) * fisher_rao)
                    else:
                        action_loss = 0.0
                else:
                    action_loss = 0.0

                total = (
                    ot_total
                    + _mw  * mass_total
                    + self.sg_weight * sg_loss
                    + _fw  * fisher_rao
                    + _grw * g_reg
                    + self.sobolev_weight * self._sobolev_loss(xx)
                    + dir_loss
                    + action_loss
                )

                self.optimizer.zero_grad()
                total.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(self.osg_net.parameters()) + list(self.g_net.parameters()),
                        self.grad_clip,
                    )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                tot_step += total.item()
                for k in range(self.K):
                    ot_steps[k]   += ot_losses[k].item()
                    mass_steps[k] += mass_losses[k].item()
                sg_step += sg_loss.item() if torch.is_tensor(sg_loss) else float(sg_loss)
                fr_step += fisher_rao.item() if torch.is_tensor(fisher_rao) else float(fisher_rao)


            tot_step /= num_batches
            for k in range(self.K):
                ot_steps[k]   /= num_batches
                mass_steps[k] /= num_batches
            sg_step /= num_batches
            fr_step /= num_batches

            col = 0
            self.hist[ep, col] = tot_step; col += 1
            for k in range(self.K):
                self.hist[ep, col] = ot_steps[k]; col += 1
            for k in range(self.K):
                self.hist[ep, col] = mass_steps[k]; col += 1
            self.hist[ep, col] = sg_step;  col += 1
            self.hist[ep, col] = fr_step;  col += 1

            val_step = float("nan")
            _val_every = max(1, self.nepochs // 20)
            if self.has_val and (ep == 0 or (ep + 1) % _val_every == 0 or ep == self.nepochs - 1):
                self.osg_net.eval()
                self.g_net.eval()
                with torch.no_grad():
                    g = torch.Generator()
                    g.manual_seed(int(self.config.get("seed", 0)) + 1000 + ep)
                    perm0v = torch.randperm(self.x0_val.shape[0], generator=g)
                    nb = min(self.val_batches, max(1, self.x0_val.shape[0] // self.bsize))
                    acc = 0.0
                    cnt = 0
                    for i in range(nb):
                        idx = perm0v[i*self.bsize : (i+1)*self.bsize]
                        if idx.numel() == 0:
                            break
                        xv = self.x0_val[idx].to(self.device)
                        if xv.dim() == 3:
                            xv = xv.squeeze(1)
                        sv, _ = self._rollout(xv)
                        ot_l = []
                        mass_l = []
                        for k, ((p_x, p_w), tgt) in enumerate(zip(sv, self.checkpoints_val)):
                            sl, ml = self._ot_at_checkpoint(p_x, p_w, tgt, self.mass_ratios[k])
                            ot_l.append(sl)
                            mass_l.append(ml)
                        otv   = sum(w*l for w, l in zip(self.ot_weights, ot_l))   / wsum
                        mlv   = sum(w*l for w, l in zip(self.ot_weights, mass_l)) / wsum
                        acc += float(otv.item() + self.mass_weight * mlv.item())
                        cnt += 1
                    val_step = acc / max(1, cnt)
                self.hist[ep, -1] = val_step
                if val_step < min_val:
                    self._save_models()
                    min_val = val_step
            else:
                self.hist[ep, -1] = val_step

            if (not self.has_val) and tot_step < min_loss:
                self._save_models()
                min_loss = tot_step

            if ep == 0 or (self.verbose and (ep+1) % self.verbose == 0):
                ot_str   = " ".join(f"OT{k+1}:{ot_steps[k]:.3f}"   for k in range(self.K))
                mass_str = " ".join(f"M{k+1}:{mass_steps[k]:.3f}"  for k in range(self.K))
                msg = (f"Ep {ep+1:>4d} | Total:{tot_step:.3f} | "
                       f"{ot_str} | {mass_str} | "
                       f"SG:{sg_step:.4f} | FR:{fr_step:.4f}")
                if self.has_val:
                    msg += f" | Val:{self.hist[ep, -1]:.3f}"
                msg += f" | T:{time()-start:.1f}s"
                print(msg)
                start = time()

    def _save_models(self):
        torch.save(self.osg_net, self.save_path + "/osg_net")
        torch.save(self.g_net, self.save_path + "/g_net")

    def save_hist(self):
        savetxt(self.save_path + "/training_history.csv", self.hist.numpy())

    def summary(self):
        print("=" * 70)
        print("ODE_OSG_g_Geomloss (OSG-Net + growth + Sinkhorn divergence)")
        print(f"  设备: {self.device}")
        print(f"  起点 0d: {self.x0.shape[0]}")
        for k, (ck, dt, ratio, w) in enumerate(zip(
            self.checkpoints, self.dts_real, self.mass_ratios, self.ot_weights
        )):
            print(f"  ck{k+1}: {ck.shape[0]:>4d} | dt={dt:.4f} 天 | "
                  f"mass_ratio={ratio:.3f} | ot_w={w}")
        print(f"  网络: osg_net={type(self.osg_net).__name__} | "
              f"g_net={type(self.g_net).__name__}")
        print(f"  multiscale={self.multiscale} | tmin={self.tmin} tmax={self.tmax}")
        print(f"  bsize={self.bsize} epochs={self.nepochs} lr={self.lr}")
        print(f"  loss: {self.ot_loss!r}")
        if self.use_unbalanced:
            print(f"  权重: [Unbalanced WFR 模式] mass/FR/g_reg 强制=0；只剩 OT + sg={self.sg_weight}({self.sg_pairing})")
        else:
            print(f"  权重: mass={self.mass_weight} sg={self.sg_weight}({self.sg_pairing})"
                  f" FR={self.fr_weight} g_reg={self.g_reg_weight}(旧版，默认=0)")
        print(f"  混合: g=Neural-ODE(绝对时间, 梯形求积 目标步={self.g_substep_days}天 "
              f"上限 {self.g_substep_max}节点/区间) | v=FlowMap(Φ 单跳锚定)")
        print("=" * 70)

    def set_seed(self, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
