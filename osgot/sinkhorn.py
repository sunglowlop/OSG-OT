import torch
import torch.nn as nn
from geomloss import SamplesLoss


class GeomlossOT(nn.Module):
    def __init__(self, p: int = 2, blur: float = 0.05, scaling: float = 0.5,
                 backend: str = "auto", debias: bool = True,
                 reach: float = None):
        super().__init__()
        self.p = int(p)
        self.blur = float(blur)
        self.scaling = float(scaling)
        self.backend = str(backend)
        self.debias = bool(debias)
        self.reach = None if reach is None else float(reach)

        kwargs = dict(
            loss="sinkhorn",
            p=self.p, blur=self.blur,
            scaling=self.scaling,
            backend=self.backend,
            debias=self.debias,
        )
        if self.reach is not None:
            kwargs["reach"] = self.reach
        self._loss_fn = SamplesLoss(**kwargs)

    def __call__(self, source, target, rho0, rho1, use_cuda=None):
        if source.dim() == 3: source = source.squeeze(0)
        if target.dim() == 3: target = target.squeeze(0)
        if rho0 is not None and rho0.dim() == 2: rho0 = rho0.squeeze(-1)
        if rho1 is not None and rho1.dim() == 2: rho1 = rho1.squeeze(-1)

        return self._loss_fn(rho0, source, rho1, target)

    def __repr__(self):
        mode = "balanced" if self.reach is None else f"unbalanced(reach={self.reach})"
        return (f"GeomlossOT({mode}, p={self.p}, blur={self.blur}, "
                f"scaling={self.scaling}, debias={self.debias})")
