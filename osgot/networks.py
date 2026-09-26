import os
import torch
torch.set_default_dtype(torch.float64)
from .utils import get_activation


class BaseNet(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def count_params(self):
        return sum(v.numel() for v in self.parameters() if v.requires_grad)
        
    def load_params(self, save_path):
        return torch.load(save_path)
        
    def set_seed(self, seed):
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class osgnet(BaseNet):
    def __init__(self, vmin, vmax, tmin, tmax, config, multiscale=True):
        super().__init__()
        
        self.vmin       = torch.from_numpy(vmin)
        self.vmax       = torch.from_numpy(vmax)
        self.tmin       = tmin
        self.tmax       = tmax
        self.dtype      = config["dtype"]
        self.input_dim  = config["problem_dim"]+1
        self.output_dim = config["problem_dim"]
        self.depth      = config["depth"]
        self.width      = config["width"]
        self.activation = get_activation(config["activation"])
        self.multiscale = multiscale
        
        self.set_seed(config["seed"])
        
        self.layers = torch.nn.ModuleList()
        if self.dtype == "double":
            for i in range(self.depth):
                if i==0:
                    self.layers.append(torch.nn.Linear(self.input_dim, self.width).double())
                else:
                    self.layers.append(torch.nn.Linear(self.width, self.width).double())
            self.layers.append(torch.nn.Linear(self.width, self.output_dim).double())
                
        elif self.dtype == "single":
            for i in range(self.depth):
                if i==0:
                    self.layers.append(torch.nn.Linear(self.input_dim, self.width))
                else:
                    self.layers.append(torch.nn.Linear(self.width, self.width))
            self.layers.append(torch.nn.Linear(self.width, self.output_dim))
        else:
            print("self.dtype error. The self.dtype must be either single or double.")
            exit()
        
        self.name = "osgnet"
        
    def forward(self, x):
        try:
            dt = x[:,-1:] * 0.5 * (self.tmax - self.tmin) + 0.5 * (self.tmax + self.tmin)
        except:
            dt = x[:,-1:] * 0.5 * (self.tmax - self.tmin) + 0.5 * (self.tmax + self.tmin)
        if self.multiscale:
            dt = 10 ** dt
        else:
            pass
            
        xx = x.clone()
        for i,l in enumerate(self.layers[:-1]):
            xx = l(xx)
            xx = self.activation(xx)

        xx = self.layers[-1](xx)
        return x[:,:-1] + xx * dt
        
    def predict(self, x, dt, device):
        self.to(device)
        assert x.shape[1] == self.output_dim
        steps = dt.shape[1]
        
        dt = torch.from_numpy(dt)
        dt = dt.to(device)
        if self.multiscale:
            dt = torch.log10(dt)
        dt    = 2 * (dt - 0.5*(self.tmax+self.tmin) ) / (self.tmax-self.tmin)
        
        x     = torch.from_numpy(x)
        _span = self.vmax - self.vmin
        _span = torch.where(_span == 0, torch.ones_like(_span), _span)
        x     = 2 * (x - 0.5*(self.vmax+self.vmin) ) / _span
        x     = x.to(device)

        y  = torch.unsqueeze(x.clone(), -1)
        self.eval()
        with torch.no_grad():
            for t in range(steps):
                xx = torch.cat((y[...,-1], torch.tile(dt[:,t:t+1],[x.shape[0],1])), dim=-1)
                pred = self.forward(xx)
                y    = torch.cat((y,torch.unsqueeze(pred, dim=-1)), dim=-1)

        y = y.cpu()        
        y = y * 0.5*(self.vmax.unsqueeze(-1)-self.vmin.unsqueeze(-1)) + 0.5*(self.vmax.unsqueeze(-1)+self.vmin.unsqueeze(-1))
        
        return y.numpy()


class growth_net(torch.nn.Module):

    def __init__(self, config):
        super().__init__()
        dtype = config["dtype"]
        depth = int(config["depth"])
        width = int(config["width"])
        input_dim = int(config["problem_dim"]) + 1
        self.activation = get_activation(config["activation"])

        self.layers = torch.nn.ModuleList()
        if dtype == "double":
            for i in range(depth):
                if i == 0:
                    self.layers.append(torch.nn.Linear(input_dim, width).double())
                else:
                    self.layers.append(torch.nn.Linear(width, width).double())
            self.layers.append(torch.nn.Linear(width, 1).double())
        else:
            for i in range(depth):
                if i == 0:
                    self.layers.append(torch.nn.Linear(input_dim, width))
                else:
                    self.layers.append(torch.nn.Linear(width, width))
            self.layers.append(torch.nn.Linear(width, 1))

        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, dt_norm):
        dt_col = torch.full((x.shape[0], 1), float(dt_norm),
                            device=x.device, dtype=x.dtype)
        h = torch.cat([x, dt_col], dim=-1)
        for l in self.layers[:-1]:
            h = self.activation(l(h))
        return self.layers[-1](h).squeeze(-1)
