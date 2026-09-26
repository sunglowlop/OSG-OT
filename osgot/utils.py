import torch


def get_activation(name):

    if name in ['tanh', 'Tanh']:
        return torch.nn.Tanh()
    elif name in ['relu', 'ReLU']:
        return torch.nn.ReLU(inplace=True)
    elif name in ['leaky_relu', 'LeakyReLU']:
        return torch.nn.LeakyReLU(inplace=True)
    elif name in ['sigmoid', 'Sigmoid']:
        return torch.nn.Sigmoid()
    elif name in ['softplus', 'Softplus']:
        return torch.nn.Softplus()
    elif name in ['gelu', 'Gelu']:
        return torch.nn.functional.gelu
        
    else:
        raise ValueError(f'unknown or unsupported activation function: {name}')
        
def get_optimizer(name, model, lr):

    if name in ['adam', 'Adam', 'ADAM']:
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif name in ['nadam', 'NAdam', 'NADAM']:
        return torch.optim.NAdam(model.parameters(), lr=lr)
    elif name in ['adamw', 'AdamW', 'ADAMW']:
        return torch.optim.AdamW(model.parameters(), lr=lr)
    elif name in ['SGD', 'sgd', 'Sgd']:
        return torch.optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError(f'unknown or unsupported optimizer: {name}')
        
def get_schedule(optimizer, name, epochs, batch_size, ntrain):

    if name in ['cyclic_cosine', 'Cyclic_cosine', 'Cyclic_Cosine']:
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=(epochs//5)*(ntrain//batch_size))
    
    elif name in ['cosine', 'Cosine']:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * (ntrain//batch_size))
    elif name in ['one_cycle', 'One_Cycle', 'OneCycle']:
        return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=optimizer.param_groups[0]['lr'], total_steps=epochs * (ntrain//batch_size))
        
    elif name in ['none', 'None']:
        return None
        
    else:
        raise ValueError(f'unknown or unsupported learning schedule: {name}')
