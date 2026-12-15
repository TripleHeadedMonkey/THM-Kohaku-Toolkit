"""Register classic Adam separately from the existing decoupled AdamW paths."""
import torch
from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS, STATE_BYTES, _plain_groups, bnb


@OPTIMIZERS.register('adam')
def configured_adam(groups,device,lr,betas,eps,amsgrad=False,**_):
    return torch.optim.Adam(_plain_groups(groups),lr=lr,betas=betas,eps=eps,amsgrad=amsgrad)


@OPTIMIZERS.register('adam8bit')
def configured_adam8bit(groups,device,lr,betas,eps,min_8bit_size=4096,**_):
    if bnb is None:
        raise ValueError('Adam8bit needs the bitsandbytes package')
    return bnb.optim.Adam8bit(_plain_groups(groups),lr=lr,betas=betas,eps=eps,min_8bit_size=min_8bit_size)


STATE_BYTES.update(adam=8,adam8bit=2)
