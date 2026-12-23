"""The native Kohaku optimizer is reused, not implemented again."""
from kohakumoss.training.optim.optimizers.factory import build_adamw

def build_optimizer(groups, device, *, lr, betas, eps, amsgrad=False):
    return build_adamw(groups, device, lr=lr, betas=betas, eps=eps, amsgrad=amsgrad)
