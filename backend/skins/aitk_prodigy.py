"""Pass AI Toolkit's explicit Prodigy options into the installed Prodigy."""
from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS, _plain_groups


@OPTIMIZERS.register('prodigy')
def configured_prodigy(groups, device, lr, betas, eps, beta3=None, d0=1e-6, d_coef=1.0,
                       growth_rate=float('inf'), slice_p=1, decouple=True,
                       use_bias_correction=False, safeguard_warmup=False, **_):
    try:
        from prodigyopt import Prodigy
    except ImportError as exc:
        raise ValueError('Prodigy requires the prodigyopt package') from exc
    return Prodigy(_plain_groups(groups), lr=lr, betas=betas, eps=eps, beta3=beta3,
                   d0=d0, d_coef=d_coef, growth_rate=growth_rate, slice_p=slice_p,
                   decouple=decouple, use_bias_correction=use_bias_correction,
                   safeguard_warmup=safeguard_warmup)
