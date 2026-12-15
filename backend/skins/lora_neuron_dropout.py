"""AI Toolkit LoRA activation dropout between the down and up projections."""
from contextlib import contextmanager

import torch.nn.functional as F
from kohakumoss_common.log import get_logger


def neuron_bypass(layer,lyco,multiplier,rate):
    """Drop intermediate rank activations, not base inputs, rows or output channels."""
    def forward(x):
        base=layer()
        output=base._impl(base,x)
        if multiplier==0.:
            return output
        z=lyco.lora_down(x.to(lyco.lora_down.weight.dtype))
        dz=lyco.lora_up(F.dropout(z,p=rate,training=True))
        return output+(dz*lyco.scalar*lyco.scale*multiplier).to(output.dtype)
    return forward


@contextmanager
def lora_neuron_dropout(rate):
    if not rate:
        yield
        return
    from kohakumoss.adapters.train import adapter_set
    old=adapter_set.bind_target
    reported=False

    def bind(target,mode,backend,m,detach,module_p,**kw):
        nonlocal reported
        lyco=target.lyco
        if target.record.name!='locon' or getattr(lyco.dropout,'p',None)!=rate or not lyco.training:
            return old(target,mode,backend,m,detach,module_p,**kw)
        if mode!='bypass' or target.wd or lyco.rank_dropout or module_p or lyco.tucker:
            raise ValueError('LoRA neuron dropout requires unmerged ordinary LoRA without other adapter dropout')
        lyco.multiplier=m
        target.backend=backend
        target.autotuned=[]
        if not reported:
            get_logger(__name__).info(f'AI Toolkit LoRA neuron dropout after down projection: p={rate}')
            reported=True
        return neuron_bypass(target.layer,lyco,m,rate)

    adapter_set.bind_target=bind
    try:
        yield
    finally:
        adapter_set.bind_target=old
