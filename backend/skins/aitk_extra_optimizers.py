"""Additional AI Toolkit optimizer families using the installed native libraries."""
import math
import torch
from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS, STATE_BYTES, _plain_groups

EXTRA={
    'adagrad':{'lr_decay','initial_accumulator_value'},
    'adafactor':{'clip_threshold','decay_rate','beta1','scale_parameter','relative_step','warmup_init'},
    'lion':set(),
    'dadaptationadam':{'d0','growth_rate','decouple','use_bias_correction'},
    'dadaptationlion':{'d0'},
    'prodigy8bit':set(),
    'automagic':{'min_lr','max_lr','lr_bump','beta2','clip_threshold'},
    'automagicexperiment':{'min_lr','max_lr','clip_threshold','polarity_history','fused'},
    'automagic2':{'min_lr','max_lr','lr_bump','beta2','clip_threshold','agreement_threshold'},
    'automagic4':{'sensitivity_quantile','step_target'},
    'adamconvrot':{'qtype','fused','adamw','min_quant_numel'},
    'lion8bit':{'min_8bit_size'},
    'ademamix8bit':{'min_8bit_size','alpha','t_alpha','t_beta3'},
}

def validate(name, supplied):
    """Return registry kwargs for explicitly supported non-fused optimizer options."""
    if name not in EXTRA:
        return {}
    out={k:v for k,v in supplied.items() if k in EXTRA[name]}
    def real(k,lo,hi=None,strict=False):
        if k not in out:
            return
        v=out[k]
        if type(v) not in (float,int) or not math.isfinite(v) or (v<=lo if strict else v<lo) or (hi is not None and v>=hi):
            raise ValueError(f'{name}: invalid {k}')
    for k in ('lr_decay','initial_accumulator_value'):
        real(k,0)
    real('clip_threshold',0,strict=True)
    if name.startswith('dadaptation'):
        real('d0',0,strict=True)
        real('growth_rate',1)
        for k in ('decouple','use_bias_correction'):
            if k in out and type(out[k]) is not bool:
                raise ValueError(f'{name}: {k} must be boolean')
    if name in ('automagic','automagic2'):
        for key in ('min_lr','max_lr','lr_bump'):
            real(key,0,strict=True)
        real('beta2',0,1)
        real('agreement_threshold',0)
        if out.get('agreement_threshold',.5)>1 or out.get('min_lr',1e-7)>out.get('max_lr',1e-3):
            raise ValueError('Invalid Automagic2 agreement threshold or learning rate bounds')
    if name=='automagicexperiment':
        route=out.pop('fused',None)
        if type(route) is not bool:
            raise ValueError('Experimental Automagic needs an explicit fused setting')
        for key in ('min_lr','max_lr'):
            real(key,0,strict=True)
        if out.get('min_lr',1e-30)>out.get('max_lr',1e3):
            raise ValueError('Experimental Automagic has invalid rate bounds')
        h=out.get('polarity_history',8)
        if type(h) is not int or h!=(8 if route else 4):
            raise ValueError('Experimental Automagic needs eight sign slots when fused, four otherwise')
        if route:
            out['in_backward']=True
    if 'sensitivity_quantile' in out:
        real('sensitivity_quantile',0,strict=True)
        if out['sensitivity_quantile']>1:
            raise ValueError('Automagic4 sensitivity_quantile must be in (0, 1]')
    real('step_target',0,2,strict=True)
    if name=='adamconvrot':
        route=out.pop('fused',False)
        if type(route) is not bool:
            raise ValueError('AdamConvRot fused must be true or false')
        if type(out.get('adamw',True)) is not bool:
            raise ValueError('AdamConvRot adamw must be true or false')
        threshold=out.get('min_quant_numel',4096)
        if type(threshold) is not int or threshold<0:
            raise ValueError('AdamConvRot min_quant_numel must be a non-negative integer')
        width=out.get('qtype','convrot8')
        if width not in ('convrot8', *(f'convrotint{bits}' for bits in range(2,9))):
            raise ValueError('AdamConvRot optimizer state width must be 2 to 8 bits')
        out['qtype']='convrot8' if width=='convrotint8' else width
    real('alpha',0)
    if 'decay_rate' in out and (type(out['decay_rate']) not in (int,float) or not math.isfinite(out['decay_rate']) or out['decay_rate']>=0):
        raise ValueError('adafactor decay_rate must be finite and negative')
    if out.get('beta1') is not None:
        real('beta1',0,1)
    for k in ('min_8bit_size','t_alpha','t_beta3'):
        if k in out and (type(out[k]) is not int or out[k]<1):
            raise ValueError(f'{name}: {k} must be a positive integer')
    for k in ('scale_parameter','relative_step','warmup_init'):
        if k in out and type(out[k]) is not bool:
            raise ValueError(f'adafactor {k} must be a boolean')
    if out.get('relative_step') or out.get('warmup_init'):
        raise ValueError('Adafactor relative step and internal warmup are not compatible with the present external scheduler')
    if name=='adafactor':
        eps=supplied.get('eps',(1e-30,.001))
        if (not isinstance(eps,(tuple,list)) or len(eps)!=2 or
                any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in eps)):
            raise ValueError('Adafactor epsilon needs two positive finite values')
        out['factor_eps']=list(eps)
    return out


@OPTIMIZERS.register('adagrad')
def adagrad(groups,device,lr,betas,eps,lr_decay=0.,initial_accumulator_value=0.,**_):
    return torch.optim.Adagrad(_plain_groups(groups),lr=lr,eps=eps,lr_decay=lr_decay,
                               initial_accumulator_value=initial_accumulator_value)


@OPTIMIZERS.register('adafactor')
def adafactor(groups,device,lr,betas,eps,factor_eps=(1e-30,.001),scale_parameter=False,
              clip_threshold=1.,decay_rate=-.8,beta1=None,**_):
    from transformers.optimization import Adafactor
    return Adafactor(_plain_groups(groups),lr=lr,eps=tuple(factor_eps),scale_parameter=scale_parameter,
                     relative_step=False,warmup_init=False,clip_threshold=clip_threshold,
                     decay_rate=decay_rate,beta1=beta1)


class Lion(torch.optim.Optimizer):
    """Full-state Lion: sign update, then the persistent momentum update."""
    def __init__(self,params,lr,betas):
        super().__init__(params,dict(lr=lr,betas=tuple(betas),weight_decay=0.))

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        for group in self.param_groups:
            first,second=group['betas']
            lr,decay=group['lr'],group['weight_decay']
            for weight in group['params']:
                grad=weight.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise ValueError('MOSS Lion requires dense adapter gradients')
                state=self.state[weight]
                if not state:
                    state['exp_avg']=torch.zeros_like(weight)
                mom=state['exp_avg']
                if decay:
                    weight.mul_(1.-lr*decay)
                update=mom.lerp(grad,1.-first).sign_()
                weight.add_(update,alpha=-lr)
                mom.lerp_(grad,1.-second)
        return loss


@OPTIMIZERS.register('lion')
def lion(groups,device,lr,betas,eps,**_):
    return Lion(_plain_groups(groups),lr=lr,betas=betas)


@OPTIMIZERS.register('lion8bit')
def lion8bit(groups,device,lr,betas,eps,min_8bit_size=4096,**_):
    from bitsandbytes.optim import Lion8bit
    return Lion8bit(_plain_groups(groups),lr=lr,betas=betas,min_8bit_size=min_8bit_size)


@OPTIMIZERS.register('ademamix8bit')
def ademamix(groups,device,lr,betas,eps,alpha=5.,t_alpha=None,t_beta3=None,min_8bit_size=4096,
             ademamix_betas=(.9,.999,.9999),**_):
    from bitsandbytes.optim import AdEMAMix8bit
    return AdEMAMix8bit(_plain_groups(groups),lr=lr,betas=tuple(ademamix_betas),eps=eps,
                       alpha=alpha,t_alpha=t_alpha,t_beta3=t_beta3,min_8bit_size=min_8bit_size)


STATE_BYTES.update(lion=4,adagrad=4,adafactor=4,lion8bit=1,ademamix8bit=3)


@OPTIMIZERS.register('dadaptationadam')
def dadapt_adam(groups,device,lr,betas,eps,d0=1e-6,growth_rate=float('inf'),
                decouple=False,use_bias_correction=False,**_):
    from skins.vendor_dadaptation.dadapt_adam import DAdaptAdam
    return DAdaptAdam(_plain_groups(groups),lr=lr,betas=betas,eps=eps,d0=d0,
                      growth_rate=growth_rate,decouple=decouple,use_bias_correction=use_bias_correction)


@OPTIMIZERS.register('dadaptationlion')
def dadapt_lion(groups,device,lr,betas,eps,d0=1e-6,**_):
    from skins.vendor_dadaptation.dadapt_lion import DAdaptLion
    return DAdaptLion(_plain_groups(groups),lr=lr,betas=betas,d0=d0)


STATE_BYTES.update(dadaptationadam=12,dadaptationlion=8)


@OPTIMIZERS.register('prodigy8bit')
def prodigy8bit(groups, device, lr, betas, eps, **options):
    from skins.prodigy_int8_state import ProdigyInt8State
    keys=('beta3','d0','d_coef','growth_rate','decouple','use_bias_correction','safeguard_warmup','slice_p')
    return ProdigyInt8State(_plain_groups(groups),lr=lr,betas=betas,eps=eps,
                           **{k: options[k] for k in keys if k in options})


# Native placement plans charge the decoded working memory conservatively.
STATE_BYTES.update(prodigy8bit=16)


@OPTIMIZERS.register('automagic4')
def build_automagic4(groups,device,lr,betas,eps,sensitivity_quantile=.9,step_target=.1,**_):
    from skins.vendor_automagic4.automagic4 import Automagic4
    if any(p.dtype != torch.float32 for group in groups for p in group['params']):
        raise ValueError('Automagic4 currently requires FP32 trainable tensors')
    return Automagic4(_plain_groups(groups),lr=lr,eps=eps,fused=False,polarity_history=4,
                      sensitivity_quantile=sensitivity_quantile,step_target=step_target)


STATE_BYTES.update(automagic4=8)


@OPTIMIZERS.register('adamconvrot')
def build_adamconvrot(groups,device,lr,betas,eps,qtype='convrot8',adamw=True,min_quant_numel=4096,**_):
    from skins.vendor_adamconvrot.adamconvrot import AdamConvRot
    if any(p.dtype != torch.float32 for group in groups for p in group['params']):
        raise ValueError('AdamConvRot currently requires FP32 trainable tensors')
    return AdamConvRot(_plain_groups(groups),lr=lr,eps=eps,betas=betas,qtype=qtype,
                       fused=False,adamw=adamw,min_quant_numel=min_quant_numel)


# Conservative planning includes FP32 state on small tensors.
STATE_BYTES.update(adamconvrot=8)

@OPTIMIZERS.register('automagic2')
def build_automagic2(groups,device,lr,betas,eps,min_lr=1e-7,max_lr=1e-3,**options):
    from skins.vendor_automagic2.automagic2 import Automagic2
    if not min_lr <= lr <= min(max_lr,1e-3):
        raise ValueError('Automagic2 initial rate must be within its bounds and at most 0.001')
    if any(p.dtype != torch.float32 for group in groups for p in group['params']):
        raise ValueError('Automagic2 currently requires FP32 trainable tensors')
    keys=('lr_bump','beta2','clip_threshold','agreement_threshold')
    return Automagic2(_plain_groups(groups),lr=lr,eps=eps,min_lr=min_lr,max_lr=max_lr,
                      install_hooks=False,**{k:options[k] for k in keys if k in options})

STATE_BYTES.update(automagic2=8)

@OPTIMIZERS.register('automagic')
def build_legacy_automagic(groups,device,lr,betas,eps,min_lr=1e-7,max_lr=1e-3,**options):
    from skins.vendor_automagic1.legacy_automagic import Automagic
    if not min_lr <= lr <= min(max_lr,1e-3):
        raise ValueError('Legacy Automagic rate must be inside its bounds and at most 0.001')
    keys=('lr_bump','beta2','clip_threshold')
    return Automagic(_plain_groups(groups),lr=lr,eps=eps,min_lr=min_lr,max_lr=max_lr,
                     **{k:options[k] for k in keys if k in options})

STATE_BYTES.update(automagic=8)

@OPTIMIZERS.register('automagicexperiment')
def build_automagic_experiment(groups,device,lr,betas,eps,min_lr=1e-30,max_lr=1e3,
                               clip_threshold=1.0,polarity_history=8,in_backward=False,**_):
    from skins.vendor_automagic_experiment.experimental_automagic import AutomagicEXPERIMENT
    from skins.automagic_experiment_backward import SharedExperimental
    cls=SharedExperimental if in_backward else AutomagicEXPERIMENT
    return cls(_plain_groups(groups),lr=lr,betas=betas,eps=eps,fused=False,
                               min_lr=min_lr,max_lr=max_lr,clip_threshold=clip_threshold,
                               polarity_history=polarity_history)

STATE_BYTES.update(automagicexperiment=12)
