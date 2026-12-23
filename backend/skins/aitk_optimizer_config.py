"""AI Toolkit optimizer option translation, independently of job loading."""

import math

from skins.aitk_errors import UnsupportedSettings
from custom_components import is_custom, custom_settings


OPT_FIELDS = {'weight_decay', 'min_lr', 'max_lr', 'beta2', 'clip_threshold',
              'polarity_history', 'fused', 'eps'}
DADAPT_OPTIMIZERS=('dadaptationadam','dadaptationlion')
EXTRA_OPTIMIZERS=('adagrad','adafactor','lion','lion8bit','ademamix8bit','prodigy8bit','automagic4','automagic2','automagic','automagicexperiment','adamconvrot',*DADAPT_OPTIMIZERS)
PRODIGY_FIELDS={'beta3','d0','d_coef','growth_rate','slice_p','decouple','use_bias_correction','safeguard_warmup'}


def optimizer_inputs(train):
    opt = train.get('optimizer_params') or {}
    optimizer = train.get('optimizer')
    if isinstance(optimizer,str):
        optimizer=optimizer.lower()
        if optimizer=='dadaptation': optimizer='dadaptationadam'
    if not isinstance(opt,dict):
        raise UnsupportedSettings('optimizer_params must be an object')
    if is_custom(optimizer):
        shared={"weight_decay","betas","eps"}
        kwargs=custom_settings("optimizer",optimizer,{k:v for k,v in opt.items() if k not in shared})
        return optimizer, opt, kwargs
    # The stock custom Adam8 implementation defaults to decoupled decay
    # under both legacy names. Reuse Kohaku's proven 8-bit implementations.
    if optimizer in ('adam8','adamw8'):
        decouple=opt.get('decouple',True)
        if type(decouple) is not bool or (optimizer=='adamw8' and not decouple):
            raise UnsupportedSettings('Legacy AdamW8 requires decoupled weight decay')
        opt={k:v for k,v in opt.items() if k!='decouple'}
        opt.setdefault('weight_decay',0.)
        opt.setdefault('eps',1e-6)
        optimizer='adamw8bit' if decouple else 'adam8bit'
    allowed_opt = OPT_FIELDS if optimizer == 'automagic3' else {'weight_decay', 'betas', 'eps'}
    if optimizer in ('prodigy','prodigy8bit'):
        allowed_opt |= PRODIGY_FIELDS
    if optimizer in ('adam','adam8bit','adamw','adamw8bit'):
        allowed_opt.add('amsgrad')
    if optimizer in ('adam8bit','adamw8bit'):
        allowed_opt.add('min_8bit_size')
    extra_kwargs={}
    if optimizer in EXTRA_OPTIMIZERS:
        from skins.aitk_extra_optimizers import EXTRA,validate
        allowed_opt |= EXTRA[optimizer]
        if optimizer in ('lion','lion8bit'):
            allowed_opt.discard('eps')
        try: extra_kwargs=validate(optimizer,opt)
        except ValueError as exc: raise UnsupportedSettings(str(exc)) from exc
    extra = set(opt) - allowed_opt
    if extra:
        raise UnsupportedSettings('Unsupported optimizer fields: ' + ', '.join(sorted(extra)))
    return optimizer, opt, extra_kwargs


def optimizer_problems(optimizer, opt, problems):
    wd_value = opt.get('weight_decay', 0)
    if type(wd_value) not in (int, float) or not math.isfinite(wd_value) or wd_value < 0:
        problems.append('weight_decay must be a nonnegative finite number')
    if optimizer in ('prodigy','prodigy8bit'):
        for key in ('decouple','safeguard_warmup','use_bias_correction'):
            if key in opt and type(opt[key]) is not bool:
                problems.append(f'Prodigy {key} must be boolean')
        for key in ('d0','d_coef'):
            v=opt.get(key,1.)
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0:
                problems.append(f'Prodigy {key} must be positive and finite')
        growth=opt.get('growth_rate',1.)
        if type(growth) not in (int,float) or not math.isfinite(growth) or growth<1.:
            problems.append('Prodigy growth_rate must be finite and at least one')
        sl=opt.get('slice_p',1)
        if type(sl) is not int or sl<1:
            problems.append('Prodigy slice_p must be a positive integer')
        b3=opt.get('beta3')
        if b3 is not None and (type(b3) not in (int,float) or not 0<=b3<1):
            problems.append('Prodigy beta3 must be null or between zero and one')
    if optimizer in ('adam','adam8bit','adamw','adamw8bit'):
        amsgrad=opt.get('amsgrad',False)
        if type(amsgrad) is not bool or (optimizer in ('adam8bit','adamw8bit') and amsgrad):
            problems.append('AMSGrad must be boolean and is unavailable for 8-bit Adam variants')
    if optimizer in ('adam8bit','adamw8bit'):
        threshold=opt.get('min_8bit_size',4096)
        if type(threshold) is not int or threshold<1:
            problems.append('8-bit Adam requires a positive minimum tensor size')
    if not is_custom(optimizer) and optimizer not in ('automagic3','adam','adam8bit','adamw','adamw8bit','prodigy',*EXTRA_OPTIMIZERS):
        problems.append('Optimizer is not mapped')


def optimizer_epsilon(train, optimizer, opt, extra_kwargs, problems):
    if optimizer == 'automagic3' and 'eps' not in train and 'eps' not in opt:
        problems.append('optimizer eps must be specified explicitly')
    eps_value = extra_kwargs['factor_eps'][0] if optimizer=='adafactor' else opt.get('eps', train.get('eps', 1e-30 if optimizer in ('automagic','automagic2') else 1e-8 if optimizer=='automagicexperiment' else 1e-10 if optimizer=='adagrad' else 1e-6))
    if type(eps_value) not in (int, float) or not math.isfinite(eps_value) or eps_value < 0:
        problems.append('Optimizer epsilon must be a nonnegative finite number')
    elif optimizer in ('automagic','automagic2') and eps_value < 1.1754943508222875e-38:
        problems.append('Automagic epsilon must be a positive normal FP32 value')
    elif optimizer in ('prodigy','prodigy8bit') and eps_value==0:
        problems.append('Prodigy epsilon must be positive')
    return eps_value


def optimizer_settings(optimizer, opt, extra_kwargs, eps_value):
    eps = eps_value
    kwargs = {key: opt[key] for key in ('min_lr', 'max_lr', 'beta2', 'clip_threshold', 'polarity_history', 'fused') if key in opt} if optimizer == 'automagic3' else {}
    if optimizer in ('prodigy','prodigy8bit'):
        kwargs={k:opt[k] for k in sorted(PRODIGY_FIELDS & opt.keys())}
    if optimizer in ('adam','adamw'):
        kwargs={k:opt[k] for k in ('amsgrad',) if k in opt}
    if optimizer in ('adam8bit','adamw8bit'):
        kwargs={k:opt[k] for k in ('min_8bit_size',) if k in opt}
    if is_custom(optimizer) or (optimizer in EXTRA_OPTIMIZERS and optimizer!='prodigy8bit'):
        kwargs=extra_kwargs
    default_beta=[0.,.999] if optimizer=='automagicexperiment' else [.9,.99] if optimizer in ('lion','lion8bit') else [.9,.999,.9999] if optimizer=='ademamix8bit' else [.9,.999]
    beta = opt.get('betas', default_beta)
    count=3 if optimizer=='ademamix8bit' else 2
    if not isinstance(beta, (list, tuple)) or len(beta) != count or any(type(v) not in (float, int) or not 0 <= v < 1 for v in beta):
        raise UnsupportedSettings(f'Optimizer betas must contain {count} numbers between 0 and 1')
    if optimizer=='automagicexperiment' and beta[0]!=0:
        raise UnsupportedSettings('Experimental Automagic needs beta1=0')
    if optimizer=='ademamix8bit':
        kwargs['ademamix_betas']=list(beta)
        beta=beta[:2]
    decay = float(opt.get('weight_decay', 0.01 if optimizer in ('adamw', 'adamw8bit') else 0.0))
    return {'OPTIMIZER_KWARGS': kwargs, 'BETAS': list(beta),
            'EPS': float(eps), 'WEIGHT_DECAY': decay,
            'WD_RULES': 'none' if not decay else 'all'}
