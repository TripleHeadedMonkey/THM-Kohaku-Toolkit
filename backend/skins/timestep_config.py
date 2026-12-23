"""Translate timestep settings at the Toolkit boundary without loading the trainer."""
import math
from custom_components import is_custom, custom_settings
from skins.aitk_errors import UnsupportedSettings

TIMESTEP_FIELDS = {
    'timestep_type', 'timestep_shift', 'timestep_dynamic_shift',
    'dynamic_shift_base_sequence', 'dynamic_shift_max_sequence',
    'dynamic_shift_base', 'dynamic_shift_max', 'content_or_style',
    'num_train_timesteps', 'min_noise_steps', 'max_noise_steps', 'first_timestep_chance',
    'linear_timesteps', 'linear_timesteps2', 'kohaku_stock_timestep_weighting',
    'next_sample_timesteps', 'timestep_component_params',
}


def timestep_settings(train, problems):
    """Return native sampler kwargs, or append errors without guessing a fallback."""
    prior_errors = len(problems)
    timetype=train.get('timestep_type')
    if is_custom(timetype):
        if train.get('timestep_dynamic_shift') or train.get('kohaku_stock_timestep_weighting') or train.get('linear_timesteps2'):
            problems.append('Custom sampler uses its own settings; disable built-in dynamic shift and stock weighting')
            return {}
        try:
            return {"TIMESTEP":timetype,"TIMESTEP_KWARGS":custom_settings("timestep",timetype,train.get("timestep_component_params") or {})}
        except UnsupportedSettings as exc:
            problems.append(str(exc))
            return {}
    if train.get("timestep_component_params"):
        problems.append("Custom sampler settings require a selected custom sampler")
    fixed=('one_step','two_step','four_step','eight_step')
    if timetype not in ('sigmoid','linear','shift','weighted','lognorm_blend','next_sample',*fixed):
        problems.append('This timestep type is not yet mapped')
    total=train.get('num_train_timesteps',1000)
    minimum=train.get('min_noise_steps',0)
    maximum=train.get('max_noise_steps',total-1 if type(total) is int else 999)
    first=train.get('first_timestep_chance',0.)
    linear=train.get('linear_timesteps',False)
    linear2=train.get('linear_timesteps2',False)
    if (type(total) is not int or type(minimum) is not int or type(maximum) is not int
            or not 4<=total<=10000 or not 0<=minimum<=maximum<total
            or type(first) not in (float,int) or not math.isfinite(first) or not 0.<=first<=1.
            or type(linear) is not bool or type(linear2) is not bool):
        problems.append('Training timestep grid needs a valid size, index range, and first-step probability')
    if timetype in fixed and (total!=1000 or minimum!=0 or maximum!=999):
        problems.append('Fixed MOSS step profiles require the standard 1000-level grid')
    stock_curve=train.get('kohaku_stock_timestep_weighting')
    if stock_curve is None and linear2 is True:
        stock_curve='half_bell' if timetype!='weighted' else 'weighted'
    if stock_curve is not None:
        if stock_curve not in ('full_bell','half_bell','weighted'):
            problems.append('Unknown stock timestep-weight curve')
        if (timetype not in ('linear','weighted') or (timetype=='weighted' and stock_curve!='weighted')
                or total!=1000 or train.get('timestep_shift',1.)!=1. or train.get('timestep_dynamic_shift')):
            problems.append('Stock timestep weighting requires the fixed unshifted 1000-point Linear/Weighted schedule')
    next_steps=train.get('next_sample_timesteps',8)
    if type(next_steps) is not int or not 3<=next_steps<=64:
        problems.append('Next-sample grid requires 3 to 64 levels')
    if timetype=='next_sample' and (total!=1000 or minimum!=0 or maximum!=999 or linear):
        problems.append('Next-sample mode uses its own grid and cannot set training index bounds')
    grid=(stock_curve is not None or timetype in (*fixed,'lognorm_blend','next_sample') or any(k in train for k in
          ('num_train_timesteps','min_noise_steps','max_noise_steps','first_timestep_chance','linear_timesteps')))

    shift = train.get('timestep_shift', 1.0)
    if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
        problems.append('Timestep shift must be a positive finite number')
    dynamic = train.get('timestep_dynamic_shift', False)
    dynamic_recovery = timetype=='shift' and train.get('loss_type')=='stepped' and dynamic is True
    if timetype=='shift' and train.get('loss_type')=='stepped':
        grid=True
    if type(dynamic) is not bool: problems.append('Dynamic timestep shift must be a boolean')
    if dynamic and (timetype != 'shift' or (grid and not dynamic_recovery)): problems.append('Dynamic shift requires the ordinary shift timestep mode without a custom grid')
    if dynamic:
        lo, hi = train.get('dynamic_shift_base_sequence', 256), train.get('dynamic_shift_max_sequence', 4096)
        base_mu, max_mu = train.get('dynamic_shift_base', .5), train.get('dynamic_shift_max', 1.16)
        if (type(lo) is not int or type(hi) is not int or lo < 1 or hi <= lo
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in (base_mu, max_mu))):
            problems.append('Dynamic shift requires positive ordered sequence lengths and finite shift values')
    if train.get('content_or_style') not in ('content', 'style', 'balanced'): problems.append('unknown content/style mode')
    if len(problems) != prior_errors:
        return {}
    return {
        'TIMESTEP': 'aitk_training_grid' if grid else 'aitk_sigmoid' if timetype=='sigmoid' else 'aitk_linear',
        'TIMESTEP_KWARGS': ({'kind':'linear' if stock_curve is not None or dynamic_recovery or (linear and timetype not in fixed) else timetype,
                            'num_timesteps':next_steps if timetype=='next_sample' else total,
                            'min_index':minimum,'max_index':None if timetype=='next_sample' else maximum,'first_chance':float(first),
                            'content_or_style':train['content_or_style'],'shift':1. if dynamic_recovery else float(shift)} if grid else
                            {'content_or_style':train['content_or_style'],
                             **({'shift':float(shift)} if timetype=='shift' and not dynamic else {})}),
        **({'WEIGHTING':f'aitk_stock_{stock_curve}'} if stock_curve is not None else
           {'WEIGHTING':'aitk_bell'} if timetype=='weighted' else {}),
    }
