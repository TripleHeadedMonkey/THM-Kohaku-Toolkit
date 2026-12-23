"""Strict translation of an initial AI Toolkit MOSS train-settings subset.

This module does not launch jobs or modify the AI Toolkit UI. Unsupported fields
are reported explicitly; this is not a general AI Toolkit compatibility layer.
"""
import re
import math
from pathlib import Path
from ai_element_boost_cache import validate_cache


class UnsupportedSettings(ValueError):
    pass


TRAIN_FIELDS = {'batch_size', 'bypass_guidance_embedding', 'steps', 'gradient_accumulation',
                'train_unet', 'train_text_encoder', 'gradient_checkpointing',
                'noise_scheduler', 'optimizer', 'timestep_type', 'timestep_shift', 'timestep_dynamic_shift',
                'dynamic_shift_base_sequence', 'dynamic_shift_max_sequence', 'dynamic_shift_base', 'dynamic_shift_max', 'content_or_style',
                'optimizer_params', 'unload_text_encoder', 'cache_text_embeddings',
                'lr','unet_lr','text_encoder_lr', 'ema_config', 'eps', 'dtype', 'loss_type', 'max_grad_norm',
                'skip_first_sample', 'force_first_sample', 'disable_sampling',
                'diff_output_preservation', 'diff_output_preservation_multiplier',
                'diff_output_preservation_class', 'blank_prompt_preservation', 'blank_prompt_preservation_multiplier',
                'switch_boundary_every', 'lr_scheduler', 'lr_scheduler_params', 'reg_weight',
                'inverted_mask_prior', 'inverted_mask_prior_multiplier', 'reg_batch_schedule','validation_config','pool_datasets',
                'noise_offset','optimal_noise_pairing_samples','force_consistent_noise','max_loss','max_loss_debug',
                'num_train_timesteps','min_noise_steps','max_noise_steps','first_timestep_chance',
                'linear_timesteps','linear_timesteps2','kohaku_stock_timestep_weighting','next_sample_timesteps','do_cfg','cfg_scale','cfg_rescale','negative_prompt','t0_loss_target','t0_velocity_equiv_weight','target_norm_std','target_norm_std_value','do_fft_loss','do_fft_velocity_equiv_weight','diffusion_feature_extractor_path','diffusion_feature_extractor_weight','moss_vgg16_features_path','moss_tipsv2_features_path','moss_siglip_features_path','moss_siglip_fixed_features_path','moss_sapiens2_features_path','moss_dinov3_features_path'}
OPT_FIELDS = {'weight_decay', 'min_lr', 'max_lr', 'beta2', 'clip_threshold',
              'polarity_history', 'fused', 'eps'}
DADAPT_OPTIMIZERS=('dadaptationadam','dadaptationlion')
EXTRA_OPTIMIZERS=('adagrad','adafactor','lion','lion8bit','ademamix8bit','prodigy8bit','automagic4','automagic2','automagic','automagicexperiment','adamconvrot',*DADAPT_OPTIMIZERS)
PRODIGY_FIELDS={'beta3','d0','d_coef','growth_rate','slice_p','decouple','use_bias_correction','safeguard_warmup'}


def translate_train(train):
    unknown = set(train) - TRAIN_FIELDS
    if unknown:
        raise UnsupportedSettings('Unsupported train fields: ' + ', '.join(sorted(unknown)))
    opt = train.get('optimizer_params') or {}
    optimizer = train.get('optimizer')
    if isinstance(optimizer,str):
        optimizer=optimizer.lower()
        if optimizer=='dadaptation': optimizer='dadaptationadam'
    if not isinstance(opt,dict):
        raise UnsupportedSettings('optimizer_params must be an object')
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
    problems = []
    for name, default in (('batch_size', None), ('steps', None), ('gradient_accumulation', 1)):
        value = train.get(name, default)
        if type(value) is not int or value < 1:
            problems.append(f'{name} must be a positive integer')
    role='unet_lr' if train.get('train_unet',True) else 'text_encoder_lr'
    lr_value=train.get(role,train.get('lr'))
    text_rate=train.get('text_encoder_lr',train.get('lr')) if train.get('train_text_encoder',False) else None
    split_rate=(train.get('train_unet',True) and train.get('train_text_encoder',False)
                and text_rate is not None and text_rate!=lr_value)
    if type(lr_value) not in (int,float) or not math.isfinite(lr_value) or lr_value<=0:
        problems.append('lr must be a positive finite number')
    if train.get('train_text_encoder',False) and (type(text_rate) not in (int,float) or not math.isfinite(text_rate) or text_rate<=0):
        problems.append('Text encoder learning rate must be positive and finite')
    for key in ('unet_lr','text_encoder_lr'):
        if key in train and (type(train[key]) not in (int,float) or not math.isfinite(train[key]) or train[key]<=0):
            problems.append(f'{key} must be positive and finite')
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
    if optimizer not in ('automagic3','adam','adam8bit','adamw','adamw8bit','prodigy',*EXTRA_OPTIMIZERS):
        problems.append('Optimizer is not mapped')
    if train.get('noise_scheduler') != 'flowmatch': problems.append('noise_scheduler must be flowmatch')
    timetype=train.get('timestep_type')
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
    if type(train.get('train_unet')) is not bool or type(train.get('train_text_encoder', False)) is not bool:
        problems.append('train_unet and train_text_encoder must be booleans')
    if not train.get('train_unet') and not train.get('train_text_encoder', False):
        problems.append('At least one of transformer or text encoder must be trained')
    if train.get('bypass_guidance_embedding', False): problems.append('guidance embedding bypass is unavailable for MOSS')
    if type(train.get('unload_text_encoder', False)) is not bool:
        problems.append('Unload text encoder must be a boolean')
    if train.get('unload_text_encoder', False) and train.get('train_text_encoder', False):
        problems.append('Unloading requires a frozen text encoder')
    if type(train.get('cache_text_embeddings', False)) is not bool:
        problems.append('Cache text embeddings must be a boolean')
    if train.get('cache_text_embeddings', False) and train.get('train_text_encoder', False):
        problems.append('Text embedding caching requires a frozen text encoder')
    raw_dtype=train.get('dtype','bf16')
    precision={'bfloat16':'bf16','float16':'fp16'}.get(raw_dtype,raw_dtype) if isinstance(raw_dtype,str) else raw_dtype
    if precision not in ('bf16','fp16'): problems.append('Training dtype must be bf16 or fp16')
    if train.get('loss_type', 'mse') not in ('mse', 'mae', 'pseudo_huber','wavelet','band','stepped'): problems.append('Loss type is not mapped')
    dop = train.get('diff_output_preservation', False)
    dop_weight = train.get('diff_output_preservation_multiplier', 1.0)
    if dop and (type(dop_weight) not in (int, float) or not math.isfinite(dop_weight) or dop_weight <= 0):
        problems.append('Differential preservation multiplier must be positive and finite')
    blank = train.get('blank_prompt_preservation', False)
    blank_weight = train.get('blank_prompt_preservation_multiplier', 1.0)
    if blank and (type(blank_weight) not in (int, float) or not math.isfinite(blank_weight) or blank_weight <= 0):
        problems.append('Blank-prompt preservation multiplier must be positive and finite')
    if train.get('switch_boundary_every', 1) != 1: problems.append('Switch boundary behavior is not mapped')
    scheduler = train.get('lr_scheduler', 'constant')
    scheduler_params = train.get('lr_scheduler_params') or {}
    warmup = 0
    schedule_mode = 'constant'
    schedule_options = {}
    if not isinstance(scheduler_params, dict):
        problems.append('lr_scheduler_params must be an object')
    elif scheduler == 'constant':
        factor = scheduler_params.get('factor', 1.0)
        duration = scheduler_params.get('total_iters', train.get('steps'))
        if (set(scheduler_params) - {'factor','total_iters','last_epoch'}
                or type(factor) not in (int,float) or not 0 < factor <= 1
                or type(duration) is not int or duration < 1
                or scheduler_params.get('last_epoch', -1) != -1):
            problems.append('Constant scheduler requires 0 < factor <= 1 and positive total_iters')
        elif factor != 1.0:
            schedule_mode = 'aitk_constant_factor'
            schedule_options = {'factor':float(factor),'transition':duration}
    elif scheduler == 'constant_with_warmup':
        if set(scheduler_params) - {'num_warmup_steps'}:
            problems.append('Unknown constant-with-warmup scheduler options')
        warmup = scheduler_params.get('num_warmup_steps', 1000)
        if type(warmup) is not int or warmup < 0:
            problems.append('num_warmup_steps must be a nonnegative integer')
        elif type(train.get('steps')) is int and warmup >= train['steps']:
            schedule_options['end'] = warmup + 1
    elif scheduler == 'cosine':
        total = scheduler_params.get('total_iters', scheduler_params.get('T_max', train.get('steps')))
        eta = scheduler_params.get('eta_min', 0.0)
        if (set(scheduler_params) - {'total_iters', 'T_max', 'eta_min', 'last_epoch'}
                or ('total_iters' in scheduler_params and 'T_max' in scheduler_params)
                or type(total) is not int or total < 1 or type(eta) not in (int, float)
                or not math.isfinite(eta) or eta < 0 or scheduler_params.get('last_epoch', -1) != -1
                or type(lr_value) not in (int, float) or lr_value <= 0):
            problems.append('Cosine requires positive T_max and a nonnegative finite minimum LR')
        else:
            schedule_options = {'end':total, 'eta_factor':float(eta / lr_value)}
        schedule_mode = 'aitk_cosine'
    elif scheduler == 'cosine_with_restarts':
        first = scheduler_params.get('total_iters', scheduler_params.get('T_0', train.get('steps')))
        mult = scheduler_params.get('T_mult', 1)
        eta = scheduler_params.get('eta_min', 0.0)
        if (set(scheduler_params) - {'total_iters','T_0','T_mult','eta_min','last_epoch'}
                or ('T_0' in scheduler_params and 'total_iters' in scheduler_params)
                or type(first) is not int or first < 1 or type(mult) is not int or mult < 1
                or type(eta) not in (int,float) or not math.isfinite(eta) or eta < 0
                or type(lr_value) not in (int,float) or not math.isfinite(lr_value) or lr_value <= 0
                or not math.isfinite(eta/lr_value) or scheduler_params.get('last_epoch', -1) != -1):
            problems.append('Cosine restarts requires positive integer T_0 and T_mult and a finite minimum LR')
        else:
            schedule_options = {'first_cycle':first,'cycle_mult':mult,'eta_factor':float(eta/lr_value)}
        schedule_mode = 'aitk_cosine_restarts'
    elif scheduler == 'linear':
        start, end = scheduler_params.get('start_factor', 1/3), scheduler_params.get('end_factor', 1.0)
        total = scheduler_params.get('total_iters', train.get('steps'))
        if (set(scheduler_params) - {'total_iters', 'start_factor', 'end_factor', 'last_epoch'}
                or type(total) is not int or total < 1
                or scheduler_params.get('last_epoch', -1) != -1
                or type(start) not in (int, float) or not math.isfinite(start) or start < 0
                or type(end) not in (int, float) or not math.isfinite(end) or end < 0):
            problems.append('Linear schedule factors must be nonnegative and finite, with positive total steps')
        else:
            schedule_options = {'start_factor':float(start), 'end_factor':float(end), 'end':total}
        schedule_mode = 'aitk_linear'
    elif scheduler == 'step':
        size, gamma = scheduler_params.get('step_size'), scheduler_params.get('gamma', 0.1)
        if (set(scheduler_params) - {'total_iters', 'step_size', 'gamma', 'last_epoch'}
                or scheduler_params.get('total_iters', train.get('steps')) != train.get('steps')
                or scheduler_params.get('last_epoch', -1) != -1
                or type(size) is not int or size < 1
                or type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma < 0):
            problems.append('Step schedule requires a positive step_size and a nonnegative gamma')
        else:
            schedule_options = {'step_size':size, 'gamma':float(gamma), 'end':max(size, train['steps'])}
        schedule_mode = 'step'
    else:
        problems.append('This learning-rate schedule is not mapped')
    if split_rate and (schedule_mode!='constant' or optimizer not in ('adam','adamw','adam8bit','adamw8bit')):
        problems.append('Separate transformer/text rates require a regular Adam-family optimizer with a constant schedule')
    if optimizer == 'automagic3' and (warmup or schedule_mode != 'constant'):
        problems.append('Automagic3 controls its own learning rate and requires a constant schedule')
    clip = 0.0 if optimizer=='adafactor' else train.get('max_grad_norm', 0.0 if opt.get('fused', False) else 1.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        problems.append('max_grad_norm must be a nonnegative finite number')
    elif opt.get('fused', False) and clip:
        problems.append('Fused Automagic3 does not support gradient clipping')
    if train.get('reg_batch_schedule','mixed') not in ('mixed','alternating'):
        problems.append('Regularization batch schedule must be mixed or alternating')
    inverted_weight = train.get('inverted_mask_prior_multiplier',.5)
    if type(inverted_weight) not in (int,float) or not math.isfinite(inverted_weight) or inverted_weight <= 0:
        problems.append('Inverted mask prior multiplier must be positive and finite')
    for name in ('skip_first_sample', 'force_first_sample', 'disable_sampling', 'diff_output_preservation',
                 'blank_prompt_preservation','inverted_mask_prior'):
        if name in train and type(train[name]) is not bool: problems.append(f'{name} must be a boolean')
    if opt.get('fused', False) and train.get('gradient_accumulation', 1) != 1:
        problems.append('fused Automagic3 requires gradient_accumulation=1')
    if optimizer == 'automagic3' and 'eps' not in train and 'eps' not in opt:
        problems.append('optimizer eps must be specified explicitly')
    eps_value = extra_kwargs['factor_eps'][0] if optimizer=='adafactor' else opt.get('eps', train.get('eps', 1e-30 if optimizer in ('automagic','automagic2') else 1e-8 if optimizer=='automagicexperiment' else 1e-10 if optimizer=='adagrad' else 1e-6))
    if type(eps_value) not in (int, float) or not math.isfinite(eps_value) or eps_value < 0:
        problems.append('Optimizer epsilon must be a nonnegative finite number')
    elif optimizer in ('automagic','automagic2') and eps_value < 1.1754943508222875e-38:
        problems.append('Automagic epsilon must be a positive normal FP32 value')
    elif optimizer in ('prodigy','prodigy8bit') and eps_value==0:
        problems.append('Prodigy epsilon must be positive')
    ema = train.get('ema_config')
    if ema is None:
        ema = {}
    if not isinstance(ema,dict):
        problems.append('EMA config must be an object')
        ema = {}
    if set(ema) - {'use_ema','ema_decay','use_feedback','feedback_rate','param_multiplier'}:
        problems.append('unknown EMA options')
    feedback=ema.get('use_feedback',False)
    feedback_rate=ema.get('feedback_rate',.001)
    param_multiplier=ema.get('param_multiplier',1.)
    if type(feedback) is not bool or type(feedback_rate) not in (int,float) or not math.isfinite(feedback_rate):
        problems.append('EMA feedback options must be a boolean and a finite rate')
    if type(param_multiplier) not in (int,float) or not math.isfinite(param_multiplier):
        problems.append('EMA parameter multiplier must be finite')
    if type(ema.get('use_ema', False)) is not bool:
        problems.append('EMA enable flag must be a boolean')
    ema_decay=ema.get('ema_decay',.999)
    if ema.get('use_ema'):
        if type(ema_decay) not in (int,float) or not 0 < ema_decay < 1:
            problems.append('EMA decay must be strictly between zero and one')
        if opt.get('fused',False):
            problems.append('fused Automagic3 does not support EMA in Kohaku')
        if (type(feedback_rate) in (int,float) and math.isfinite(feedback_rate)
                and feedback and not 0 <= feedback_rate <= 1):
            problems.append('EMA feedback rate must be between zero and one')
        if (type(param_multiplier) in (int,float) and math.isfinite(param_multiplier) and param_multiplier <= 0):
            problems.append('EMA parameter multiplier must be positive')
    if problems: raise UnsupportedSettings('; '.join(problems))
    eps = eps_value
    kwargs = {key: opt[key] for key in ('min_lr', 'max_lr', 'beta2', 'clip_threshold', 'polarity_history', 'fused') if key in opt} if optimizer == 'automagic3' else {}
    if optimizer in ('prodigy','prodigy8bit'):
        kwargs={k:opt[k] for k in sorted(PRODIGY_FIELDS & opt.keys())}
    if optimizer in ('adam','adamw'):
        kwargs={k:opt[k] for k in ('amsgrad',) if k in opt}
    if optimizer in ('adam8bit','adamw8bit'):
        kwargs={k:opt[k] for k in ('min_8bit_size',) if k in opt}
    if optimizer in EXTRA_OPTIMIZERS and optimizer!='prodigy8bit':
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
    lr = float(lr_value)
    return {
        'BATCHING': 'count', 'BATCH_SIZE': int(train['batch_size']),
        'MAX_SAMPLES': int(train['batch_size']), 'STEPS': int(train['steps']),
        'GRAD_ACC': int(train.get('gradient_accumulation', 1)),
        'TRAIN_QWEN_TEXT': train.get('train_text_encoder', False),
        'QWEN_TEXT_ONLY': not train.get('train_unet', True),
        'TIMESTEP': 'aitk_training_grid' if grid else 'aitk_sigmoid' if timetype=='sigmoid' else 'aitk_linear',
        'TIMESTEP_KWARGS': ({'kind':'linear' if stock_curve is not None or dynamic_recovery or (linear and timetype not in fixed) else timetype,
                            'num_timesteps':next_steps if timetype=='next_sample' else total,
                            'min_index':minimum,'max_index':None if timetype=='next_sample' else maximum,'first_chance':float(first),
                            'content_or_style':train['content_or_style'],'shift':1. if dynamic_recovery else float(shift)} if grid else
                            {'content_or_style':train['content_or_style'],
                             **({'shift':float(shift)} if timetype=='shift' and not dynamic else {})}),
        **({'WEIGHTING':f'aitk_stock_{stock_curve}'} if stock_curve is not None else
           {'WEIGHTING':'aitk_bell'} if timetype=='weighted' else {}),
        'OPTIMIZER': optimizer, 'OPTIMIZER_KWARGS': kwargs, 'LR': lr, 'BETAS': list(beta),
        **({'QWEN_TEXT_LR':float(text_rate)} if split_rate else {}),
        'EPS': float(eps), 'WEIGHT_DECAY': decay,
        'WD_RULES': 'none' if not decay else 'all',
        'SCHEDULE': {'mode':schedule_mode, 'warmup':warmup, **schedule_options},
        'GRAD_CLIP': float(clip),
        'EMA': {'kind':'constant','decay':float(ema_decay),'warmup':False} if ema.get('use_ema', False) else 0.0,
        'TEXT_CACHE': 'online' if train.get('cache_text_embeddings', False) or train.get('unload_text_encoder', False) else 'off',
        'MEMORY_PROFILE': 'manual',
        'CHECKPOINT': 'block' if train.get('gradient_checkpointing', False) else 'none',
        'PRECISION': precision,
        'LOSS': {'mae':'l1','pseudo_huber':'aitk_pseudo_huber','wavelet':'mse','band':'mse','stepped':'mse'}.get(train.get('loss_type'),'mse'),
    }


def inspect_job(job):
    """Translate only a narrow, real-model-tested single-GPU profile."""
    errors = []
    try:
        if set(job) - {'job', 'config', 'meta'} or set(job['config']) - {'name', 'process'}:
            errors.append('Unmapped top-level job settings')
        process = job['config']['process']
        if len(process) != 1:
            raise UnsupportedSettings('Exactly one trainer process is supported')
        process = process[0]
        if process.get('type', 'diffusion_trainer') not in ('diffusion_trainer','sd_trainer','ui_trainer'):
            errors.append('Only diffusion trainer jobs are supported')
        if process.get('device', 'cuda') not in ('cuda','cuda:0'):
            errors.append('Only the single selected CUDA device is currently supported')
        for key in sorted(set(process) - {'type', 'training_folder', 'sqlite_db_path', 'device',
                                           'trigger_word', 'preserve_trigger_on_caption_dropout', 'performance_log_every', 'network', 'save',
                                           'datasets', 'train', 'logging', 'model', 'sample', 'first_sample', 'kohaku_options',
                                           'kohaku_signed_loss', 'kohaku_name_only', 'kohaku_caption_cuts_folder'}):
            errors.append('Unmapped process setting: ' + key)
        outputs = {}
        from skins.aitk_outputs import preview, preview_format, preview_options, save, official_preview_inputs
        official_preview_controls=official_preview_vision=None
        per_preview = None
        preview_ext='png'
        for key, translator in (('save', save), ('sample', preview)):
            if process.get(key):
                try:
                    values=process[key]
                    if key=='sample':
                        raw_model=process.get('model') or {}
                        raw_kw=raw_model.get('model_kwargs') or {}
                        if (raw_model.get('arch') in ('moss_image:edit','moss_image:base_edit') or
                                (isinstance(raw_kw,dict) and raw_kw.get('edit') is True)):
                            values,official_preview_controls,official_preview_vision=official_preview_inputs(values,include_vision=True)
                        per_preview=preview_options(values)
                        preview_ext=preview_format(values)
                    outputs.update(translator(values))
                except (UnsupportedSettings, TypeError, ValueError) as exc:
                    errors.append(f'{key} settings: {exc}')
        first_preset = None
        if process.get('first_sample') is not None:
            from skins.first_preview import translate_first_preview
            try:
                first_trigger = process.get('trigger_word')
                first_model=process.get('model') or {}
                first_kw=first_model.get('model_kwargs') or {}
                first_official=first_model.get('arch') in ('moss_image:edit','moss_image:base_edit') or (
                    isinstance(first_kw,dict) and first_kw.get('edit') is True)
                first_preset = translate_first_preview(process['first_sample'],
                    first_trigger if isinstance(first_trigger,str) else '',first_official)
            except (UnsupportedSettings, TypeError, ValueError) as exc:
                errors.append(f'first_sample settings: {exc}')
        if process.get('logging'):
            logging = process['logging']
            extra_logging = set(logging) - {'log_every', 'use_ui_logger'}
            if extra_logging:
                errors.append('Unmapped logging settings: ' + ', '.join(sorted(extra_logging)))
            interval = logging.get('log_every', 1)
            if type(interval) is not int or interval < 1:
                errors.append('Logging interval must be a positive integer')
            else:
                outputs['LOG_EVERY'] = interval
        output_dir, run_name = process.get('training_folder'), job['config'].get('name')
        if output_dir is not None:
            if not isinstance(output_dir, str) or not output_dir.strip():
                errors.append('Training output directory must be a nonempty path')
            else:
                outputs['OUTPUT_DIR'] = output_dir
        if run_name is not None:
            if not isinstance(run_name, str) or not re.fullmatch(r'[^\\/:*?"<>|\x00-\x1f]+', run_name) or run_name in ('.', '..') or run_name.endswith((' ', '.')):
                errors.append('Training name is not a valid single folder name')
            else:
                outputs['RUN_NAME'] = run_name
        trigger = process.get('trigger_word') or ''
        if not isinstance(trigger, str):
            errors.append('Trigger word must be text')
            trigger = ''
        preserve_trigger = process.get('preserve_trigger_on_caption_dropout', True)
        if type(preserve_trigger) is not bool:
            errors.append('Preserve trigger on caption dropout must be a boolean')
            preserve_trigger = True
        if trigger and 'SAMPLE_PROMPTS' in outputs:
            outputs['SAMPLE_PROMPTS'] = [p.replace('[name]', trigger).replace('[trigger]', trigger)
                                         for p in outputs['SAMPLE_PROMPTS']]
        model = dict(process['model'])
        arch=model.get('arch')
        if 'name_or_path' not in model and arch in ('moss_image','moss_image:base','moss_image:edit','moss_image:base_edit'):
            base=arch in ('moss_image:base','moss_image:base_edit')
            model['name_or_path']='OpenMOSS-Team/MOSS-Image-'+('Base' if base else 'SFT')
        from engines.moss_starter_assets import normalize_model_page, setup_supported
        original_model = model.get('name_or_path')
        try:
            model['name_or_path'] = normalize_model_page(original_model)
        except ValueError as exc:
            errors.append(str(exc))
        for key in sorted(set(model) - {'arch', 'name_or_path', 'quantize', 'quantize_te', 'model_kwargs', 'qtype', 'qtype_te', 'low_vram',
                                        'compile', 'block_compile', 'layer_offloading', 'layer_offloading_text_encoder_percent', 'layer_offloading_transformer_percent', 'te_name_or_path', 'vae_path'}):
            errors.append('Unmapped model setting: ' + key)
        if model.get('arch') not in ('moss_image', 'moss_image:base', 'moss_image:edit', 'moss_image:base_edit'):
            errors.append('Only MOSS-Image is currently available')
        compile_model=model.get('compile',False)
        if type(compile_model) is not bool:
            errors.append('Model compilation must be a boolean')
            compile_model=False
        stock_block_compile=model.get('block_compile',True)
        if type(stock_block_compile) is not bool:
            errors.append('Block compilation must be a boolean')
            stock_block_compile=True
        if 'block_compile' in model and 'compile' not in model:
            errors.append('block_compile requires an explicit compile setting')
        whole_model_compile=compile_model and not stock_block_compile
        if type(model.get('layer_offloading', False)) is not bool:
            errors.append('Layer offloading must be a boolean')
        if not isinstance(model.get('name_or_path'), str) or not model.get('name_or_path', '').strip():
            errors.append('A MOSS model path is required')
        transformer_convrot = model.get('quantize', False) is True and model.get('qtype') == 'convrot8'
        text_convrot = model.get('quantize_te', False) is True and model.get('qtype_te') == 'convrot8'
        transformer_int8 = model.get('quantize', False) is True and model.get('qtype') == 'int8'
        transformer_fp8 = model.get('quantize', False) is True and model.get('qtype') in ('qfloat8', 'float8')
        text_fp8 = model.get('quantize_te', False) is True and model.get('qtype_te') in ('qfloat8', 'float8')
        transformer_w4 = model.get('quantize', False) is True and model.get('qtype') == 'uint4'
        text_w4 = model.get('quantize_te', False) is True and model.get('qtype_te') == 'uint4'
        stock_uintx_bits = {
            'uint2': 2, 'uint3': 3, 'stock_uint4': 4, 'uint5': 5, 'uint6': 6, 'uint7': 7,
        }.get(model.get('qtype')) if model.get('quantize') is True and isinstance(model.get('qtype'), str) else None
        if model.get('quantize') and not (transformer_convrot or transformer_fp8 or transformer_w4 or transformer_int8 or stock_uintx_bits):
            errors.append('This AI Toolkit transformer quantization choice is not mapped to Kohaku')
        if model.get('quantize_te') and not (text_convrot or text_fp8 or text_w4):
            errors.append('This AI Toolkit text-encoder quantization choice is not mapped to Kohaku')
        model_kwargs = model.get('model_kwargs') or {}
        explicit_assets = process.get('kohaku_options', {})
        # Reject unmapped contrast profiles before Edit-specific native imports.
        if isinstance(explicit_assets, dict) and 'POSITIVE_CONTRAST_SCHEDULE' in explicit_assets:
            from skins.contrast_schedule import keyframes
            try:
                if keyframes(explicit_assets['POSITIVE_CONTRAST_SCHEDULE']) is not None:
                    if (arch != 'moss_image:base' or explicit_assets.get('EDIT_TRAINING')
                            or (isinstance(model_kwargs, dict) and model_kwargs.get('edit'))):
                        raise ValueError('Fixed contrast schedules require ordinary MOSS Base, not Edit or SFT.')
                    if compile_model:
                        raise ValueError('Fixed contrast schedules do not support model compilation.')
            except ValueError as exc:
                raise UnsupportedSettings(str(exc)) from exc
        def component_path(label, *choices):
            for value in choices:
                if value is not None and value != '':
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f'{label} path must be nonempty text')
                        return ''
                    return value
            return ''
        imported_text = component_path('Text encoder', model.get('te_name_or_path'),
                                       model_kwargs.get('text_encoder_path') if isinstance(model_kwargs,dict) else None)
        imported_vae = component_path('VAE', model.get('vae_path'))
        default_convrot_text = ''
        starter_setup = setup_supported(model.get('name_or_path'), {
            'model_asset_variant': 'base' if arch == 'moss_image:base' else 'sft',
            'convrot_transformer': transformer_convrot, 'convrot_text': text_convrot,
            'official_moss_edit': (isinstance(model_kwargs, dict) and model_kwargs.get('edit') is True)
                                  or explicit_assets.get('EDIT_TRAINING') is True,
        })
        if isinstance(original_model, str) and '://' in original_model:
            from engines.aitk_asset_resolver import alias_file
            if not alias_file(model.get('name_or_path'))[0]:
                errors.append('This Hugging Face repository has no supported MOSS layout. Select existing compatible local model files.')
        if text_convrot and not explicit_assets.get('TEXT_ENCODER') and not imported_text:
            from engines.host_settings import default_convrot_text_encoder
            try:
                default_convrot_text = default_convrot_text_encoder()
            except ValueError as exc:
                errors.append(str(exc))
            if not default_convrot_text and not starter_setup:
                errors.append('Select an existing ConvRot text encoder in the Kohaku model options or configure a host default')
        if text_w4 and not explicit_assets.get('TEXT_ENCODER') and not imported_text:
            errors.append('Select an existing W4A8 text encoder in the Kohaku model options')
        official_edit = None
        known_moss={'uncond_skip_layers','max_text_length','sample_shift','text_encoder_path',
                    'edit','kv_cache','match_target_res','control_image_max_pixels','vlm_max_pixels','dropout_text_only'}
        if not isinstance(model_kwargs, dict) or set(model_kwargs) - known_moss:
            errors.append('Model-specific options have not been mapped')
        elif 'uncond_skip_layers' in model_kwargs:
            skipped = model_kwargs['uncond_skip_layers']
            if not isinstance(skipped, list) or any(type(i) is not int or not 0 <= i < 42 for i in skipped):
                errors.append('Unconditional skip layers must be layer indices from 0 through 41')
            else:
                outputs['SAMPLE_SKIP_LAYERS'] = skipped
        if isinstance(model_kwargs, dict):
            suffix_edit=model.get('arch') in ('moss_image:edit','moss_image:base_edit')
            if type(model_kwargs.get('edit',suffix_edit)) is not bool or (suffix_edit and model_kwargs.get('edit') is False):
                errors.append('The official MOSS edit preset must use model_kwargs.edit=true')
            if suffix_edit or model_kwargs.get('edit') is True:
                official_edit={}
                defaults={'kv_cache':suffix_edit,'match_target_res':suffix_edit,
                          'control_image_max_pixels':1024**2,'vlm_max_pixels':384**2}
                for name, default in defaults.items():
                    v=model_kwargs.get(name,default)
                    if (type(v) is not type(default) or
                            (type(default) is int and not 1024<=v<=16*1024**2)):
                        errors.append(f'Invalid official MOSS edit option: {name}')
                    else:
                        official_edit[name]=v
            elif set(model_kwargs)&{'kv_cache','match_target_res','control_image_max_pixels','vlm_max_pixels','dropout_text_only'}:
                errors.append('Reference settings require an official MOSS edit preset')
            if 'max_text_length' in model_kwargs:
                cap = model_kwargs['max_text_length']
                if type(cap) is not int or not 16 <= cap <= 32768:
                    errors.append('Maximum encoded text length must be an integer from 16 to 32768')
                else:
                    outputs['TEXT_MAX_LENGTH'] = cap
            if 'sample_shift' in model_kwargs:
                shift = model_kwargs['sample_shift']
                if type(shift) not in (int,float) or not math.isfinite(shift) or shift<=0:
                    errors.append('Preview sigma shift must be positive and finite')
                else:
                    outputs['SAMPLE_SHIFT'] = float(shift)
        if type(model.get('low_vram', False)) is not bool:
            errors.append('Low-VRAM mode must be a boolean')
        if not isinstance(process.get('network'),dict):
            raise UnsupportedSettings('Network configuration must be an object')
        network = dict(process['network'])
        # Preserve upstream precedence of rank/linear and linear_alpha/alpha.
        network['linear'] = (network.get('rank') if network.get('rank') is not None
                             else network.get('linear') if network.get('linear') is not None else 4)
        network['linear_alpha'] = network.get('linear_alpha',network.get('alpha',1.))
        if network.get('transformer_only',True) is not True:
            errors.append('Non-transformer-only network imports require a separate supported text-adapter configuration')
        if network.get('old_lokr_format',False) is not False:
            errors.append('Old LoKr serialization is not mapped')
        neuron_dropout=network.get('dropout')
        if neuron_dropout is None:
            neuron_dropout=0.
        if type(neuron_dropout) not in (float,int) or not 0.<=neuron_dropout<1.:
            errors.append('Adapter neuron dropout must be between zero and one (exclusive)')
            neuron_dropout=0.
        for key in sorted(set(network) - {'type', 'linear', 'linear_alpha', 'conv', 'conv_alpha', 'lokr_full_rank', 'lokr_factor', 'network_kwargs', 'pretrained_lora_path', 'rank', 'alpha',
                                           'dropout','transformer_only','old_lokr_format'}):
            errors.append('Unmapped network setting: ' + key)
        algo = network.get('type')
        if algo not in ('lora', 'loha', 'lokr', 'full'):
            errors.append('Adapter type is not supported by this draft')
        init_lora = network.get('pretrained_lora_path')
        if init_lora not in (None, ''):
            if (not isinstance(init_lora, str) or Path(init_lora).suffix.lower()!='.safetensors'
                    or not Path(init_lora).is_file()):
                errors.append('Pretrained LoRA must be an existing safetensors file')
                init_lora = ''
        conv_rank=network.get('conv')
        conv_alpha=network.get('conv_alpha')
        conv_rank=0 if conv_rank is None else conv_rank
        conv_alpha=0 if conv_alpha is None else conv_alpha
        if type(conv_rank) is not int or conv_rank < 0 or type(conv_alpha) not in (int, float) or not math.isfinite(conv_alpha) or conv_alpha < 0:
            errors.append('Convolution rank and alpha must be nonnegative numbers')
        # Kohaku's MOSS transformer has no convolution modules for this setting to target.
        network_kwargs = network.get('network_kwargs') or {}
        if not isinstance(network_kwargs,dict) or set(network_kwargs) - {'ignore_if_contains','only_if_contains'}:
            errors.append('Nonempty network-specific settings are not mapped')
            network_kwargs={}
        excluded=network_kwargs.get('ignore_if_contains',[])
        included=network_kwargs.get('only_if_contains')
        def valid_filter(values):
            return isinstance(values,list) and len(values)<=64 and all(
                isinstance(v,str) and 0<len(v.strip())<=128 for v in values)
        if not valid_filter(excluded):
            errors.append('Adapter exclusions must be a list of literal module substrings')
            excluded=[]
        if included is not None and (not valid_filter(included) or not included):
            errors.append('Adapter inclusion filters must be a nonempty list of literal module substrings')
            included=None
        excluded=[v.strip() for v in excluded]
        included=[v.strip() for v in included] if included else None
        raw_train=process.get('train', {})
        datasets = process['datasets']
        if not datasets:
            errors.append('At least one dataset is required')
        areas, translated, dropouts, latent_caches, horizontal_flips = set(), [], set(), set(), set()
        dataset_resolutions, dataset_dropout_rates, dataset_flip_flags, dataset_latent_cache_flags = [], [], [], []
        edit_mode = process.get('kohaku_options', {}).get('EDIT_TRAINING', False)
        if type(edit_mode) is not bool:
            errors.append('EDIT_TRAINING must be a boolean')
            edit_mode = False
        flip_options = process.get('kohaku_options', {})
        if official_edit is not None:
            edit_mode=True
        dataset_mask_requested = any(d.get('mask_path') or d.get('kohaku_qwen_mask_cache') or d.get('alpha_mask') is True for d in datasets)
        native_edit_masks = official_edit is not None and flip_options.get('MASKED_TRAINING') is True and not dataset_mask_requested
        virtual_flips = (not edit_mode and not flip_options.get('ELEMENT_BOOST') and
                         (not flip_options.get('MASKED_TRAINING') or dataset_mask_requested))
        used_virtual_flips = False
        official_target_flips = False
        dataset_network_scales = []
        dataset_trigger_values = []
        regularization_rows = []
        prior_regularization_flags = []
        reg_weight = (process.get('train') or {}).get('reg_weight', 1.)
        if type(reg_weight) not in (int, float) or not math.isfinite(reg_weight) or reg_weight < 0.:
            errors.append('Regularization weight must be a finite nonnegative number')
            reg_weight = 1.
        external_mask_policies = []
        priority_requested = bool(flip_options.get('CAPTION_PRIORITY_SCHEDULE'))
        live_tag_ops = False
        dataset_image_policies=[]
        dataset_batch_sizes=[]
        for d in datasets:
            for key in sorted(set(d) - {'folder_path', 'dataset_path','caption_type','batch_size','type','cache_text_embeddings',
                                       'resolution', 'caption_ext', 'flip_x', 'flip_y', 'flip_captions', 'caption_upside_down', 'buckets','bucket_tolerance','random_crop','random_scale','scale',
                                       'is_reg', 'prior_reg', 'mask_path', 'kohaku_qwen_mask_cache', 'kohaku_qwen_mask_floor', 'kohaku_subject_boost', 'kohaku_subject_boost_strength', 'controls', 'default_caption', 'trigger_word',
                                       'control_path','control_path_1','control_path_2','control_path_3',
                                       'control_from_same_folder','num_controls_from_same_folder','control_transparent_color',
                                       'full_size_control_images',
                                       'caption_dropout_rate', 'cache_latents_to_disk', 'num_repeats',
                                       'shuffle_tokens', 'token_dropout_rate', 'keep_tokens', 'random_triggers', 'random_triggers_max',
                                       'network_weight', 'loss_multiplier', 'kohaku_pair', 'mask_min_value', 'invert_mask', 'alpha_mask',
                                       'num_frames', 'shrink_video_to_frames', 'use_short_captions', 'kohaku_aitk_mask_blur'}):
                errors.append('Unmapped dataset setting: ' + key)
            if d.get('type','image') not in ('image','sd'):
                errors.append('Only MOSS image datasets are supported')
            batch_override=d.get('batch_size')
            if batch_override is not None and (type(batch_override) is not int or batch_override<1):
                errors.append('Per-dataset batch size must be a positive integer')
                batch_override=None
            dataset_batch_sizes.append(batch_override)
            resolutions = d.get('resolution',512)
            if type(resolutions) is int:
                resolutions=[resolutions]
            if (not isinstance(resolutions, list) or not resolutions or any(type(v) is not int or v <= 0 or v % 16 for v in resolutions)):
                errors.append('Dataset resolutions must be positive multiples of 16')
                dataset_resolutions.append([1024])
            else:
                dataset_resolutions.append(resolutions)
                areas.update(v * v for v in resolutions)
            image_fields={'buckets','bucket_tolerance','random_crop','random_scale','scale'}
            qs={k:d.get(k,v) for k,v in {'buckets':True,'bucket_tolerance':64,
                        'random_crop':False,'random_scale':False,'scale':1.}.items()}
            policy_image=None
            if any(k in d for k in image_fields):
                tolerance=qs['bucket_tolerance']
                if (any(type(qs[key]) is not bool for key in ('buckets','random_crop','random_scale'))
                        or type(tolerance) is not int or tolerance<16 or tolerance%16
                        or type(qs['scale']) not in (float,int) or not math.isfinite(qs['scale'])
                        or not .01 <= qs['scale'] <= 8):
                    errors.append('Dataset crop settings require boolean flags, a bucket step divisible by 16, and scale 0.01..8')
                elif qs['buckets'] and (qs['random_scale'] or qs['scale']!=1. or tolerance>min(dataset_resolutions[-1])):
                    errors.append('Bucketed training currently requires scale one and a bucket step no larger than its resolution')
                elif (qs['random_crop'] or qs['random_scale']) and d.get('cache_latents_to_disk'):
                    errors.append('Live random crops cannot use a persistent latent cache in this profile')
                else:
                    policy_image=qs
            dataset_image_policies.append(policy_image)
            folder_path=d.get('folder_path')
            dataset_path=d.get('dataset_path')
            path=dataset_path or folder_path or ''
            if not isinstance(path,str) or not path.strip():
                errors.append('A dataset folder or manifest path is required')
                path=''
            if folder_path and dataset_path and folder_path!=dataset_path:
                errors.append('Dataset folder_path and dataset_path disagree')
            manifest=Path(path).suffix.lower()=='.json'
            extension = d.get('caption_type') or d.get('caption_ext', 'txt')
            if not isinstance(extension, str) or not re.fullmatch(r'\.?[A-Za-z0-9_-]+', extension):
                errors.append('Caption extension must be a simple file extension')
                extension = 'txt'
            extension = '.' + extension.lstrip('.')
            short = d.get('use_short_captions', False)
            if type(short) is not bool:
                errors.append('Use short captions must be a boolean')
                short = False
            if short and extension.lower() != '.json' and not manifest:
                errors.append('Short captions currently require JSON sidecars')
            flip_x = d.get('flip_x', False)
            flip_y = d.get('flip_y', False)
            flip_captions=d.get('flip_captions',False)
            upside_down=d.get('caption_upside_down',False)
            if type(flip_x) is not bool or type(flip_y) is not bool:
                errors.append('Horizontal and vertical flips must be booleans')
                flip_x, flip_y = False, False
            if type(flip_captions) is not bool:
                errors.append('Rewrite directions on flip must be a boolean')
                flip_captions=False
            if flip_captions and (official_edit is None or not (flip_x or flip_y)):
                errors.append('Rewrite directions on flip requires an official MOSS Edit target flip')
            if type(upside_down) is not bool:
                errors.append('Label vertical flips as upside down must be a boolean')
                upside_down=False
            if upside_down and (official_edit is None or not flip_y):
                errors.append('Label vertical flips as upside down requires Flip Y in an official MOSS Edit profile')
            if flip_y and not virtual_flips and official_edit is None:
                errors.append('Vertical flips require ordinary image folders without native region masks or Element Boost')
            use_virtual_flip = virtual_flips and (flip_x or flip_y)
            used_virtual_flips |= use_virtual_flip
            native_flip = flip_x and not use_virtual_flip and official_edit is None
            horizontal_flips.add(native_flip)
            dataset_flip_flags.append(native_flip)
            is_reg = d.get('is_reg', False)
            prior_reg = d.get('prior_reg', False)
            if type(is_reg) is not bool or type(prior_reg) is not bool:
                errors.append('Regularization flags must be booleans')
                is_reg, prior_reg = False, False
            if d.get('controls'):
                errors.append('Control inputs are not mapped')
            regularization_rows.append(is_reg)
            prior_regularization_flags.append(prior_reg)
            mask_root = d.get('mask_path')
            policy = None
            random_mask_blur = d.get('kohaku_aitk_mask_blur', False)
            if type(random_mask_blur) is not bool:
                errors.append('Random mask blur must be a boolean')
            if random_mask_blur is True and not (mask_root or d.get('alpha_mask') is True):
                errors.append('Random mask blur requires image alpha or an external mask directory')
            invert_mask = d.get('invert_mask', False)
            alpha_mask = d.get('alpha_mask', False)
            if type(invert_mask) is not bool or type(alpha_mask) is not bool:
                errors.append('Invert mask and image alpha mask must be booleans')
            if alpha_mask is True and mask_root not in (None, ''):
                errors.append('Choose the image alpha or an external mask directory, not both')
            elif alpha_mask is True or mask_root not in (None, ''):
                floor = d.get('mask_min_value', 0.1)
                if not alpha_mask and (not isinstance(mask_root, str) or not mask_root.strip()):
                    errors.append('External mask directory must be a nonempty path')
                elif type(floor) not in (int, float) or not math.isfinite(floor) or not 0 <= floor <= 1:
                    errors.append('Mask minimum must be between zero and one')
                else:
                    policy = {'folder':mask_root, 'floor':float(floor), 'invert':bool(invert_mask),
                              'alpha':alpha_mask is True}
                    if random_mask_blur is True:
                        policy['random_blur'] = True
            elif invert_mask is True:
                errors.append('Invert mask requires image alpha or an external mask directory')
            ai_cache = d.get('kohaku_qwen_mask_cache')
            if ai_cache not in (None, ''):
                boost_floor = d.get('kohaku_qwen_mask_floor', .75)
                if edit_mode or manifest:
                    errors.append('AI Element Boost currently requires a regular MOSS Base image folder')
                elif mask_root or alpha_mask or invert_mask or random_mask_blur or flip_options.get('ELEMENT_BOOST'):
                    errors.append('AI Element Boost cannot be combined with another mask source or legacy Element Boost')
                elif type(ai_cache) is not str or not ai_cache.strip():
                    errors.append('AI Element Boost needs a prepared cache directory')
                elif type(boost_floor) not in (int, float) or not math.isfinite(boost_floor) or not 0 < boost_floor <= 1:
                    errors.append('AI Element Boost base weight must be greater than zero and at most one')
                else:
                    try:
                        receipt = validate_cache(ai_cache, path, extension or 'txt')
                        policy = {'folder':ai_cache, 'floor':float(boost_floor), 'invert':False,
                                  'alpha':False, 'ai_element_boost_cache_sha256':receipt}
                    except (ValueError, OSError) as exc:
                        errors.append(str(exc))
            if native_edit_masks:
                policy = {'native_sidecar':True, 'floor':float(flip_options.get('MASK_FLOOR',.1))}
            external_mask_policies.append(policy)
            default_caption = d.get('default_caption')
            if default_caption is not None and not isinstance(default_caption, str):
                errors.append('Default caption must be text')
                default_caption = None
            dataset_trigger = d.get('trigger_word')
            if dataset_trigger is not None and not isinstance(dataset_trigger, str):
                errors.append('Dataset trigger word must be text or null')
                dataset_trigger = None
            dataset_trigger = trigger if dataset_trigger is None else dataset_trigger
            dataset_trigger_values.append(dataset_trigger)
            if dataset_trigger != trigger:
                if flip_options.get('DOP_ENABLED'):
                    errors.append('Dataset-specific triggers are not yet supported with native DOP options')
            cache_latents = d.get('cache_latents_to_disk', False)
            if type(cache_latents) is not bool:
                errors.append('Disk latent caching must be a boolean')
                dataset_latent_cache_flags.append(False)
            else:
                latent_caches.add(cache_latents)
                dataset_latent_cache_flags.append(cache_latents)
            dropout = d.get('caption_dropout_rate', 0)
            if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout <= 1:
                errors.append('Caption dropout must be a finite number between 0 and 1')
                dataset_dropout_rates.append(0.0)
            else:
                dropouts.add(float(dropout))
                dataset_dropout_rates.append(float(dropout))
            if d.get('num_frames', 1) != 1:
                errors.append('Video datasets are not supported')
            repeats = d.get('num_repeats', 1)
            if type(repeats) is not int or repeats < 1:
                errors.append('Dataset repeats must be a positive integer')
                repeats = 1
            network_scale = d.get('network_weight', 1)
            if type(network_scale) not in (int, float) or not math.isfinite(network_scale):
                errors.append('Dataset network weight must be finite')
                network_scale = 1
            dataset_network_scales.append(float(network_scale))
            loss_multiplier = d.get('loss_multiplier', 1)
            if type(loss_multiplier) not in (int, float) or not math.isfinite(loss_multiplier) or loss_multiplier < 0:
                errors.append('Dataset loss multiplier must be a finite nonnegative number')
                loss_multiplier = 1
            if is_reg:
                loss_multiplier *= reg_weight
            pair = d.get('kohaku_pair')
            has_controls=any(d.get(k) for k in ('control_path','control_path_1','control_path_2','control_path_3'))
            same_folder=d.get('control_from_same_folder',False)
            count=d.get('num_controls_from_same_folder',1)
            color=d.get('control_transparent_color',[0,0,0])
            full_ref=d.get('full_size_control_images',True)
            if type(same_folder) is not bool or type(count) is not int or not 1<=count<=4:
                errors.append('Same-folder MOSS control count must be an integer from one to four')
                same_folder,count=False,1
            if (not isinstance(color,(list,tuple)) or len(color)!=3 or
                    any(type(c) is not int or not 0<=c<=255 for c in color) or type(full_ref) is not bool):
                errors.append('MOSS reference preprocessing needs three RGB bytes and a boolean full-size setting')
                color,full_ref=[0,0,0],True
            if (has_controls or same_folder or list(color)!=[0,0,0] or not full_ref) and official_edit is None:
                errors.append('Control folders require an official MOSS edit preset')
            if manifest and (edit_mode or use_virtual_flip or priority_requested or policy
                    or flip_options.get('MASKED_TRAINING') or flip_options.get('ELEMENT_BOOST')):
                errors.append('JSON manifests currently support ordinary MOSS without flips, external masks or caption priorities')
            if official_edit is not None:
                from kohakumoss.training.edit_mode.aitk_controls import ordered_control_folders
                try:
                    controls=[str(p) for p in ordered_control_folders(d)]
                    if (not controls and not same_folder) or (controls and same_folder) or pair:
                        raise ValueError('Official MOSS editing needs ordered control folders or same-folder controls, not both or native pairs')
                except ValueError as exc:
                    errors.append(str(exc))
                    controls=[]
                if flip_x or flip_y:
                    official_target_flips=True
                if list(color)!=[0,0,0] or not full_ref:
                    official_edit.setdefault('source_reference_preprocessing',{})[str(len(translated))]=[list(color),full_ref]
                translated.append({'source':'aitk_moss_control_folder','path':path,
                    **({'same_folder_count':count} if same_folder else {}),
                    'control_paths':controls,**({'native_sidecars':True} if native_edit_masks else {}),'txt_as':'nl','extension':extension,'use_short':short,
                    **({'flip_x':flip_x,'flip_y':flip_y} if flip_x or flip_y else {}),
                    **({'flip_captions':True} if flip_captions else {}),
                    **({'caption_upside_down':True} if upside_down else {}),
                    'weight':float(repeats),'loss_weight':float(loss_multiplier)})
            elif edit_mode:
                if path.lower().endswith('.jsonl') and (extension.lower() != '.txt' or short):
                    errors.append('JSONL edit manifests use their instruction field and do not use caption sidecar options')
                if pair is None:
                    pair = {}
                if not isinstance(pair, dict) or set(pair) - {'source_dir', 'target_dir', 'caption_dir'}:
                    errors.append('Paired dataset configuration contains unsupported fields')
                    pair = {}
                if any(value is not None and (not isinstance(value, str) or not value.strip()) for value in pair.values()):
                    errors.append('Paired dataset folder names must be nonempty strings')
                custom_pair = extension.lower() != '.txt' or short or bool(default_caption)
                translated.append({'source': 'edit_pairs', 'path': path,
                                   'weight': float(repeats), 'loss_weight': float(loss_multiplier), **pair,
                                   **({'extension': extension, 'use_short': short, 'default_caption': default_caption or ''} if custom_pair else {})})
            else:
                if pair:
                    errors.append('Paired dataset settings require edit training to be enabled')
                source = ('aitk_image_manifest' if manifest else 'aitk_flip_folder' if use_virtual_flip else
                          'folder' if extension.lower() == '.txt' else 'aitk_caption_folder')
                translated.append({'source': source, 'path': path,
                                   **({'txt_as':'nl'} if not manifest else {}),
                                   'weight': float(repeats), 'loss_weight': float(loss_multiplier),
                                   **({'extension': extension, 'use_short': short} if source != 'folder' else {}),
                                   **({'flip_x': flip_x, 'flip_y': flip_y} if use_virtual_flip else {})})
            shuffle = d.get('shuffle_tokens', False)
            tag_rate = d.get('token_dropout_rate', 0.)
            tag_keep = d.get('keep_tokens', 0)
            random_triggers=d.get('random_triggers') or []
            if isinstance(random_triggers,str):
                try:
                    random_triggers=Path(random_triggers).read_text(encoding='utf-8-sig').splitlines()
                except OSError as exc:
                    errors.append(f'Random trigger list file cannot be read: {exc}')
                    random_triggers=[]
            if not isinstance(random_triggers,list) or any(not isinstance(v,str) for v in random_triggers):
                errors.append('Random triggers must be a list of text values or a text-file path')
                random_triggers=[]
            random_triggers=[v.strip() for v in random_triggers if v.strip()]
            random_max=d.get('random_triggers_max',1)
            if type(random_max) is not int or random_max<1 or (random_triggers and random_max>len(random_triggers)):
                errors.append('Maximum random triggers must be positive and no greater than the list size')
                random_max=1
            if (type(shuffle) is not bool or type(tag_rate) not in (int, float) or
                    not math.isfinite(tag_rate) or not 0 <= tag_rate <= 1 or
                    type(tag_keep) is not int or tag_keep < 0):
                errors.append('Tag operations require a boolean shuffle, rate in [0,1] and nonnegative keep count')
                shuffle, tag_rate, tag_keep = False, 0., 0
            if shuffle or tag_rate or random_triggers:
                if priority_requested:
                    errors.append('Tag operations require captions without caption priorities')
                live_tag_ops = True
                translated[-1]['caption'] = {'template':'aitk_tag_caption', 'default':default_caption or '',
                    'trigger':dataset_trigger,'prepend_trigger':not is_reg,
                    'dropout':float(tag_rate),'keep':tag_keep,'shuffle':shuffle,
                    'random_triggers':random_triggers,'random_triggers_max':random_max}
            elif priority_requested and default_caption:
                if edit_mode:
                    errors.append('Default caption for caption-priority scheduling requires an ordinary image folder')
                else:
                    try:
                        from kohakumoss.training.caption_priority import variants
                        variants(default_caption)
                    except ValueError as exc:
                        errors.append(f'Default caption for caption-priority scheduling must be structured: {exc}')
                    else:
                        translated[-1].update(source='aitk_priority_fallback_folder',
                                              fallback_caption=default_caption,
                                              extension=extension, use_short=short)
            elif not priority_requested and (default_caption or dataset_trigger):
                translated[-1]['caption'] = {'template': 'aitk_default_caption', 'default': default_caption or '', 'trigger': dataset_trigger}
                if is_reg:
                    translated[-1]['caption']['prepend_trigger'] = False
        if (len(dropouts) > 1 or len(latent_caches) > 1) and flip_options.get('KANDINSKY_UPSCALE'):
            if flip_options.get('NUM_WORKERS') != 0:
                errors.append('Per-dataset dropout or latent caching with Kandinsky requires NUM_WORKERS=0')
        if 'gradient_accumulation_steps' in raw_train:
            raw_train=dict(raw_train)
            legacy=raw_train.pop('gradient_accumulation_steps')
            if 'gradient_accumulation' in raw_train and raw_train['gradient_accumulation']!=legacy:
                errors.append('Gradient accumulation aliases disagree')
            else:
                raw_train['gradient_accumulation']=legacy
        dataset_text_flags=[d.get('cache_text_embeddings',False) for d in datasets]
        if any(type(flag) is not bool for flag in dataset_text_flags):
            errors.append('Dataset text embedding cache flag must be a boolean')
        dataset_text_prefill=any(flag is True for flag in dataset_text_flags)
        if dataset_text_prefill and not all(flag is True for flag in dataset_text_flags) and raw_train.get('cache_text_embeddings') is not True:
            errors.append('AI Toolkit requires every dataset to enable text caching when set per dataset')
        if dataset_text_prefill:
            raw_train={**raw_train,'cache_text_embeddings':True}
        try:
            train = translate_train(raw_train)
        except (KeyError, ValueError, TypeError, UnsupportedSettings) as exc:
            train = {}
            errors.append(str(exc))
        draft = {**train, **outputs, 'WEIGHTS': model.get('name_or_path', ''), 'ALGO': algo,
                 'DIM': network.get('linear'), 'ALPHA': network.get('linear_alpha'), 'DATASETS': translated,
                 'CAPTION': {'template': 'nl'}, 'TEXT_DROP': max(dropouts, default=0.0),
                 'LATENT_CACHE': 'online' if True in latent_caches else 'off',
                 'FLIP': horizontal_flips == {True}}
        if draft['LATENT_CACHE'] == 'online':
            draft['LATENT_DRAW'] = 'sample'
        if compile_model:
            if (edit_mode or draft.get('PRECISION')!='bf16' or raw_train.get('train_text_encoder')
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(raw_train.get(key) for key in ('blank_prompt_preservation','diff_output_preservation','do_cfg'))
                    or raw_train.get('timestep_type')=='next_sample'
                    or any(flip_options.get(key) for key in ('CAPTION_PRIORITY_SCHEDULE','SDA_ENABLED',
                         'MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED'))):
                errors.append('Native block compilation currently needs ordinary BF16 transformer adapter training without extra objectives')
            else:
                draft['COMPILE']='model' if whole_model_compile else 'block'
        if included or excluded:
            from skins.adapter_target_filters import target_filter_preset
            draft['PRESET']=target_filter_preset(included,excluded)
        if 'skip_first_sample' in raw_train or 'disable_sampling' in raw_train:
            draft['SAMPLE_AT_START'] = not raw_train.get('skip_first_sample', False) and not raw_train.get('disable_sampling', False)
        if raw_train.get('disable_sampling', False):
            draft['SAMPLE_EVERY'] = 0
        pool=raw_train.get('pool_datasets')
        if pool is not None and type(pool) is not bool:
            errors.append('Pool datasets must be a boolean')
            pool=None
        has_source_batch=any(n is not None and n!=draft.get('BATCH_SIZE') for n in dataset_batch_sizes)
        if has_source_batch and pool is None:
            pool=False
        if pool is not None:
            dataset_image_policies=[policy or {'buckets':True,'bucket_tolerance':min(64,min(sizes)),
                                     'random_crop':False,'random_scale':False,'scale':1.}
                                    for policy,sizes in zip(dataset_image_policies,dataset_resolutions,strict=True)]
        policies=any(dataset_image_policies)
        bucket_modes={bool((policy or {}).get('buckets',True)) for policy in dataset_image_policies}
        if len(bucket_modes)>1:
            errors.append('AI Toolkit needs the same bucketing mode on every dataset')
        if policies and bucket_modes=={False} and any(d.get('batch_size') is not None for d in datasets):
            errors.append('Per-dataset batch size is only valid with buckets')
        if has_source_batch:
            default_batch=draft.get('BATCH_SIZE',1)
            dataset_batch_sizes=[n if n is not None else default_batch for n in dataset_batch_sizes]
            draft['BATCH_SIZE']=max([default_batch,*dataset_batch_sizes])
        if (policies or pool is not None) and edit_mode:
            errors.append('Explicit crop or pooled batching is not yet verified with edit datasets')
        if len(areas) == 1 and len(horizontal_flips) <= 1 and not policies and pool is None:
            draft['TARGET_AREA'] = next(iter(areas))
        elif areas:
            draft['TARGET_AREA'] = max(areas)
            draft['RESOLUTION_MODE'] = 'aitk_dataset_resolutions'
            draft['PLANNER_KWARGS'] = {'dataset_resolutions': dataset_resolutions}
            if policies:
                draft['PLANNER_KWARGS']['image_policies']=dataset_image_policies
                if bucket_modes=={False}:
                    draft['PLANNER_KWARGS']['drop_last']=False
            if pool is not None:
                draft['PLANNER_KWARGS']['pool']=pool
            if has_source_batch:
                draft['PLANNER_KWARGS']['dataset_batch_sizes']=dataset_batch_sizes
            if len(horizontal_flips) > 1:
                draft['PLANNER_KWARGS']['dataset_flips'] = dataset_flip_flags
            if process.get('kohaku_options', {}).get('RESOLUTION_SCHEDULE'):
                errors.append('Per-dataset resolution or flip choices cannot yet be combined with resolution scheduling')
            if process.get('kohaku_options', {}).get('KANDINSKY_UPSCALE'):
                errors.append('Per-dataset resolution or flip choices cannot yet be combined with Kandinsky upscaling')
            options = process.get('kohaku_options', {})
            if len(areas) > 1 and options.get('STATIC_NOISE_FILE') and options.get('STATIC_NOISE_FIT', 'strict') == 'strict':
                errors.append('Multiple resolutions with imported noise require center-crop fitting')
        if algo == 'lokr':
            factor = network.get('lokr_factor', -1)
            full = network.get('lokr_full_rank', False)
            if type(factor) is not int or (factor != -1 and factor < 1) or type(full) is not bool:
                errors.append('LoKr factor must be -1 or a positive integer and full-rank must be a boolean')
            else:
                draft['ALGO_KWARGS'] = {'factor': factor, 'full_matrix': full}
                if full:
                    # A full Kronecker matrix uses unit scale in AI Toolkit and LyCORIS.
                    draft['ALPHA'] = draft['DIM']
        exact_resume=flip_options.get('STRICT_RESUME_RECIPE',False)
        if type(exact_resume) is not bool:
            errors.append('STRICT_RESUME_RECIPE must be a boolean')
            exact_resume=False
        resume_rate=flip_options.get('RESUME_LR_OVERRIDE')
        if resume_rate is not None and (type(resume_rate) not in (int,float) or not math.isfinite(resume_rate) or resume_rate<=0):
            errors.append('Resume learning rate must be positive and finite')
            resume_rate=None
        if 'kohaku_options' in process:
            from skins.kohaku_features import merge
            try:
                draft = merge(draft, {k:v for k,v in process['kohaku_options'].items() if k not in {'ELEMENT_BOOST_MODEL_ROOT','STRICT_RESUME_RECIPE','RESUME_LR_OVERRIDE','RESUME_CONTROL_CHANGES','LOW_VRAM_FULL','TRAIN_ATTENTION_BACKEND','ALLOW_RESUME_ATTENTION_CHANGE','ARC_XPU_FULL_PROBE','ARC_XPU_FULL','ARC_XPU_EDIT'}})
            except UnsupportedSettings as exc:
                errors.append(str(exc))
        if official_edit is not None:
            draft['EDIT_TRAINING']=True
        if not draft.get('TEXT_ENCODER') and (imported_text or default_convrot_text):
            draft['TEXT_ENCODER'] = imported_text or default_convrot_text
        if not draft.get('VAE') and imported_vae:
            draft['VAE'] = imported_vae
        stock_mode=str(draft.get('WEIGHTING','')).startswith('aitk_stock_')
        if raw_train.get('timestep_type') == 'weighted' and not stock_mode and process.get('kohaku_options', {}).get('WEIGHTING', 'aitk_bell') != 'aitk_bell':
            errors.append('Weighted timesteps conflict with the explicit Kohaku loss weighting')
        if stock_mode:
            from skins.compile_profile import is_base_model
            exact_resume=True
        if stock_mode and (edit_mode or not is_base_model(model)
                or draft.get('LOSS')!='mse' or draft.get('PRECISION')!='bf16' or draft.get('BATCH_SIZE')!=1
                or draft.get('GRAD_ACC')!=1 or raw_train.get('do_cfg') or raw_train.get('train_text_encoder')
                or (raw_train.get('optimizer_params') or {}).get('fused')
                or raw_train.get('t0_loss_target') or raw_train.get('do_fft_loss')
                or raw_train.get('target_norm_std') or raw_train.get('diffusion_feature_extractor_path')
                or raw_train.get('blank_prompt_preservation') or raw_train.get('diff_output_preservation')
                or raw_train.get('inverted_mask_prior') or any(external_mask_policies)
                or any(draft.get(k) for k in ('MASKED_TRAINING','SDA_ENABLED','DISTILL_WEIGHT',
                    'DOP_ENABLED','ELEMENT_BOOST','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE'))):
            errors.append('Stock timestep weighting currently requires ordinary single-image BF16 Base MSE with no other objective')
        if model.get('layer_offloading') is True:
            from skins.offloading import plan as offload_plan
            explicit = process.get('kohaku_options', {})
            if any(key in explicit for key in ('STREAM', 'STREAM_RESIDENT')) or any(key in (explicit.get('TEXT_ENCODE') or {}) for key in ('memory','stream_resident')):
                errors.append('Layer offloading conflicts with explicit Kohaku streaming placement')
            else:
                try:
                    placement = offload_plan(model.get('layer_offloading_transformer_percent', 1.0),
                                             model.get('layer_offloading_text_encoder_percent', 1.0),
                                             draft.get('TEXT_ENCODER', ''), draft.get('PLATO_CONFIG', ''))
                    draft.update({k:v for k,v in placement.items() if k != 'TEXT_ENCODE'})
                    draft['TEXT_ENCODE'] = {**(draft.get('TEXT_ENCODE') or {}), **placement['TEXT_ENCODE']}
                except (OSError, ValueError, TypeError) as exc:
                    errors.append('Layer offloading: ' + str(exc))
        if model.get('low_vram') is True:
            if draft.get('STREAM', 'ring') == 'off':
                errors.append('Low-VRAM mode conflicts with disabled transformer streaming')
            else:
                draft.setdefault('STREAM', 'ring')
                draft.setdefault('STREAM_RESIDENT', 2)
            text_plan = draft.get('TEXT_ENCODE') or {}
            if not isinstance(text_plan, dict) or text_plan.get('memory', 'ring') not in ('ring', 'offload', 'cpu'):
                errors.append('Low-VRAM mode requires a streamed or offloaded text encoder')
            else:
                draft['TEXT_ENCODE'] = {**{'memory':'ring', 'stream_resident':2}, **text_plan}
        if transformer_convrot and draft.get('BASE_PRECISION') not in (None, 'auto'):
            errors.append('ConvRot transformer quantization requires Kohaku transformer precision auto')
        if transformer_w4 and draft.get('BASE_PRECISION') not in (None, 'auto'):
            errors.append('W4A8 transformer weights require Kohaku transformer precision auto')
        if text_convrot and (draft.get('TEXT_ENCODE') or {}).get('precision', 'auto') != 'auto':
            errors.append('ConvRot text quantization requires text encoder precision auto')
        if text_w4 and (draft.get('TEXT_ENCODE') or {}).get('precision', 'auto') not in ('auto', 'w4a8'):
            errors.append('W4A8 text weights require text encoder precision auto or w4a8')
        if transformer_int8:
            from skins.compile_profile import is_base_model
            if (not is_base_model(model) or edit_mode
                    or draft.get('BASE_PRECISION') not in (None, 'auto', 'int8')
                    or draft.get('INT8_COMPUTE')):
                errors.append('AI Toolkit int8 maps only to MOSS Base weight-only INT8, without a conflicting transformer precision or INT8 compute')
            else:
                draft['BASE_PRECISION'] = 'int8'
        if stock_uintx_bits:
            from skins.compile_profile import is_base_model
            if (not is_base_model(model) or edit_mode or algo != 'lora'
                    or areas != {256**2} or draft.get('PRECISION') != 'bf16'
                    or draft.get('OPTIMIZER') != 'adamw'
                    or draft.get('BATCH_SIZE') != 1 or draft.get('GRAD_ACC') != 1
                    or draft.get('STREAM') != 'ring' or draft.get('SAMPLE_EVERY', 0)
                    or draft.get('BASE_PRECISION') not in (None, 'auto', 'int8')
                    or draft.get('INT8_COMPUTE') or model.get('compile') or model.get('quantize_te')
                    or any(external_mask_policies) or any(regularization_rows)
                    or raw_train.get('loss_type', 'mse') != 'mse'
                    or any(raw_train.get(k) for k in ('do_cfg', 'do_fft_loss', 't0_loss_target',
                        'target_norm_std', 'inverted_mask_prior', 'diffusion_feature_extractor_path',
                        'diff_output_preservation', 'blank_prompt_preservation'))):
                errors.append('Stock UIntX needs 256px MOSS Base BF16 LoRA with ring streaming, AdamW MSE, batch and accumulation one, no masks, extra objectives, previews, compile or encoder quantization')
            else:
                draft['BASE_PRECISION'] = 'int8'
                exact_resume = True
        if transformer_fp8:
            if draft.get('BASE_PRECISION') not in (None, 'auto', 'fp8'):
                errors.append('AI Toolkit float8 quantization conflicts with the selected transformer precision')
            else:
                draft['BASE_PRECISION'] = 'fp8'
        if text_fp8:
            text_plan = draft.get('TEXT_ENCODE') or {}
            if not isinstance(text_plan, dict) or text_plan.get('precision', 'auto') not in ('auto', 'fp8'):
                errors.append('AI Toolkit float8 text quantization conflicts with the selected encoder precision')
            else:
                draft['TEXT_ENCODE'] = {**text_plan, 'precision':'fp8'}
        if raw_train.get('blank_prompt_preservation', False) and train:
            if 'BLANK_PRESERVE_WEIGHT' in process.get('kohaku_options', {}):
                errors.append('AI Toolkit blank preservation conflicts with a custom blank preservation weight')
            else:
                draft['BLANK_PRESERVE_WEIGHT'] = float(raw_train.get('blank_prompt_preservation_multiplier', 1.0))
                draft.setdefault('TEACHER', 'weights')
                draft.setdefault('TEACHER_PRECISION', draft.get('BASE_PRECISION') or 'auto')
        aitk_dop = bool(raw_train.get('diff_output_preservation', False) and train)
        dop_class = raw_train.get('diff_output_preservation_class', '')
        dop_dataset_triggers = None
        if aitk_dop:
            # Native DOP needs one nonempty setting to activate the branch. For
            # source-specific jobs the runtime computes every row's actual prompt.
            dop_activation_trigger = trigger or next((t for t in dataset_trigger_values if t), '')
            if not dop_activation_trigger:
                errors.append('AI Toolkit differential preservation requires a job or dataset trigger word')
            if any(t != trigger for t in dataset_trigger_values):
                dop_dataset_triggers = dataset_trigger_values
            if not isinstance(dop_class, str):
                errors.append('Differential preservation replacement class must be text')
                dop_class = ''
            if any(key in process.get('kohaku_options', {}) for key in ('DOP_ENABLED', 'DOP_TRIGGER', 'DOP_CLASS', 'DOP_WEIGHT', 'DOP_EVERY')):
                errors.append('AI Toolkit differential preservation conflicts with custom DOP settings')
            draft.update(DOP_ENABLED=True, DOP_TRIGGER=dop_activation_trigger, DOP_CLASS=dop_class,
                         DOP_WEIGHT=float(raw_train.get('diff_output_preservation_multiplier', 1.0)), DOP_EVERY=1)
        if aitk_dop and (raw_train.get('optimizer_params') or {}).get('fused'):
            # DOP joins the main loss in one backward. If blank preservation is
            # enabled, the wife-profile shim keeps blank's separate second pass.
            if (edit_mode or draft.get('PRECISION') != 'bf16' or draft.get('LOSS') != 'mse'
                    or raw_train.get('train_text_encoder')
                    or any(draft.get(key) for key in ('SDA_ENABLED','MASKED_TRAINING','ELEMENT_BOOST',
                        'CAPTION_PRIORITY_SCHEDULE','POSITIVE_CONTRAST_ENABLED','DISTILL_WEIGHT'))):
                errors.append('Fused differential preservation requires ordinary BF16 MSE transformer training with no auxiliary objective other than blank preservation')
        if official_edit is not None:
            if draft.get('TEXT_CACHE')=='online':
                official_edit['cache_text']=True
                draft['TEXT_CACHE']='off'  # official text cache keys include references
            if draft.get('LATENT_CACHE')=='online':
                official_edit['reference_cache_flags']=dataset_latent_cache_flags
            dropout_text_only=model_kwargs.get('dropout_text_only',process.get('type')=='sd_trainer')
            if type(dropout_text_only) is not bool:
                errors.append('Official edit text-only cached dropout must be a boolean')
            elif dropout_text_only and official_edit.get('cache_text') and any(dataset_dropout_rates):
                official_edit['dropout_text_only']=True

            if (draft.get('PRECISION')!='bf16' or draft.get('LOSS')!='mse' or
                    any(regularization_rows) or (raw_train.get('optimizer_params') or {}).get('fused') or
                    (draft.get('MASKED_TRAINING') and not any(external_mask_policies)) or
                    any(draft.get(key) for key in ('PLATO_KEY','DOP_ENABLED','SDA_ENABLED',
                        'ELEMENT_BOOST','CAPTION_PRIORITY_SCHEDULE','POSITIVE_CONTRAST_ENABLED','BLANK_PRESERVE_WEIGHT',
                        'TRAIN_QWEN_TEXT','KANDINSKY_UPSCALE','RESOLUTION_SCHEDULE','EDIT_SAMPLE_IMAGES'))):
                errors.append('Official MOSS edit currently needs BF16 MSE with frozen 9B, no regularization or auxiliary objective')
            if draft.get('SAMPLE_EVERY',0):
                if not official_preview_controls or any(not p for p in official_preview_controls):
                    errors.append('Each official MOSS edit preview needs at least one ctrl_img reference')
            else:
                official_preview_controls=official_preview_vision=None
        external_masks_active = any(external_mask_policies)
        masked_fused_blank = (external_masks_active and not edit_mode and algo=='lora'
            and len(external_mask_policies)==1 and areas=={768**2} and draft.get('PRECISION')=='bf16'
            and draft.get('BATCH_SIZE')==1 and draft.get('GRAD_ACC')==1
            and draft.get('OPTIMIZER')=='automagic3' and raw_train.get('timestep_type')=='linear'
            and raw_train.get('loss_type','mse')=='mse'
            and not raw_train.get('do_cfg') and not raw_train.get('inverted_mask_prior')
            and not any(regularization_rows) and not any(raw_train.get(k) for k in
                ('do_fft_loss','t0_loss_target','target_norm_std','diffusion_feature_extractor_path'))
            and raw_train.get('blank_prompt_preservation') is True
            and (raw_train.get('optimizer_params') or {}).get('fused') is True
            and all(policy and (bool(policy.get('folder')) != bool(policy.get('alpha')))
                    and not policy.get('invert') and not policy.get('random_blur')
                    for policy in external_mask_policies))
        # Stock applies the dataset mask only to the task loss, not the
        # independent DOP pass. Kohaku's ordinary DOP already has that split.
        masked_dop = (
            external_masks_active and aitk_dop and not edit_mode and algo == 'lora'
            and areas == {256**2} and len(external_mask_policies) == 1
            and all(policy and policy.get('folder') and not policy.get('alpha')
                    and not policy.get('invert') and not policy.get('random_blur')
                    for policy in external_mask_policies)
            and draft.get('PRECISION') == 'bf16' and draft.get('OPTIMIZER') == 'adamw'
            and draft.get('BATCH_SIZE') == draft.get('GRAD_ACC') == 1
            and raw_train.get('loss_type', 'mse') == 'mse'
            and raw_train.get('timestep_type') == 'linear'
            and not (raw_train.get('optimizer_params') or {}).get('fused')
            and not any(regularization_rows)
            and not any(raw_train.get(k) for k in ('blank_prompt_preservation',
                'do_cfg', 'inverted_mask_prior', 'do_fft_loss', 't0_loss_target',
                'target_norm_std', 'diffusion_feature_extractor_path'))
        )
        if external_masks_active:
            if ((edit_mode and official_edit is None) or flip_options.get('NUM_WORKERS') != 0 or
                    flip_options.get('MASKED_TRAINING') is False or
                    any(draft.get(key) for key in ('ELEMENT_BOOST', 'KANDINSKY_UPSCALE',
                        'MASK_PRIOR_WEIGHT', 'SDA_ENABLED', 'CAPTION_PRIORITY_SCHEDULE')) or
                    (draft.get('DOP_ENABLED') and not masked_dop) or
                    (not masked_fused_blank and (draft.get('BLANK_PRESERVE_WEIGHT')
                        or (raw_train.get('optimizer_params') or {}).get('fused')))):
                errors.append('Dataset masks need zero loader workers and no upscaling. With fused blank preservation use one alpha- or file-masked 768px Base BF16 LoRA dataset, Linear MSE, batch and accumulation one, and no other objective.')
            draft['MASKED_TRAINING'] = True
        fused_blank = bool(raw_train.get('blank_prompt_preservation') and (raw_train.get('optimizer_params') or {}).get('fused'))
        if fused_blank and ((draft.get('MASKED_TRAINING') and not masked_fused_blank)
                or any(draft.get(key) for key in ('SDA_ENABLED', 'ELEMENT_BOOST',
                'CAPTION_PRIORITY_SCHEDULE', 'POSITIVE_CONTRAST_ENABLED', 'EDIT_TRAINING'))):
            errors.append('AI Toolkit fused blank preservation with additional training objectives is not yet supported')
        priority_dataset_triggers = None
        if draft.get('CAPTION_PRIORITY_SCHEDULE'):
            if any(t != trigger for t in dataset_trigger_values):
                priority_dataset_triggers = dataset_trigger_values
                from kohakumoss.training.caption_priority import PrioritySchedule
                try:
                    schedule = PrioritySchedule(draft['CAPTION_PRIORITY_SCHEDULE'])
                    if any(weights['trigger'] > 0 for _,weights in schedule.phases):
                        explicit = draft.get('CAPTION_PRIORITY_TRIGGER', '')
                        if not explicit and not all(dataset_trigger_values):
                            errors.append('Trigger-only caption priority needs a trigger for every dataset')
                        elif not explicit:
                            draft['CAPTION_PRIORITY_TRIGGER'] = dataset_trigger_values[0]
                except (ValueError, TypeError, AttributeError) as exc:
                    errors.append(f'Invalid caption priority schedule: {exc}')
            if trigger and not draft.get('CAPTION_PRIORITY_TRIGGER'):
                draft['CAPTION_PRIORITY_TRIGGER'] = trigger
        if draft.get('PLATO_KEY') and draft.get('TEXT_CACHE') != 'off':
            errors.append('The 2B Plato encoder does not yet support text embedding caching')
        preserve_active = bool(preserve_trigger and any(t and rate>0 for t,rate in zip(dataset_trigger_values,dataset_dropout_rates,strict=True)))
        per_dataset_preservation = dataset_trigger_values if preserve_active and any(t!=trigger for t in dataset_trigger_values) else None
        workers = draft.get('NUM_WORKERS')
        worker_caption_policy = False
        worker_priority_policy = None
        wants_worker_priority = bool(draft.get('CAPTION_PRIORITY_SCHEDULE') and (trigger or priority_dataset_triggers))
        if workers is None and (live_tag_ops or per_dataset_preservation is not None or wants_worker_priority):
            # AI Toolkit imports do not carry Kohaku's worker-selection field.
            draft['NUM_WORKERS'] = workers = 0
        if workers != 0 and (live_tag_ops or per_dataset_preservation is not None or wants_worker_priority or
                             (preserve_active and aitk_dop and type(workers) is int and workers > 0)):
            if type(workers) is not int or workers < 1:
                errors.append('Select an explicit loader worker count for tag operations, priority triggers or dataset-specific dropout preservation')
            elif (any(regularization_rows) or
                  any(draft.get(key) for key in ('RESOLUTION_SCHEDULE', 'KANDINSKY_UPSCALE', 'TRAIN_QWEN_TEXT'))):
                errors.append('Multi-worker caption processing does not support resolution schedules, Kandinsky, regularization or text encoder training')
            else:
                worker_caption_policy = True
                if wants_worker_priority:
                    worker_priority_policy = {'trigger':trigger, 'dataset_triggers':priority_dataset_triggers,
                                              'preserve':preserve_active}
        sample_loss = any(d['loss_weight'] != 1.0 for d in translated)
        if sample_loss and (edit_mode or
                (draft.get('MASKED_TRAINING') and not external_masks_active) or
                (raw_train.get('optimizer_params') or {}).get('fused') or
                any(draft.get(key) for key in ('ELEMENT_BOOST', 'POSITIVE_CONTRAST_ENABLED',
                    'DOP_ENABLED', 'SDA_ENABLED', 'BLANK_PRESERVE_WEIGHT',
                    'CAPTION_PRIORITY_SCHEDULE', 'DISTILL_WEIGHT', 'TRAIN_QWEN_TEXT'))):
            errors.append('Dataset loss multipliers require ordinary training with no extra loss, native region mask, or fused optimizer')
        alternate_reg = raw_train.get('reg_batch_schedule','mixed')=='alternating'
        if alternate_reg and (not any(regularization_rows) or all(regularization_rows)
                              or flip_options.get('NUM_WORKERS')!=0 or draft.get('RESOLUTION_SCHEDULE')
                              or draft.get('KANDINSKY_UPSCALE') or any(prior_regularization_flags)):
            errors.append('Alternating regularization requires separate main and regularization folders, workers zero and no prior or resolution schedule')
        if any(regularization_rows) and (edit_mode or (not alternate_reg and draft.get('BATCH_SIZE') != 1)
                or draft.get('GRAD_ACC') != 1 or (raw_train.get('optimizer_params') or {}).get('fused')
                or any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','CAPTION_PRIORITY_SCHEDULE',
                        'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','TRAIN_QWEN_TEXT',
                        'POSITIVE_CONTRAST_ENABLED'))):
            errors.append('Ordinary regularization needs accumulation one, and batch one unless alternating; auxiliary and fused objectives are unavailable')
        network_scales_active = any(value != 1. for value in dataset_network_scales)
        packed_scale = network_scales_active and draft.get('BATCH_SIZE', 1) > 1
        if network_scales_active and not packed_scale and 0. in dataset_network_scales:
            errors.append('Zero network weight is supported only in the packed LoRA profile')
        if network_scales_active and (algo != 'lora' or
                draft.get('GRAD_ACC') != 1 or edit_mode or sample_loss or
                (raw_train.get('optimizer_params') or {}).get('fused') or
                any(draft.get(key) for key in ('ELEMENT_BOOST', 'POSITIVE_CONTRAST_ENABLED',
                    'DOP_ENABLED', 'SDA_ENABLED', 'BLANK_PRESERVE_WEIGHT', 'CAPTION_PRIORITY_SCHEDULE',
                    'DISTILL_WEIGHT', 'TRAIN_QWEN_TEXT', 'RESOLUTION_SCHEDULE', 'KANDINSKY_UPSCALE'))):
            errors.append('Dataset network weight requires ordinary LoRA, accumulation one, and no additional objective or resolution schedule')
        teacher_prior = any(prior_regularization_flags)
        inverted_prior = bool(raw_train.get('inverted_mask_prior',False) and train)
        if inverted_prior:
            if (not external_masks_active or edit_mode or draft.get('BATCH_SIZE')!=1
                    or draft.get('GRAD_ACC')!=1 or draft.get('LOSS')!='mse'
                    or draft.get('WEIGHTING','none')!='none' or sample_loss or network_scales_active
                    or any(regularization_rows) or teacher_prior
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(policy is not None and policy['floor']<=0 for policy in external_mask_policies)
                    or any(draft.get(key) for key in ('MASK_PRIOR_WEIGHT','ELEMENT_BOOST','DOP_ENABLED',
                         'SDA_ENABLED','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE','DISTILL_WEIGHT',
                         'TRAIN_QWEN_TEXT','POSITIVE_CONTRAST_ENABLED','KANDINSKY_UPSCALE'))):
                errors.append('Inverted mask prior requires file or alpha dataset masks with positive floor, ordinary MSE, batch and accumulation one, and no other weighting or preservation objective')
            else:
                draft['MASK_PRIOR_WEIGHT']=float(raw_train.get('inverted_mask_prior_multiplier',.5))
        if teacher_prior and (edit_mode or draft.get('GRAD_ACC') != 1 or
                network_scales_active or (raw_train.get('optimizer_params') or {}).get('fused') or
                any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','CAPTION_PRIORITY_SCHEDULE',
                    'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','TRAIN_QWEN_TEXT',
                    'RESOLUTION_SCHEDULE','KANDINSKY_UPSCALE','POSITIVE_CONTRAST_ENABLED'))):
            errors.append('Teacher-prior regularization requires ordinary training with accumulation one and no extra objectives, fused optimization or resolution schedule')
        if neuron_dropout:
            if (algo!='lora' or edit_mode or draft.get('PRECISION')!='bf16'
                    or network_scales_active or teacher_prior or inverted_prior
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(key) for key in ('TRAIN_QWEN_TEXT','DOP_ENABLED',
                       'SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','CAPTION_PRIORITY_SCHEDULE'))):
                errors.append('Adapter neuron dropout requires ordinary BF16 transformer-only LoRA without auxiliary objectives or network weights')
            # This native knob makes mode changes rebind the layer. The skin
            # intercepts only the training forward to dropout the rank activations.
            draft['DROPOUT']={'input':float(neuron_dropout)}
        if draft.get('LOSS')=='aitk_pseudo_huber' and (
                edit_mode or teacher_prior or (draft.get('MASKED_TRAINING') and not external_masks_active) or
                (raw_train.get('optimizer_params') or {}).get('fused') or
                any(draft.get(key) for key in ('ELEMENT_BOOST','MASK_PRIOR_WEIGHT','CAPTION_PRIORITY_SCHEDULE',
                    'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT',
                    'TRAIN_QWEN_TEXT','POSITIVE_CONTRAST_ENABLED'))):
            errors.append('AI Toolkit pseudo-Huber requires ordinary training without native region masks, fused optimizers or auxiliary losses')
        x0=raw_train.get('t0_loss_target',False)
        explicit_x0=None
        equalize=raw_train.get('t0_velocity_equiv_weight',False)
        if type(x0) is not bool or type(equalize) is not bool or (equalize and not x0):
            errors.append('Timestep-zero loss flags must be booleans; velocity-equivalent weighting requires the timestep-zero target')
        elif x0:
            shift=raw_train.get('timestep_shift',1.)
            task_loss=raw_train.get('loss_type','mse')
            nonquadratic=task_loss in ('mae','pseudo_huber')
            if not nonquadratic and (raw_train.get('timestep_dynamic_shift') or (type(shift) in (int,float) and shift < 1.)):
                errors.append('Timestep-zero loss requires a fixed shift of at least 1 so reconstruction sigma cannot fall below 0.001')
            if (edit_mode or external_masks_active or sample_loss or network_scales_active
                    or any(regularization_rows) or teacher_prior or draft.get('PRECISION')!='bf16'
                    or raw_train.get('timestep_type')!='linear' or draft.get('TIMESTEP')!='aitk_linear'
                    or task_loss not in ('mse','mae','pseudo_huber') or draft.get('WEIGHTING','none')!='none'
                    or (nonquadratic and (draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or compile_model
                        or raw_train.get('timestep_dynamic_shift') or raw_train.get('do_fft_loss')))
                    or raw_train.get('do_cfg') or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(k) for k in ('MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED','SDA_ENABLED',
                           'BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','TRAIN_QWEN_TEXT','CAPTION_PRIORITY_SCHEDULE',
                           'POSITIVE_CONTRAST_ENABLED','KANDINSKY_UPSCALE'))):
                errors.append('Timestep-zero loss requires ordinary unmasked BF16 Base training with Linear and no conflicting objectives; MAE and pseudo-Huber require batch and accumulation one, fixed shift and compilation off')
            elif nonquadratic:
                explicit_x0={'loss':task_loss,'equalize':equalize}
            else:
                draft['WEIGHTING']='aitk_x0_velocity_equiv' if equalize else 'x0'
        std_enabled=raw_train.get('target_norm_std',False)
        std_value=raw_train.get('target_norm_std_value',1.0)
        target_std=None
        if type(std_enabled) is not bool or type(std_value) not in (int,float) or not math.isfinite(std_value) or std_value<=0:
            errors.append('Target prediction standard deviation requires a boolean and a positive finite value')
        elif std_enabled:
            if (edit_mode or algo not in ('lora','loha','lokr') or raw_train.get('do_cfg')
                    or raw_train.get('timestep_type')!='linear' or draft.get('TIMESTEP')!='aitk_linear'
                    or x0 or draft.get('LOSS')!='mse' or raw_train.get('loss_type','mse')!='mse'
                    or draft.get('WEIGHTING','none')!='none' or draft.get('PRECISION')!='bf16'
                    or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or sample_loss or teacher_prior
                    or external_masks_active or network_scales_active or any(regularization_rows)
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(k) for k in ('MASKED_TRAINING','ELEMENT_BOOST','BLANK_PRESERVE_WEIGHT',
                           'DOP_ENABLED','SDA_ENABLED','DISTILL_WEIGHT','TRAIN_QWEN_TEXT',
                           'POSITIVE_CONTRAST_ENABLED','CAPTION_PRIORITY_SCHEDULE','KANDINSKY_UPSCALE'))):
                errors.append('Target prediction standard deviation needs unmasked BF16 Base MSE adapter training, Linear, batch and accumulation one, and no auxiliary objectives')
            else:
                target_std=float(std_value)
        fft_enabled=raw_train.get('do_fft_loss',False)
        fft_scale=raw_train.get('do_fft_velocity_equiv_weight',False)
        fft_config=None
        if type(fft_enabled) is not bool or type(fft_scale) is not bool or (fft_scale and not fft_enabled):
            errors.append('FFT flags must be booleans; velocity weighting requires FFT loss')
        elif fft_enabled:
            if (edit_mode or algo not in ('lora','loha','lokr') or raw_train.get('do_cfg')
                    or raw_train.get('timestep_type')!='linear' or draft.get('TIMESTEP')!='aitk_linear'
                    or x0 or std_enabled or draft.get('LOSS')!='mse' or raw_train.get('loss_type','mse')!='mse'
                    or draft.get('WEIGHTING','none')!='none' or draft.get('PRECISION')!='bf16'
                    or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or sample_loss or teacher_prior
                    or external_masks_active or network_scales_active or any(regularization_rows)
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(k) for k in ('MASKED_TRAINING','ELEMENT_BOOST','BLANK_PRESERVE_WEIGHT',
                           'DOP_ENABLED','SDA_ENABLED','DISTILL_WEIGHT','TRAIN_QWEN_TEXT',
                           'POSITIVE_CONTRAST_ENABLED','CAPTION_PRIORITY_SCHEDULE','KANDINSKY_UPSCALE'))):
                errors.append('FFT magnitude loss needs ordinary unmasked Base MSE with Linear, batch/accumulation one, and no auxiliary objectives')
            else:
                fft_config={'equalize':fft_scale}
        requested_dfe=raw_train.get('diffusion_feature_extractor_path')
        # Pasted stock AI Toolkit v5 runs v4's forward; corrected recovery is opt-in.
        dfe_path='v4' if requested_dfe=='v5' else 'v5' if requested_dfe=='v5_recovery' else requested_dfe
        dfe_weight=raw_train.get('diffusion_feature_extractor_weight',1.)
        siglip_dfe=dfe_path in ('v4','v5')
        fixed_dfe=dfe_path=='v3'
        sapiens_dfe=dfe_path=='v9'
        dino_dfe=dfe_path=='v6'
        dfe_weights=raw_train.get('moss_siglip_fixed_features_path' if fixed_dfe else
                                  'moss_siglip_features_path' if siglip_dfe else
                                  'moss_sapiens2_features_path' if sapiens_dfe else
                                  'moss_dinov3_features_path' if dino_dfe else
                                  'moss_tipsv2_features_path' if dfe_path in ('v7','v8') else 'moss_vgg16_features_path')
        dfe_config=None
        if dfe_path is not None:
            if (dfe_path not in ('v3','v4','v5','v6','v7','v8','v9','v10') or type(dfe_weight) not in (int,float) or not math.isfinite(dfe_weight)
                    or dfe_weight<=0 or not isinstance(dfe_weights,str) or not dfe_weights.lower().endswith('.safetensors')
                    or not Path(dfe_weights).is_file()):
                errors.append('Select v3, v4 (stock v5 alias), v5_recovery, v6, v7, v8, v9 or v10 and the matching local feature safetensors file, with a positive loss weight')
            elif (edit_mode or algo!='lora' or draft.get('OPTIMIZER')!='adamw' or raw_train.get('disable_sampling') is not True or raw_train.get('do_cfg')
                    or raw_train.get('timestep_type')!='linear' or draft.get('TIMESTEP')!='aitk_linear'
                    or x0 or std_enabled or fft_enabled or draft.get('LOSS')!='mse' or raw_train.get('loss_type','mse')!='mse'
                    or draft.get('WEIGHTING','none')!='none' or draft.get('PRECISION')!='bf16'
                    or areas!={256**2} or draft.get('LATENT_CACHE')=='online' or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or sample_loss or teacher_prior
                    or external_masks_active or network_scales_active or any(regularization_rows)
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(k) for k in ('MASKED_TRAINING','ELEMENT_BOOST','BLANK_PRESERVE_WEIGHT',
                           'DOP_ENABLED','SDA_ENABLED','DISTILL_WEIGHT','TRAIN_QWEN_TEXT',
                           'POSITIVE_CONTRAST_ENABLED','CAPTION_PRIORITY_SCHEDULE','KANDINSKY_UPSCALE'))):
                errors.append('Perceptual loss needs unmasked 256px Base LoRA with AdamW, no previews or latent caching, batch/accumulation one, and no additional objectives')
            elif (siglip_dfe or fixed_dfe or sapiens_dfe or dino_dfe) and (not all(Path(dfe_weights).with_name(n).is_file() for n in
                                       ('config.json','preprocessor_config.json')) or Path(dfe_weights).name!='model.safetensors'
                                  or raw_train.get('num_train_timesteps',1000)!=1000
                                  or raw_train.get('timestep_shift',1.)!=1. or raw_train.get('timestep_dynamic_shift')
                                  or draft.get('CLEAN_END_SHARE')):
                errors.append('SigLIP, Sapiens2 and DINOv3 perceptual paths need the local vision model and its two config files, with the standard linear sigma grid')
            elif fixed_dfe and (not isinstance(raw_train.get('moss_vgg16_features_path'),str)
                                or not raw_train['moss_vgg16_features_path'].lower().endswith('.safetensors')
                                or not Path(raw_train['moss_vgg16_features_path']).is_file()):
                errors.append('V3 also needs local ImageNet VGG16 feature safetensors')
            else:
                from hashlib import file_digest
                with Path(dfe_weights).open('rb') as weights_file:
                    fingerprint=file_digest(weights_file,'sha256').hexdigest()
                dfe_config={'weights':dfe_weights,'weight':float(dfe_weight),'fingerprint':fingerprint}
                if dfe_path in ('v7','v8'):
                    from skins.aitk_dfe_tips import MODEL_SHA256
                    if fingerprint!=MODEL_SHA256:
                        errors.append('v7/v8 require the verified Google TIPSv2 B14 DPT safetensors file')
                    dfe_config['variant']=dfe_path
                if sapiens_dfe:
                    from skins.aitk_dfe_v9 import MODEL_SHA256
                    if fingerprint!=MODEL_SHA256:
                        errors.append('v9 requires the verified Meta Sapiens2 1B backbone safetensors')
                if dino_dfe:
                    from skins.aitk_dfe_v6 import MODEL_SHA256
                    if fingerprint!=MODEL_SHA256:
                        errors.append('v6 requires the verified Meta DINOv3 ViT-H+ backbone safetensors')
                if siglip_dfe or fixed_dfe or sapiens_dfe or dino_dfe:
                    dfe_config['variant']=dfe_path
                    dfe_config['asset_configs']={}
                    for name in ('config.json','preprocessor_config.json'):
                        with Path(dfe_weights).with_name(name).open('rb') as config_file:
                            dfe_config['asset_configs'][name]=file_digest(config_file,'sha256').hexdigest()
                if fixed_dfe:
                    vgg=raw_train['moss_vgg16_features_path']
                    with Path(vgg).open('rb') as vgg_file:
                        dfe_config['vgg_fingerprint']=file_digest(vgg_file,'sha256').hexdigest()
                    dfe_config['vgg_weights']=vgg
                draft['VAE_ENCODE']={**(draft.get('VAE_ENCODE') or {}),'memory':'resident'}
        spatial=raw_train.get('loss_type') if raw_train.get('loss_type') in ('wavelet','band','stepped') else None
        stepped_grid=None
        dynamic_recovery=False
        if spatial=='stepped':
            mode=raw_train.get('timestep_type')
            shift=raw_train.get('timestep_shift',1.)
            kws=draft.get('TIMESTEP_KWARGS') or {}
            fixed_shift=(mode=='shift' and draft.get('TIMESTEP')=='aitk_training_grid'
                         and kws.get('kind')=='shift' and kws.get('num_timesteps')==1000
                         and kws.get('shift')==shift and .1<=shift<=10.)
            standard=mode=='linear' and shift==1.
            if raw_train.get('timestep_dynamic_shift', False):
                dynamic_recovery=(mode=='shift' and draft.get('TIMESTEP')=='aitk_training_grid'
                                  and kws.get('kind')=='linear' and kws.get('num_timesteps')==1000
                                  and kws.get('shift')==1. and not draft.get('CLEAN_END_SHARE'))
                if not dynamic_recovery:
                    errors.append('Dynamic Stepped Recovery requires the 1000-level FlowMatch grid without clean-end sampling')
            elif not (standard or fixed_shift) or raw_train.get('num_train_timesteps',1000)!=1000:
                errors.append('Stepped recovery requires a 1000-level FlowMatch grid: unshifted linear or explicit fixed shift from 0.1 to 10')
            elif fixed_shift:
                stepped_grid={'shift':shift}
        spatial_fused_blank=(spatial in ('stepped','wavelet','band') and draft.get('OPTIMIZER')=='automagic3' and fused_blank)
        if spatial and (edit_mode or external_masks_active or sample_loss or network_scales_active
                or any(regularization_rows) or teacher_prior or draft.get('PRECISION')!='bf16'
                or ((raw_train.get('optimizer_params') or {}).get('fused') and not spatial_fused_blank)
                or (draft.get('BLANK_PRESERVE_WEIGHT') and not spatial_fused_blank)
                or any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED',
                     'SDA_ENABLED','CAPTION_PRIORITY_SCHEDULE','DISTILL_WEIGHT',
                     'TRAIN_QWEN_TEXT','POSITIVE_CONTRAST_ENABLED','KANDINSKY_UPSCALE'))):
            errors.append('Spatial MOSS losses need an unmasked BF16 Base transformer adapter without other objectives; fused use requires the Automagic3 blank-preservation profile')
        offset=raw_train.get('noise_offset',0.)
        count=raw_train.get('optimal_noise_pairing_samples',1)
        consistent=raw_train.get('force_consistent_noise',False)
        cap=raw_train.get('max_loss')
        cap_debug=raw_train.get('max_loss_debug',False)
        noise_cfg=loss_cap=None
        if (type(offset) not in (int,float) or not math.isfinite(offset) or offset<0 or
                type(count) is not int or abs(count)>256 or type(consistent) is not bool):
            errors.append('Noise offset must be nonnegative, optimal noise candidate count must be between -256 and 256, and consistent noise must be a boolean')
        else:
            selected=int(abs(count)>1)+bool(offset)+bool(consistent)
            if selected>1 or (selected and draft.get('STATIC_NOISE_FILE')):
                errors.append('Choose one AI Toolkit noise mode and do not combine it with imported noise')
            elif consistent:
                draft['FIXED_IMAGE_NOISE']=True
            elif selected:
                if (draft.get('FIXED_IMAGE_NOISE') or edit_mode or any(draft.get(key) for key in ('SDA_ENABLED','DISTILL_WEIGHT'))):
                    errors.append('Noise offset and optimal pairing need ordinary MOSS without competing noise sources or SDA')
                noise_cfg={'offset':float(offset),'candidates':count}
        if type(cap_debug) is not bool or (cap is not None and (type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0)):
            errors.append('Maximum loss must be positive and finite, with a boolean debug flag')
        elif cap is not None:
            if (draft.get('GRAD_ACC')!=1 or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(key) for key in ('BLANK_PRESERVE_WEIGHT','DOP_ENABLED','CAPTION_PRIORITY_SCHEDULE'))):
                errors.append('A maximum loss cap needs accumulation one and a non-fused optimizer without separately backpropagated objectives')
            loss_cap={'value':float(cap),'debug':cap_debug}
        next_sample=None
        if raw_train.get('timestep_type')=='next_sample':
            if (edit_mode or draft.get('PRECISION')!='bf16' or sample_loss or network_scales_active or external_masks_active
                    or spatial or any(regularization_rows) or noise_cfg
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(key) for key in ('DOP_ENABLED','BLANK_PRESERVE_WEIGHT','SDA_ENABLED',
                        'CAPTION_PRIORITY_SCHEDULE','TRAIN_QWEN_TEXT','MASKED_TRAINING','ELEMENT_BOOST','DISTILL_WEIGHT'))):
                errors.append('Next-sample currently supports ordinary BF16 unmasked transformer adapters without extra objectives or modified noise')
            next_sample={'steps':raw_train.get('next_sample_timesteps',8),'shift':raw_train.get('timestep_shift',1.)}
        cfg_train=None
        wants_cfg=raw_train.get('do_cfg',False)
        cfg_scale=raw_train.get('cfg_scale',1.)
        cfg_rescale=raw_train.get('cfg_rescale')
        neg=raw_train.get('negative_prompt') or ''
        if (type(wants_cfg) is not bool or type(cfg_scale) not in (float,int) or not math.isfinite(cfg_scale)
                or cfg_scale<0 or (cfg_rescale is not None and (type(cfg_rescale) not in (int,float)
                    or not math.isfinite(cfg_rescale) or cfg_rescale<0)) or not isinstance(neg,str)):
            errors.append('Training CFG requires a boolean enable flag, finite nonnegative scales and a text negative prompt')
        elif wants_cfg:
            if (edit_mode or next_sample or spatial or external_masks_active or dataset_text_prefill
                    or raw_train.get('unload_text_encoder') or any(regularization_rows) or teacher_prior
                    or draft.get('PRECISION')!='bf16'
                    or ((raw_train.get('optimizer_params') or {}).get('fused') and
                        (raw_train.get('optimizer')!='automagic3' or areas!={768**2} or
                         draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or
                         draft.get('LOSS')!='mse' or x0 or std_enabled or fft_enabled))
                    or any(draft.get(key) for key in ('DOP_ENABLED','BLANK_PRESERVE_WEIGHT','SDA_ENABLED',
                         'MASKED_TRAINING','CAPTION_PRIORITY_SCHEDULE','TRAIN_QWEN_TEXT','DISTILL_WEIGHT'))):
                errors.append('Training CFG currently needs ordinary unmasked BF16 transformer adapters and an online frozen encoder')
            cfg_train={'scale':float(cfg_scale),'rescale':cfg_rescale,'negative':neg}
            if neg and len(neg)<1024 and ('/' in neg or chr(92) in neg) and Path(neg).is_file():
                try:
                    path=Path(neg)
                    if (path.suffix.casefold()!='.txt' or path.stat().st_size>64*1024
                            or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1):
                        raise ValueError('CFG negative-prompt file requires UTF-8 .txt, at most 64 KiB, batch and accumulation one')
                    rows=[row.strip() for row in path.read_text(encoding='utf-8-sig').splitlines() if row.strip()]
                    if not 1<=len(rows)<=32 or any(len(row)>1500 for row in rows):
                        raise ValueError('CFG negative-prompt file needs 1 to 32 nonblank lines up to 1500 characters each')
                    cfg_train['negative_pool']=rows
                except (ValueError,OSError) as exc:
                    errors.append(str(exc))
        ema_artifact = bool(draft.get('EMA'))
        raw_ema = raw_train.get('ema_config') or {}
        ema_feedback = None
        if ema_artifact and isinstance(raw_ema,dict) and (raw_ema.get('use_feedback') or raw_ema.get('param_multiplier',1.)!=1.):
            ema_feedback = {'feedback_rate':float(raw_ema.get('feedback_rate',.001)) if raw_ema.get('use_feedback') else 0.,
                            'param_multiplier':float(raw_ema.get('param_multiplier',1.))}
        if ema_artifact and (algo not in ('lora','loha','lokr') or (edit_mode and official_edit is None) or draft.get('TRAIN_QWEN_TEXT')
                             or draft.get('PRECISION')!='bf16'):
            errors.append('AI Toolkit EMA previews and exports need a BF16 transformer-only adapter (ordinary images or official edit)')
        if init_lora and (algo!='lora' or draft.get('PRECISION')!='bf16' or draft.get('TRAIN_QWEN_TEXT')):
            errors.append('Pretrained LoRA warm start requires a BF16 transformer-only LoRA')
        from skins.aitk_outputs import save_dtype_for
        save_dtype = save_dtype_for(process.get('save') or {})
        save_style='diffusion_model' if (process.get('save') or {}).get('save_format') in ('safetensors','diffusers') else None
        if save_dtype != 'bf16' and draft.get('TRAIN_QWEN_TEXT'):
            errors.append('Non-BF16 text-encoder adapter exports are not yet supported')
        if (draft.get('KANDINSKY_UPSCALE') or draft.get('TEXT_CACHE') == 'online' or draft.get('LATENT_CACHE') == 'online') and draft.get('OUTPUT_DIR') and draft.get('RUN_NAME'):
            # Cache files belong to this run, rather than the source dataset.
            draft['CACHE_DIR'] = str(Path(draft['OUTPUT_DIR']) / draft['RUN_NAME'] / 'cache')
        resume_controls=flip_options.get('RESUME_CONTROL_CHANGES') or []
        if (not isinstance(resume_controls,list) or any(not isinstance(name,str) or name not in ('grad_clip','loss_cap') for name in resume_controls)
                or len(set(resume_controls))!=len(resume_controls)):
            errors.append('Resume controls may contain grad_clip and loss_cap once each')
            resume_controls=[]
        if resume_controls and (not exact_resume or (raw_train.get('optimizer_params') or {}).get('fused')
                or edit_mode or draft.get('PRECISION')!='bf16' or draft.get('TRAIN_QWEN_TEXT')
                or draft.get('GRAD_ACC')!=1 or any(draft.get(key) for key in
                  ('DOP_ENABLED','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE'))):
            errors.append('Explicit resume controls require strict resume and an ordinary non-fused BF16 transformer profile')
        if draft.get('OPTIMIZER') in (*DADAPT_OPTIMIZERS,'prodigy8bit','automagic4','automagic2','automagic','automagicexperiment','adamconvrot'):
            from skins.resume_lr import constant_rate_schedule as dadapt_constant_rate
            if (edit_mode or algo!='lora' or areas!={256**2} or draft.get('PRECISION')!='bf16'
                    or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1
                    or not dadapt_constant_rate(draft.get('SCHEDULE'),allow_warmup=False)
                    or resume_rate is not None or raw_train.get('disable_sampling') is not True
                    or raw_train.get('timestep_type')!='linear' or raw_train.get('loss_type','mse')!='mse'
                    or raw_train.get('do_cfg') or x0 or std_enabled or fft_enabled or dfe_config is not None
                    or external_masks_active or any(regularization_rows) or teacher_prior
                    or any(draft.get(k) for k in ('MASKED_TRAINING','BLANK_PRESERVE_WEIGHT','DOP_ENABLED',
                           'SDA_ENABLED','DISTILL_WEIGHT','TRAIN_QWEN_TEXT'))):
                label={'prodigy8bit':'Prodigy 8-bit','automagic4':'Automagic4','automagic2':'Automagic2','automagic':'Legacy Automagic','automagicexperiment':'Experimental Automagic','adamconvrot':'AdamConvRot'}.get(draft.get('OPTIMIZER'),'D-Adaptation')
                errors.append(f'{label} currently needs 256px unmasked Base BF16 LoRA, batch/accumulation one, constant LR without override, previews off and no auxiliary objectives')
        if draft.get('OPTIMIZER')=='adamconvrot' and {'adamw','min_quant_numel'} & set(draft.get('OPTIMIZER_KWARGS', {})):
            exact_resume=True
        if draft.get('OPTIMIZER')=='adamconvrot' and (raw_train.get('optimizer_params') or {}).get('fused') is True:
            if draft.get('GRAD_CLIP')!=0 or draft.get('EMA') or draft.get('GRAD_ACC')!=1:
                errors.append('In-backward AdamConvRot requires clipping and EMA off, and accumulation one')
            exact_resume=True
            draft.update(MEMORY_PROFILE='manual',STREAM='off',STREAM_RESIDENT=None,
                         OPTIM_STATE='gpu',GRAD_OFFLOAD=False,FUSED_STEP=True,CHECKPOINT='block')
        elif draft.get('OPTIMIZER')=='adamconvrot' and draft.get('FUSED_STEP'):
            errors.append('Select AdamConvRot fused explicitly to enable in-backward stepping')
        if draft.get('OPTIMIZER')=='automagicexperiment':
            ak=draft.get('OPTIMIZER_KWARGS',{})
            if (not ak.get('min_lr',1e-30)<=draft.get('LR',0)<=ak.get('max_lr',1e3)
                    or draft.get('EMA') or draft.get('EPS',0)<=0):
                errors.append('Experimental Automagic needs positive epsilon, EMA off and an initial rate inside its bounds')
            if ak.get('in_backward'):
                if draft.get('GRAD_CLIP')!=0 or draft.get('GRAD_ACC')!=1 or compile_model:
                    errors.append('In-backward Experimental Automagic requires clipping and compilation off, and accumulation one')
                exact_resume=True
                draft.update(MEMORY_PROFILE='manual',STREAM='off',STREAM_RESIDENT=None,
                             OPTIM_STATE='gpu',GRAD_OFFLOAD=False,FUSED_STEP=True,CHECKPOINT='block')
            elif draft.get('FUSED_STEP'):
                errors.append('Select Experimental Automagic fused explicitly to enable in-backward stepping')
        if draft.get('OPTIMIZER')=='automagic':
            ak=draft.get('OPTIMIZER_KWARGS',{})
            if (not ak.get('min_lr',1e-7)<=draft.get('LR',0)<=min(ak.get('max_lr',1e-3),1e-3)
                    or draft.get('FUSED_STEP') or draft.get('EMA')
                    or (raw_train.get('optimizer_params') or {}).get('betas')):
                errors.append('Legacy Automagic needs an initial rate inside its bounds (at most 0.001), non-fused training and EMA off, with no Adam betas')
        if draft.get('OPTIMIZER')=='automagic2':
            ak=draft.get('OPTIMIZER_KWARGS',{})
            if (not ak.get('min_lr',1e-7)<=draft.get('LR',0)<=min(ak.get('max_lr',1e-3),1e-3)
                    or draft.get('GRAD_CLIP')!=0 or draft.get('EMA')
                    or draft.get('GRAD_ACC')!=1 or (raw_train.get('optimizer_params') or {}).get('betas')):
                errors.append('Automagic2 requires clipping and EMA off, no Adam betas and an initial rate inside its bounds (at most 0.001)')
            draft.update(MEMORY_PROFILE='manual',STREAM='off',STREAM_RESIDENT=None,
                         OPTIM_STATE='gpu',GRAD_OFFLOAD=False,FUSED_STEP=True,CHECKPOINT='block')
        if resume_rate is not None:
            from skins.resume_lr import constant_rate_schedule
            fused_auto=(draft.get('OPTIMIZER')=='automagic3' and (raw_train.get('optimizer_params') or {}).get('fused') is True)
            if (draft.get('OPTIMIZER') not in ('adam','adamw','adam8bit','adamw8bit','prodigy',*EXTRA_OPTIMIZERS,'automagic3') or not constant_rate_schedule(draft.get('SCHEDULE'),allow_warmup=not fused_auto)
                    or edit_mode or draft.get('TRAIN_QWEN_TEXT') or draft.get('QWEN_TEXT_ONLY') or draft.get('PRECISION')!='bf16'
                    or ((raw_train.get('optimizer_params') or {}).get('fused') and not fused_auto)
                    or (draft.get('OPTIMIZER')=='automagic3' and not fused_auto)):
                errors.append('Resume LR override needs a supported BF16 transformer optimizer and constant schedule; fused Automagic3 requires no warmup')
        if first_preset:
            if raw_train.get('disable_sampling') is True:
                first_preset = None
            elif ((edit_mode and official_edit is None) or draft.get('TRAIN_QWEN_TEXT') or draft.get('QWEN_TEXT_ONLY')
                  or draft.get('PRECISION')!='bf16' or not draft.get('SAMPLE_EVERY')):
                errors.append('First sample requires BF16 transformer training with periodic previews and supported reference inputs')
        required = ('OUTPUT_DIR', 'RUN_NAME', 'SAVE_EVERY', 'SAMPLE_EVERY')
        for key in required:
            if key not in draft:
                errors.append(f'{key} must be explicitly configured')
        dim, alpha = draft.get('DIM'), draft.get('ALPHA')
        if (draft.get('ALGO') not in ('lora', 'loha', 'lokr', 'full') or type(dim) is not int or dim < 1
                or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0):
            errors.append('Choose LoRA, LoHa, LoKr, or the verified Full Model profile')
        if train and draft.get('OPTIMIZER') not in ('prodigy','automagic3','adam','adam8bit','adamw','adamw8bit',*EXTRA_OPTIMIZERS):
            errors.append('This MOSS optimizer is not mapped')
        if train and draft.get('PRECISION') == 'fp16':
            if (draft.get('FP16_FIX') != 'fp32_residual' or draft.get('BASE_PRECISION') != 'int8' or
                    algo != 'lora' or draft.get('OPTIMIZER') != 'adamw' or draft.get('BATCH_SIZE') != 1 or
                    draft.get('GRAD_ACC') != 1 or teacher_prior or network_scales_active or sample_loss or
                    any(regularization_rows) or edit_mode or
                    any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED',
                        'SDA_ENABLED','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE','TRAIN_QWEN_TEXT',
                        'POSITIVE_CONTRAST_ENABLED'))):
                errors.append('FP16 requires the fp32_residual fix, int8 base, and ordinary batch-one LoRA with AdamW')
        elif draft.get('FP16_FIX') not in (None,'none'):
            errors.append('The FP32 residual fix is only mapped for the validated FP16 profile')
        if draft.get('ELEMENT_BOOST') and draft.get('ELEMENT_BOOST_AREA', 'head') not in ('face', 'head'):
            errors.append('Only face and head Element boost regions are currently available')
        verified_options = {'GROUPED_CAPTION_VIEWS', 'ALLOW_GROUPED_CAPTION_REASSIGN', 'TEXT_ENCODER', 'PLATO_CONFIG', 'PLATO_KEY', 'VAE', 'TEXT_ENCODE',
                            'STREAM', 'STREAM_RESIDENT', 'BASE_PRECISION', 'FP16_FIX', 'NUM_WORKERS',
                            'DATA_SCAN_WORKERS', 'TUNE', 'SAMPLE_AT_START', 'METRICS_LEVEL',
                            'SDA_ENABLED', 'SDA_ANCHOR_WEIGHT', 'SDA_DIVERSITY_WEIGHT',
                            'SDA_HUBER_DELTA', 'SDA_POOL_KERNEL', 'SDA_SKIP_THRESHOLD',
                            'BLANK_PRESERVE_WEIGHT', 'TEACHER', 'TEACHER_PRECISION', 'TEACHER_STREAM',
                            'POSITIVE_CONTRAST_ENABLED', 'POSITIVE_CONTRAST', 'POSITIVE_CONTRAST_BLEND',
                            'POSITIVE_CONTRAST_BLEND_LEFT', 'POSITIVE_CONTRAST_BLEND_RIGHT', 'POSITIVE_CONTRAST_SCHEDULE',
                            'DOP_ENABLED', 'DOP_TRIGGER', 'DOP_CLASS', 'DOP_WEIGHT', 'DOP_EVERY',
                            'MASKED_TRAINING', 'MASK_FLOOR', 'MASK_PRIOR_WEIGHT',
                            'FIXED_IMAGE_NOISE', 'STATIC_NOISE_FILE', 'STATIC_NOISE_FIT',
                            'CLEAN_END_SHARE', 'CLEAN_END_STEPS_PER_EPOCH',
                            'EDIT_TRAINING', 'EDIT_SAMPLE_IMAGES', 'QWEN_TEXT_ALGO', 'QWEN_TEXT_RANK', 'QWEN_TEXT_ALPHA',
                            'RESOLUTION_SCHEDULE', 'CAPTION_PRIORITY_SCHEDULE', 'CAPTION_PRIORITY_TRIGGER',
                            'KANDINSKY_UPSCALE', 'KANDINSKY_MODEL', 'KANDINSKY_REVISION',
                            'KANDINSKY_CREATIVITY', 'KANDINSKY_PYTHON', 'KANDINSKY_WEIGHTS',
                            'ELEMENT_BOOST', 'ELEMENT_BOOST_AREA', 'ELEMENT_BOOST_WEIGHT', 'ELEMENT_BOOST_MODEL_ROOT',
                            'ELEMENT_BOOST_STEPS_PER_EPOCH', 'ELEMENT_BOOST_DETECTOR_PYTHON','STRICT_RESUME_RECIPE','RESUME_LR_OVERRIDE','RESUME_CONTROL_CHANGES','LOW_VRAM_FULL','TRAIN_ATTENTION_BACKEND','ALLOW_RESUME_ATTENTION_CHANGE','ARC_XPU_FULL_PROBE','ARC_XPU_FULL','ARC_XPU_EDIT'}
        additional_options = set(process.get('kohaku_options', {})) - verified_options
        if additional_options:
            errors.append('Kohaku features not yet validated through the queue: ' + ', '.join(sorted(additional_options)))
        quant_note = (' Float8 uses Kohaku’s weight-only FP8 implementation.' if transformer_fp8 or text_fp8 else '')
        if transformer_int8:
            quant_note += ' AI Toolkit int8 uses native Kohaku weight-only INT8, not torchao arithmetic or INT8 compute.'
        if default_convrot_text:
            quant_note += ' ConvRot text encoder resolved from the machine default; an explicit job path takes precedence.'
        if raw_train.get('timestep_dynamic_shift') and draft.get('CLEAN_END_SHARE'):
            quant_note += ' Clean-end share targets the proportion at final sigma <= 0.5 after dynamic shifting; the uniform mix and discrete grid limit extreme percentages.'
        if raw_train.get('blank_prompt_preservation') and raw_train.get('train_text_encoder'):
            quant_note += ' Blank preservation uses the current trainable text encoder for both branches; teacher predictions are detached.'
        if raw_train.get('blank_prompt_preservation') and raw_train.get('loss_type', 'mse') != 'mse':
            quant_note += ' Blank preservation uses the selected training loss.'
        if transformer_fp8:
            quant_note += ' On older GPUs the transformer uses Kohaku’s dequantizing fallback instead of FP8 matrix hardware.'
        if transformer_w4 or text_w4:
            quant_note += ' The 4-bit option uses existing pre-quantized W4A8 weights; it does not quantize a full-precision file.'
        if used_virtual_flips:
            quant_note += ' Ordinary image flips add deterministic orientation variants.'
        if official_target_flips:
            quant_note += ' Official MOSS edit flips augment the target; raw reference images stay unflipped.'
        if any(horizontal_flips):
            quant_note += ' Horizontal flipping uses Kohaku’s random per-occurrence augmentation.'
        if model.get('layer_offloading') is True:
            quant_note += ' Offload percentages are rounded to whole Kohaku streaming slots, with at least two slots while streaming.'
        if model.get('low_vram') is True:
            quant_note += ' Low-VRAM mode uses Kohaku weight streaming and encoder offloading.'
        val_active=raw_train.get('validation_config') is not None
        if val_active:
            from skins.validation_items import validation_settings
            try:
                val=validation_settings(raw_train['validation_config'])
                draft.update(val)
                cadence=draft.get('METRICS_EVERY') or draft.get('LOG_EVERY',10)
                if type(cadence) is int and cadence>0:
                    draft['METRICS_EVERY']=math.gcd(cadence,val['VALIDATE_EVERY'])
            except (ValueError,TypeError,OSError) as exc:
                errors.append(str(exc))
            if (edit_mode or spatial or noise_cfg or loss_cap or next_sample or cfg_train or draft.get('LOSS')!='mse' or draft.get('PRECISION')!='bf16'
                    or teacher_prior or inverted_prior or sample_loss or network_scales_active
                    or alternate_reg or any(regularization_rows)
                    or draft.get('WEIGHTING','none')!='none'
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','TRAIN_QWEN_TEXT',
                        'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','FIXED_IMAGE_NOISE',
                        'STATIC_NOISE_FILE','CAPTION_PRIORITY_SCHEDULE','POSITIVE_CONTRAST_ENABLED','KANDINSKY_UPSCALE'))):
                errors.append('Held-out validation requires ordinary BF16 MSE training without masks, auxiliary objectives or per-source loss/network weights')
        unload_requested=raw_train.get('unload_text_encoder') is True
        if unload_requested and official_edit is not None:
            if workers is None:
                draft['NUM_WORKERS'] = workers = 0
            if (not official_edit.get('cache_text')
                    or draft.get('SAMPLE_AT_START') or workers!=0
                    or live_tag_ops or val_active or any(dataset_dropout_rates)):
                errors.append('Official edit text unload needs cached fixed captions, zero workers and Skip First Sample for the regular preset')
            elif first_preset and any(d.get('same_folder_count',0) for d in translated):
                errors.append('A separate startup preview with encoder release currently requires fixed training references')
            elif draft.get('SAMPLE_EVERY',0) and (
                    not official_preview_controls
                    or len(official_preview_controls)+len((first_preset or {}).get('settings',{}).get('prompts',()))>8
                    or external_masks_active or draft.get('MASKED_TRAINING')
                    or any(draft.get(k) for k in ('DOP_ENABLED','SDA_ENABLED','DISTILL_WEIGHT',
                                                 'BLANK_PRESERVE_WEIGHT','POSITIVE_CONTRAST_ENABLED'))):
                errors.append('Encoder release with periodic previews requires explicit preview references, at most eight total preview rows, and no masks or auxiliary objectives')
            elif any(d.get('same_folder_count',0) for d in translated):
                from skins.aitk_edit_prefill import occurrence_prefill_step_limit
                prefill_step_limit=occurrence_prefill_step_limit(
                    bool(draft.get('MASKED_TRAINING') or external_masks_active or native_edit_masks))
                if (len(translated)!=1 or not translated[0].get('same_folder_count',0)
                        or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1
                        or not 1<=draft.get('STEPS',0)<=prefill_step_limit
                        or (draft.get('MASKED_TRAINING') and not (external_masks_active or native_edit_masks))
                        or any(draft.get(k) for k in ('DOP_ENABLED','SDA_ENABLED','CAPTION_PRIORITY_SCHEDULE',
                            'DISTILL_WEIGHT','BLANK_PRESERVE_WEIGHT','RESOLUTION_SCHEDULE','KANDINSKY_UPSCALE',
                            'POSITIVE_CONTRAST_ENABLED','TRAIN_QWEN_TEXT'))):
                    errors.append(f'Same-folder encoder release requires one same-folder dataset, batch and accumulation one, at most {prefill_step_limit} planned steps, and no auxiliary objectives')
                else:
                    official_edit.update(prefill_release=True,occurrence_prefill=True)
            else:
                official_edit['prefill_release']=True
        unload_text = official_edit is None and (unload_requested or dataset_text_prefill)
        if unload_text:
            if workers is None:
                draft['NUM_WORKERS'] = workers = 0
            if (workers != 0 or edit_mode or (live_tag_ops and raw_train.get('cache_text_embeddings')) or val_active or first_preset
                    or any('neg' in row for row in (per_preview or ()))
                    or any(draft.get(key) for key in ('TRAIN_QWEN_TEXT', 'PLATO_KEY',
                         'CAPTION_PRIORITY_SCHEDULE', 'DOP_ENABLED', 'RESOLUTION_SCHEDULE',
                         'KANDINSKY_UPSCALE',
                         'POSITIVE_CONTRAST_ENABLED', 'SDA_ENABLED', 'DISTILL_WEIGHT'))):
                errors.append('Unload text encoder currently needs frozen Qwen, fixed ordinary captions and previews, and zero workers; live text objectives, edit and validation are not yet supported')
        if per_preview and draft.get('TRAIN_QWEN_TEXT'):
            errors.append('Per-prompt preview overrides currently require transformer-only adapter training')
        if whole_model_compile:
            from skins.compile_profile import whole_model_compile_issue
            compile_issue=whole_model_compile_issue(model, process, draft, algo, edit_mode)
            if compile_issue:
                errors.append(compile_issue)
            else:
                exact_resume=True
        full_profile=algo=='full'
        full_base_lr_resume=False
        arc_probe=process.get('kohaku_options', {}).get('ARC_XPU_FULL_PROBE', False)
        arc_feature=process.get('kohaku_options', {}).get('ARC_XPU_FULL', False)
        arc_full=(arc_probe is True or arc_feature is True)
        if (type(arc_probe) is not bool or type(arc_feature) is not bool
                or (arc_full and not full_profile)):
            errors.append('Intel XPU Full Model flags require boolean opt-in and Full Model training')
        low_vram_full=process.get('kohaku_options', {}).get('LOW_VRAM_FULL', False)
        if type(low_vram_full) is not bool or (low_vram_full and not full_profile):
            errors.append('LOW_VRAM_FULL is a boolean and only applies to Full Model training')
        attention_backend=process.get('kohaku_options', {}).get('TRAIN_ATTENTION_BACKEND','preset')
        allow_attention_change=process.get('kohaku_options', {}).get('ALLOW_RESUME_ATTENTION_CHANGE',False)
        if type(allow_attention_change) is not bool or (allow_attention_change and not full_profile):
            errors.append('Allowing a training attention change requires Full Model training and a boolean opt-in')
        if attention_backend not in ('preset','auto','math','efficient','efficient_strict','cudnn'):
            errors.append('Unsupported MOSS training attention backend')
        elif attention_backend != 'preset' and not full_profile:
            errors.append('Training attention selection requires Full Model training')
        if full_profile:
            ordinary_keys={'TEXT_ENCODER','TEXT_ENCODE','VAE','DATA_SCAN_WORKERS','NUM_WORKERS',
                           'TUNE','METRICS_LEVEL','STRICT_RESUME_RECIPE','BASE_PRECISION','TRAIN_ATTENTION_BACKEND','ALLOW_RESUME_ATTENTION_CHANGE'}
            opts=process.get('kohaku_options',{})
            source_resolutions=[d.get('resolution',[]) for d in process['datasets']]
            if arc_full:
                ordinary_keys.update(('ARC_XPU_FULL_PROBE','ARC_XPU_FULL'))
                if (model.get('arch') not in ('moss_image','moss_image:base') or edit_mode
                        or low_vram_full or attention_backend not in ('auto','math','preset')):
                    errors.append('Intel experimental Full Model requires MOSS Base and a compatible PyTorch attention choice')
                if arc_probe and (len(translated)!=1 or allow_attention_change or draft.get('RESUME')
                                  or draft.get('STEPS')!=6 or not raw_train.get('disable_sampling')):
                    errors.append('Intel six-step smoke test requires one dataset, no previews and no resume')
            if low_vram_full:
                ordinary_keys.add('LOW_VRAM_FULL')
                if any(x not in ([512],512) for x in source_resolutions) or not raw_train.get('disable_sampling'):
                    errors.append('Low-VRAM Full Model requires uniform 512px and no training previews')
            base_resolutions=(([128],128) if arc_probe else
                              ([128],128,[256],256,[512],512,[768],768,[1024],1024) if arc_full else
                              ([512],512) if low_vram_full else ([256],256,[768],768,[1024],1024))
            edit_resolutions=([512],512) if low_vram_full else ([256],256,[768],768)
            full_base = model.get('arch') in ('moss_image','moss_image:base') and not edit_mode
            full_edit = (model.get('arch')=='moss_image:base_edit' and official_edit is not None and
                         len(translated)==1 and len(translated[0].get('control_paths',()))==2 and
                         not translated[0].get('same_folder_count') and not official_target_flips and
                         official_edit['kv_cache'] and official_edit['match_target_res'] and
                         official_edit['control_image_max_pixels']<=1024**2 and official_edit['vlm_max_pixels']<=384**2 and
                         not official_edit.get('source_reference_preprocessing') and
                         (not unload_requested or (source_resolutions in ([[768]],[768]) and
                                                   official_edit.get('prefill_release'))) and
                         all(x in edit_resolutions for x in source_resolutions))
            from skins.resume_lr import constant_rate_schedule
            full_base_lr_resume=(full_base and areas in ({768**2},{1024**2}) and constant_rate_schedule(draft.get('SCHEDULE')))
            if full_base_lr_resume:
                ordinary_keys.add('RESUME_LR_OVERRIDE')
            full_sample=process.get('sample') or {}
            full_rows=full_sample.get('samples') or full_sample.get('prompts') or []
            full_preview=(full_base_lr_resume and len(full_rows)==1 and isinstance(full_rows[0],dict) and
                          all((full_rows[0].get(axis) or full_sample.get(axis,1024))==1024 for axis in ('width','height'))
                          and not per_preview)
            if (not (full_base or full_edit) or
                    not str(model.get('name_or_path','')).casefold().endswith('.safetensors') or
                    model.get('quantize') is not False or model.get('layer_offloading') or compile_model or
                    raw_train.get('optimizer')!='adafactor' or (raw_train.get('optimizer_params') or {}) or
                    raw_train.get('max_grad_norm',0.) not in (None,0.) or
                    draft.get('PRECISION')!='bf16' or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1 or
                    draft.get('LOSS')!='mse' or raw_train.get('loss_type','mse')!='mse' or
                    draft.get('WEIGHTING','none')!='none' or draft.get('TRAIN_QWEN_TEXT') or
                    (not raw_train.get('disable_sampling') and not (full_preview or (arc_feature and not arc_probe))) or (not (low_vram_full or arc_full) and not raw_train.get('cache_text_embeddings')) or
                    raw_train.get('timestep_type')!='linear' or raw_train.get('do_cfg') or
                    any(regularization_rows) or any(dataset_dropout_rates) or live_tag_ops or network_scales_active or
                    any(draft.get(k) for k in ('BLANK_PRESERVE_WEIGHT','DOP_ENABLED','MASKED_TRAINING','EMA',
                                               'FIXED_IMAGE_NOISE','SDA_ENABLED','CLEAN_END_SHARE')) or
                    external_masks_active or inverted_prior or teacher_prior or val_active or init_lora or
                    neuron_dropout or excluded or included or first_preset or set(opts)-ordinary_keys or
                    opts.get('NUM_WORKERS',0)!=0 or any(x not in (base_resolutions if full_base else edit_resolutions) for x in source_resolutions) or len(areas)!=1 or
                    draft.get('SAVE_FORMAT')!='comfy'):
                errors.append('Full Model requires local unquantized MOSS weights, BF16 Adafactor, Linear, batch/accumulation one, clipping off, cached captions, no auxiliary objectives, and Comfy export. With 768px or 1024px Base and a fixed rate, one 1024px preview row is supported. Use Base at uniform 256px/768px/1024px or 256px/768px Base Edit with two fixed reference folders and default reference handling')
            else:
                draft.update(OPTIMIZER='adafactor_bf16_full',OPTIMIZER_KWARGS={},BASE_PRECISION='compute',
                             MEMORY_PROFILE='manual',STREAM='off',STREAM_RESIDENT=None,OPTIM_STATE='gpu',
                             GRAD_OFFLOAD=False,FUSED_STEP=True,CHECKPOINT='block',GRAD_CLIP=0.,KEEP_LAST=1,
                             CHECKPOINT_EXPORT=False,FINAL_CHECKPOINT=True,NUM_WORKERS=0,VAE_ENCODE={'memory':'offload'})
                if attention_backend in ('auto','math','efficient','efficient_strict','cudnn'):
                    draft['TRAIN_ATTENTION_BACKEND']=attention_backend
                if allow_attention_change is True:
                    draft['ALLOW_RESUME_ATTENTION_CHANGE']=True
                if low_vram_full:
                    draft.update(STREAM='swap',STREAM_RESIDENT=2,OPTIM_STATE='stream',
                                 GRAD_OFFLOAD=True,ACT_OFFLOAD=True,STEP_RELEASE='empty_cache',
                                 LATENT_CACHE='off',TEXT_CACHE='off')
                if arc_full:
                    from engines.arc_full_probe import apply_profile
                    apply_profile(draft, smoke=arc_probe)
        arc_edit=process.get('kohaku_options', {}).get('ARC_XPU_EDIT', False)
        if type(arc_edit) is not bool:
            errors.append('ARC_XPU_EDIT must be a boolean opt-in')
        elif arc_edit:
            from engines.arc_edit import apply_profile
            if (arch not in ('moss_image:base_edit', 'moss_image:edit')
                    or model.get('quantize') or transformer_fp8 or text_w4 or text_fp8):
                errors.append('Intel XPU Edit requires an official Edit architecture and BF16 transformer weights')
            try:
                apply_profile(draft, official_edit)
                exact_resume=True
            except ValueError as exc:
                errors.append(str(exc))
        from skins.contrast_schedule import prepare_bridge
        try:
            if prepare_bridge(draft, arch, compile_model=compile_model, edit_mode=edit_mode):
                exact_resume = True
        except ValueError as exc:
            errors.append(str(exc))
        detector_root = process.get('kohaku_options', {}).get('ELEMENT_BOOST_MODEL_ROOT', '')
        if not isinstance(detector_root, str):
            errors.append('Element Boost model root must be a path')
        from subject_boost_job import job_policy
        subject_boost = None
        try:
            if any(d.get('kohaku_subject_boost') is True for d in datasets):
                # The trainer's stock defaults otherwise use workers and offline text.
                draft.setdefault('NUM_WORKERS', 0)
                draft.setdefault('TEXT_CACHE', 'online')
                if unload_text:
                    raise ValueError('Subject Boost requires the frozen text encoder to stay loaded.')
            subject_boost = job_policy(datasets, draft, base=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile,
                                       external_masks=external_masks_active)
            if subject_boost:
                exact_resume = True
        except ValueError as exc:
            errors.append(str(exc))
        from scheduled_job import policy as scheduled_policy
        scheduled = None
        try:
            scheduled = scheduled_policy(process, draft,
                                         base=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile,
                                         external_masks=external_masks_active)
            if scheduled:
                exact_resume = True
                if unload_text or resume_controls or resume_rate is not None or init_lora:
                    raise ValueError('Scheduled updates require exact resume and an online frozen encoder.')
                draft.setdefault('NUM_WORKERS', 0)
                draft.setdefault('TEXT_CACHE', 'online')
                if draft.get('OUTPUT_DIR') and draft.get('RUN_NAME') and draft.get('TEXT_CACHE') == 'online':
                    draft.setdefault('CACHE_DIR', str(Path(draft['OUTPUT_DIR']) / draft['RUN_NAME'] / 'cache'))
        except ValueError as exc:
            errors.append(str(exc))
        from caption_cuts import policy as caption_cuts_policy
        caption_cuts = None
        try:
            caption_cuts = caption_cuts_policy(process.get('kohaku_caption_cuts_folder'), draft,
                                              base=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile)
            if caption_cuts:
                draft.setdefault('NUM_WORKERS', 0)
                draft.setdefault('TEXT_CACHE', 'online')
                if draft.get('OUTPUT_DIR') and draft.get('RUN_NAME'):
                    draft.setdefault('CACHE_DIR', str(Path(draft['OUTPUT_DIR']) / draft['RUN_NAME'] / 'cache'))
                exact_resume = True
                if unload_text or priority_dataset_triggers or trigger:
                    raise ValueError('Reviewed caption cuts need online text and no automatically added caption trigger.')
        except ValueError as exc:
            errors.append(str(exc))
        return {'draft': draft, 'compat': {**({'scheduled_updates':scheduled} if scheduled else {}),
                                            **({'reviewed_caption_cuts':caption_cuts} if caption_cuts else {}),
                                            **({'subject_boost':subject_boost} if subject_boost else {}), 'preserve_dropped_trigger': trigger if preserve_active else '', 'adapter_export_dtype':save_dtype,
                                            **({'dataset_preserve_triggers':per_dataset_preservation} if per_dataset_preservation is not None else {}),
                                            **({'adapter_export_style':save_style} if save_style else {}),
                                            'per_example_loss':sample_loss,
                                            **({'full_base_adafactor':True} if full_profile else {}),
                                            **({'arc_xpu_full': True} if arc_full else {}),
                                            **({'arc_xpu_full_probe': True} if arc_probe is True else {}),
                                            **({'arc_xpu_edit': True} if arc_edit is True else {}),
                                            **({'spatial_loss':spatial} if spatial else {}),
                                            **({'stepped_grid':stepped_grid} if stepped_grid else {}),
                                            **({'dynamic_recovery':True} if dynamic_recovery else {}),
                                            **({'noise_config':noise_cfg} if noise_cfg else {}),
                                            **({'next_sample':next_sample} if next_sample else {}),
                                            **({'train_cfg':cfg_train} if cfg_train else {}),
                                            **({'loss_cap':loss_cap} if loss_cap else {}),
                                            **({'resume_control_changes':resume_controls} if resume_controls else {}),
                                            **({'model_asset_variant':('base' if model.get('arch') in ('moss_image:base','moss_image:base_edit') else 'sft')}
                                               if str(model.get('name_or_path','')).startswith('Comfy-Org/MOSS-Image') else {}),
                                            **({'official_moss_edit':official_edit} if official_edit is not None else {}),
                                            **({'official_moss_edit_preview':official_preview_controls} if official_preview_controls else {}),
                                            **({'official_moss_edit_vision_preview':official_preview_vision} if official_preview_vision else {}),
                                            'pretrained_lora_path':init_lora or '',
                                            'dataset_network_scales':dataset_network_scales if network_scales_active else None,
                                            'lora_neuron_dropout':neuron_dropout,
                                            'packed_network_scale':packed_scale,
                                            'external_mask_policies':external_mask_policies if external_masks_active else None,
                                            'inverted_mask_prior':inverted_prior,
                                            'ema_artifacts':ema_artifact,
                                            **({'ema_feedback':ema_feedback} if ema_feedback is not None else {}),
                                            'live_tag_ops':live_tag_ops,
                                            **({'unload_text_encoder':{'training_prompt':trigger or '',
                                                'dataset_captions':raw_train.get('cache_text_embeddings') is True}}
                                               if unload_text else {}),
                                            **({'worker_caption_policy':True} if worker_caption_policy else {}),
                                            **({'worker_priority_policy':worker_priority_policy} if worker_priority_policy else {}),
                                            'prior_regularization_flags':prior_regularization_flags if teacher_prior else None,
                                            'regularization_caption_flags':regularization_rows if any(regularization_rows) else None,
                                            'regularization_lanes':regularization_rows if alternate_reg else None,
                                            'dataset_latent_cache_flags':dataset_latent_cache_flags if len(latent_caches) > 1 else None,
                                            'dataset_dropout_rates':dataset_dropout_rates if len(dropouts) > 1 else None,
                                            'caption_priority_job_trigger':trigger if draft.get('CAPTION_PRIORITY_SCHEDULE') else '',
                                            **({'caption_priority_dataset_triggers':priority_dataset_triggers,
                                                'caption_priority_preserve_dropout':preserve_active} if priority_dataset_triggers is not None else {}),
                                            'element_boost_model_root':detector_root,
                                            'preserve_trigger_cached':bool(official_edit is None and preserve_active and (raw_train.get('cache_text_embeddings', False) or unload_text)),
                                            'dynamic_shift': {'base_seq':raw_train.get('dynamic_shift_base_sequence',256), 'max_seq':raw_train.get('dynamic_shift_max_sequence',4096), 'base_shift':raw_train.get('dynamic_shift_base',0.5), 'max_shift':raw_train.get('dynamic_shift_max',1.16)} if raw_train.get('timestep_dynamic_shift') else None,
                                            'convrot_transformer':transformer_convrot, 'convrot_text':text_convrot,
                                            'w4_transformer':transformer_w4, 'w4_text':text_w4,
                                            **({'stock_uintx_bits': stock_uintx_bits} if stock_uintx_bits else {}),
                                            'portable_fp8':transformer_fp8, 'fused_blank':fused_blank, **({'shared_experimental':True} if draft.get('OPTIMIZER')=='automagicexperiment' and draft.get('OPTIMIZER_KWARGS',{}).get('in_backward') else {}), 'aitk_dop_trigger':dop_activation_trigger if aitk_dop else '',
                                            **({'aitk_dop_dataset_triggers':dop_dataset_triggers} if dop_dataset_triggers is not None else {}),
                                            'aitk_dop_cached':bool(aitk_dop and raw_train.get('cache_text_embeddings', False)),
                                            'aitk_dop_class':dop_class if aitk_dop else '',
                                            'periodic_preview_start':(process.get('sample') or {}).get('sample_start_step',0),
                                            'preview_options':per_preview,
                                            **({'preview_format':preview_ext} if preview_ext!='png' else {}),
                                            'strict_resume_recipe':exact_resume,
                                            'resume_lr_override':resume_rate,
                                            **({'target_prediction_std':target_std} if target_std is not None else {}),
                                            **({'aitk_fft_loss':fft_config} if fft_config is not None else {}),
                                            **({'aitk_x0_loss':explicit_x0} if explicit_x0 is not None else {}),
                                            **({'aitk_dfe_v10':dfe_config} if dfe_config is not None else {}),
                                            'full_base_lr_resume':full_base_lr_resume,
                                            'validation_items_active':val_active,
                                            'first_preview':first_preset,
                                            'preview_on_resume':bool(raw_train.get('force_first_sample') and not raw_train.get('skip_first_sample') and not raw_train.get('disable_sampling'))}, 'errors': errors,
                'ready': not errors, 'note': 'Only the narrow tested MOSS profile is available; other settings remain gated.' + quant_note}
    except (KeyError, TypeError, AttributeError, UnsupportedSettings) as exc:
        return {'draft': {}, 'errors': [str(exc)], 'ready': False, 'note': 'Invalid or unsupported job structure.'}

