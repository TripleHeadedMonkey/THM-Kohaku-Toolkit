"""Translate learning-rate schedules without depending on the job bridge."""

import json
import math
from custom_components import is_custom, custom_settings
from skins.aitk_errors import UnsupportedSettings
from pathlib import Path
from types import MappingProxyType


_DEFAULTS = MappingProxyType(json.loads(
    Path(__file__).resolve().parents[1].joinpath("aitk_schedule_defaults.json").read_text(encoding="utf-8")
))


def schedule_settings(train, lr_value, problems):
    scheduler = train.get('lr_scheduler', _DEFAULTS['mode'])
    scheduler_params = train.get('lr_scheduler_params') or {}
    warmup = 0
    schedule_mode = 'constant'
    schedule_options = {}
    if not isinstance(scheduler_params, dict):
        problems.append('lr_scheduler_params must be an object')
    elif is_custom(scheduler):
        try:
            schedule_options=custom_settings("scheduler",scheduler,scheduler_params)
            schedule_mode=scheduler
        except UnsupportedSettings as exc:
            problems.append(str(exc))
    elif scheduler == 'constant':
        factor = scheduler_params.get('factor', _DEFAULTS['constant_factor'])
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
        warmup = scheduler_params.get('num_warmup_steps', _DEFAULTS['warmup_steps'])
        if type(warmup) is not int or warmup < 0:
            problems.append('num_warmup_steps must be a nonnegative integer')
        elif type(train.get('steps')) is int and warmup >= train['steps']:
            schedule_options['end'] = warmup + 1
    elif scheduler == 'cosine':
        total = scheduler_params.get('total_iters', scheduler_params.get('T_max', train.get('steps')))
        eta = scheduler_params.get('eta_min', _DEFAULTS['cosine_min_lr'])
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
        mult = scheduler_params.get('T_mult', _DEFAULTS['cosine_cycle_multiplier'])
        eta = scheduler_params.get('eta_min', _DEFAULTS['cosine_min_lr'])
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
        start, end = (scheduler_params.get('start_factor', _DEFAULTS['linear_start_factor']),
                      scheduler_params.get('end_factor', _DEFAULTS['linear_end_factor']))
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
        size, gamma = scheduler_params.get('step_size'), scheduler_params.get('gamma', _DEFAULTS['step_gamma'])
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
    return schedule_mode, warmup, schedule_options
