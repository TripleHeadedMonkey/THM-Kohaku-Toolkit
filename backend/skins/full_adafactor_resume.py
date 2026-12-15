"""Constant-rate resume for Kohaku's per-tensor full-model Adafactor."""
from contextlib import contextmanager
from math import isclose, isfinite

KEY = 'kohaku_full_adafactor_resume_layout_v1'


def bundle_layout(bundle):
    from kohakumoss.training.optim.bundle.fused import FusedStepBundle
    from skins.full_base_adafactor import FactoredResumeAdafactor

    if type(bundle) is not FusedStepBundle or bundle.shared is not None or bundle.blocks is not None:
        raise ValueError('Full Model LR override requires the native per-tensor Adafactor step bundle')
    holder = bundle.lr_source.param_groups
    layout = []
    for opt, i, _, _ in bundle.opts.values():
        if type(opt) is not FactoredResumeAdafactor or len(opt.param_groups) != 1 or not 0 <= i < len(holder):
            raise ValueError('Full Model LR override found an unsupported Adafactor group')
        group = opt.param_groups[0]
        if len(group['params']) != 1 or group['relative_step'] or group['scale_parameter']:
            raise ValueError('Full Model LR override requires a fixed external rate')
        p = group['params'][0]
        label = bundle.name_of.get(id(p))
        if not label:
            raise ValueError('Full Model LR override requires stable parameter names')
        layout.append([label, list(p.shape), str(p.dtype), i])
    if not layout or len({x[0] for x in layout}) != len(layout):
        raise ValueError('Full Model LR override requires unique optimizer parameter names')
    return {'parameters':layout, 'rate_groups':len(holder)}


def replace_full_rate(payload, layout, schedule_config, rate):
    from skins.resume_lr import constant_rate_schedule, known_constant_checkpoint

    state = payload['state']
    if state.get(KEY) != layout:
        raise ValueError('Full Model LR override requires matching ordered checkpoint optimizer names')
    if not (isfinite(rate) and rate > 0 and constant_rate_schedule(schedule_config)
            and known_constant_checkpoint(payload, schedule_config)):
        raise ValueError('Full Model LR override requires the saved constant schedule without warmup')
    n = layout['rate_groups']
    optim = payload['optim']
    schedule = optim['schedule']
    base = schedule['base_param_groups']
    bases, effective = schedule['base_lrs'], schedule['_last_lr']
    if (not n or not len(bases) == len(effective) == len(base['lr']) == n
            or any(not isfinite(x) or x <= 0 for x in bases)
            or any(not isclose(x,bases[0],rel_tol=1e-9) for x in [*bases,*effective,*base['lr']])):
        raise ValueError('Full Model LR override requires matching constant group rates')
    old = bases[0]
    saved = optim['optimizers']
    if len(saved) != len(layout['parameters']):
        raise ValueError('Full Model LR override requires matching optimizer count')
    opts = []
    for opt in saved:
        groups = opt['param_groups']
        if len(groups) != 1:
            raise ValueError('Expected one checkpoint group per Adafactor tensor')
        g = groups[0]
        if (len(g['params']) != 1 or g.get('relative_step') is not False or
                g.get('scale_parameter') is not False or not isclose(g['lr'],old,rel_tol=1e-9)):
            raise ValueError('Checkpoint Adafactor is not at its saved fixed rate')
        opts.append({**opt,'param_groups':[{**g,'lr':rate,'initial_lr':rate}]})
    return {**payload,'optim':{**optim,'optimizers':opts,'schedule':{
        **schedule,'base_lrs':[rate]*n,'_last_lr':[rate]*n,'base_param_groups':{**base,'lr':[rate]*n}}}},old


class FullRateParts:
    def __init__(self, inner, bundle, schedule, rate):
        self.inner,self.bundle,self.schedule,self.rate = inner,bundle,schedule,rate
        self.layout = bundle_layout(bundle)

    def __getattr__(self, name):
        return getattr(self.inner,name)

    def __call__(self, state):
        payload = self.inner(state)
        return {**payload,'state':{**payload['state'],KEY:self.layout}}

    def restore(self, payload, state):
        saved = payload['state'].get(KEY)
        if saved is not None and saved != self.layout:
            raise ValueError('Full Model checkpoint optimizer parameter order changed')
        if self.rate is None:
            return self.inner.restore(payload,state)
        replaced,old = replace_full_rate(payload,self.layout,self.schedule,float(self.rate))
        result = self.inner.restore(replaced,state)
        # FusedStepBundle reads the holder before each gradient update. Loading
        # the scheduler alone does not immediately set these live group rates.
        for group in self.bundle.lr_source.param_groups:
            group.update(lr=float(self.rate),initial_lr=float(self.rate))
        from kohakumoss_common.log import get_logger
        get_logger(__name__).info(f'Explicit full-model Adafactor resume LR {old:g} -> {self.rate:g}; preserved {len(self.layout["parameters"])} histories')
        return result


@contextmanager
def full_adafactor_resume(entry, schedule, rate):
    original = entry._parts
    def parts(ctx,live,names):
        return FullRateParts(original(ctx,live,names),live[1],schedule,rate)
    entry._parts = parts
    try:
        yield
    finally:
        entry._parts = original
