"""Explicit constant-rate override without discarding checkpointed moments."""
from contextlib import contextmanager
from math import isfinite, isclose, prod
from hashlib import sha256
import json

SUPPORTED_OPTIMIZERS={'torch.optim.adam.Adam','torch.optim.adamw.AdamW','bitsandbytes.optim.adam.Adam8bit','bitsandbytes.optim.adamw.AdamW8bit','prodigyopt.prodigy.Prodigy',
                      'torch.optim.adagrad.Adagrad','transformers.optimization.Adafactor',
                      'skins.aitk_extra_optimizers.Lion','bitsandbytes.optim.lion.Lion8bit',
                      'bitsandbytes.optim.ademamix.AdEMAMix8bit'}
RATE_PROOF='aitk_unit_constant_rate_v1'
SCHEDULE_PROOF='aitk_lr_schedule_sha256_v1'
AUTOMAGIC='kohakumoss.training.optim.optimizers.automagic3.Automagic3'
FUSED_PROOF='aitk_automagic3_fused_v1'


def constant_rate_schedule(value, allow_warmup=False):
    if not isinstance(value,dict):
        return False
    if 'mode' not in value:
        if set(value)!={'lr'}:
            return False
        value=value['lr']
    return (isinstance(value,dict) and set(value)<={'mode','value','warmup','start','end'}
            and value.get('mode')=='constant' and value.get('value',1)==1
            and type(value.get('warmup',0)) is int and value.get('warmup',0)>=0
            and (allow_warmup or value.get('warmup',0)==0)
            and value.get('start',0)==0 and not value.get('schedules'))


def schedule_digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def known_constant_checkpoint(payload,current_schedule):
    from skins.resume_recipe import KEY as RECIPE_KEY, resume_recipe

    if not constant_rate_schedule(current_schedule,allow_warmup=True):
        return False
    state=payload.get('state',{})
    if state.get(SCHEDULE_PROOF)==schedule_digest(current_schedule):
        return True
    if constant_rate_schedule(current_schedule) and state.get(RATE_PROOF) is True:
        return True
    saved_recipe=state.get(RECIPE_KEY)
    expected=resume_recipe({'SCHEDULE':current_schedule},{})['trainer.SCHEDULE']
    return isinstance(saved_recipe,dict) and saved_recipe.get('trainer.SCHEDULE')==expected


def rate_override_payload(payload, rate, current_schedule, automagic_kwargs=None):
    if type(rate) not in (int,float) or not isfinite(rate) or rate<=0:
        raise ValueError('Resume learning rate must be positive and finite')
    from skins.optimizer_resume_identity import KEY as IDENTITY_KEY

    identity=payload.get('state',{}).get(IDENTITY_KEY)
    if (not isinstance(identity,dict) or identity.get('algorithm') not in SUPPORTED_OPTIMIZERS | {AUTOMAGIC}
            or len(identity.get('groups',[]))!=1 or not identity['groups'][0]):
        raise ValueError('Resume LR override needs a checkpoint with recorded single-group optimizer identity from a supported family')
    automatic=identity['algorithm']==AUTOMAGIC
    if automatic:
        from skins.resume_recipe import KEY as RECIPE_KEY, resume_recipe
        saved=payload.get('state',{})
        recipe=saved.get(RECIPE_KEY,{})
        proven_kwargs=(isinstance(automagic_kwargs,dict) and automagic_kwargs.get('fused') is True
            and isinstance(recipe,dict) and recipe.get('trainer.OPTIMIZER_KWARGS') ==
            resume_recipe({'OPTIMIZER_KWARGS':automagic_kwargs},{})['trainer.OPTIMIZER_KWARGS'])
        if not constant_rate_schedule(current_schedule) or not (saved.get(FUSED_PROOF) is True or proven_kwargs):
            raise ValueError('Automagic3 resume LR needs a proven fused checkpoint and a constant schedule without warmup')
    optim=payload.get('optim',{})
    stored_optimizer=optim.get('optimizer',{})
    schedule=optim.get('schedule',{})
    groups=stored_optimizer.get('param_groups',[])
    # AnySchedule's supplier consumes the 'mode' key on construction, so it
    # is absent in the saved live configuration. Do not infer that a saved
    # constant LR at one point means the job had a constant schedule.
    config=schedule.get('config',{})
    sub=config.get('lr',{}) if isinstance(config,dict) and set(config)=={'lr'} else {}
    if (not known_constant_checkpoint(payload,current_schedule)
            or not isinstance(sub,dict) or not constant_rate_schedule({'mode':'constant',**sub},allow_warmup=True)):
        raise ValueError('Resume LR override needs recorded proof of the saved constant schedule and warmup')
    expected=current_schedule.get('lr',current_schedule)
    if sub.get('warmup',0)!=expected.get('warmup',0) or ('end' in expected and sub.get('end')!=expected['end']):
        raise ValueError('Saved schedule does not match the recorded warmup')
    stored_base=schedule.get('base_param_groups',{})
    old_base=stored_base.get('lr',[])
    if (len(groups)!=1 or len(old_base)!=1 or len(schedule.get('base_lrs',[]))!=1
            or len(schedule.get('_last_lr',[]))!=1):
        raise ValueError('Resume LR override requires a saved plain constant-rate schedule and one optimizer group')
    old=float(old_base[0]); effective=float(groups[0]['lr'])
    if (not isfinite(old) or old<=0 or not isfinite(effective) or effective<0
            or not isclose(float(schedule['base_lrs'][0]),old,rel_tol=1e-9,abs_tol=1e-12)
            or not isclose(float(schedule['_last_lr'][0]),effective,rel_tol=1e-9,abs_tol=1e-12)):
        raise ValueError('Saved LR fields disagree; the checkpoint was not overridden')
    step=schedule.get('last_epoch')
    warmup=sub.get('warmup',0)
    if type(step) is not int or step<0:
        raise ValueError('Saved LR scheduler step is invalid')
    factor=min(step/warmup,1.0) if warmup else 1.0
    if not isclose(effective,old*factor,rel_tol=1e-9,abs_tol=1e-12):
        raise ValueError('Saved LR does not match the recorded warmup position')
    rate=float(rate)
    if automatic:
        import torch
        lower,upper=groups[0].get('min_lr'),groups[0].get('max_lr')
        if (type(lower) not in (int,float) or type(upper) not in (int,float)
                or not isfinite(lower) or not isfinite(upper) or not lower<=rate<=upper):
            raise ValueError('Automagic3 resume LR must be within the saved optimizer bounds')
        states=stored_optimizer.get('state')
        if not isinstance(states,dict) or not states:
            raise ValueError('Automagic3 checkpoint has no adaptive optimizer history')
        params=groups[0].get('params',[])
        named=identity['groups'][0]
        history=groups[0].get('polarity_history')
        if (not isinstance(params,list) or len(params)!=len(named) or type(history) is not int or history<1):
            raise ValueError('Automagic3 checkpoint has invalid parameter or history geometry')
        shapes={key:info[1] for key,info in zip(params,named)}
        updated_states={}
        for key,entry in states.items():
            value=entry.get('lr') if isinstance(entry,dict) else None
            if (not isinstance(value,torch.Tensor) or value.numel()!=1 or not value.is_floating_point()
                    or not torch.isfinite(value).all() or value.item()<=0):
                raise ValueError('Automagic3 checkpoint contains an invalid adaptive learning rate')
            shape=shapes.get(key)
            signs=entry.get('sign_history')
            if (not isinstance(shape,list) or not all(type(n) is int and n>=0 for n in shape)
                    or not isinstance(signs,torch.Tensor) or signs.dtype!=torch.uint8
                    or tuple(signs.shape)!=(history,(prod(shape)+7)//8)
                    or type(entry.get('hist_idx')) is not int or not 0<=entry['hist_idx']<history
                    or type(entry.get('hist_fill')) is not int or not 0<=entry['hist_fill']<=history):
                raise ValueError('Automagic3 checkpoint history geometry is invalid; refusing to reset it')
            updated_states[key]={**entry,'lr':torch.full_like(value,rate)}
    else:
        updated_states=stored_optimizer.get('state')
    scaled=effective*(rate/old)
    updated_optimizer={**stored_optimizer,'state':updated_states,'param_groups':[{**groups[0],'lr':scaled,'initial_lr':rate}]}
    updated_schedule={**schedule,'base_lrs':[rate],'_last_lr':[scaled],
                      'base_param_groups':{**stored_base,'lr':[rate]}}
    return {**payload,'optim':{**optim,'optimizer':updated_optimizer,'schedule':updated_schedule}},old


class LRParts:
    def __init__(self, inner, rate, current_schedule, optimizer=None, automagic_kwargs=None):
        self.inner,self.rate,self.current_schedule=inner,rate,current_schedule
        self.optimizer,self.automagic_kwargs=optimizer,automagic_kwargs
        self.safe=constant_rate_schedule(current_schedule,allow_warmup=True)

    def __getattr__(self,name):
        return getattr(self.inner,name)

    def __call__(self,state):
        payload=self.inner(state)
        if self.safe:
            proof={SCHEDULE_PROOF:schedule_digest(self.current_schedule)}
            if constant_rate_schedule(self.current_schedule): proof[RATE_PROOF]=True
            if (self.optimizer is not None and getattr(self.optimizer,'fused',False) is True
                    and type(self.optimizer).__module__+'.'+type(self.optimizer).__qualname__==AUTOMAGIC):
                proof[FUSED_PROOF]=True
            return {**payload,'state':{**payload['state'],**proof}}
        return payload

    def restore(self,payload,state):
        self.safe=known_constant_checkpoint(payload,self.current_schedule)
        if self.rate is None:
            return self.inner.restore(payload,state)
        changed,old=rate_override_payload(payload,self.rate,self.current_schedule,self.automagic_kwargs)
        automatic=payload['state']['aitk_optimizer_identity_v1']['algorithm']==AUTOMAGIC
        if automatic and (self.optimizer is None or getattr(self.optimizer,'fused',False) is not True):
            raise ValueError('Automagic3 resume LR requires the live fused optimizer')
        if automatic:
            saved_group=payload['optim']['optimizer']['param_groups'][0]
            for key in ('min_lr','max_lr','polarity_history'):
                if self.optimizer.defaults.get(key)!=saved_group.get(key):
                    raise ValueError(f'Automagic3 {key} changed; refusing to reset or clamp optimizer history')
        # Native Automagic3 restores group settings from defaults, not the saved
        # group. Set the default before loading so newly initialized parameters
        # use the same explicitly requested rate as the restored parameters.
        previous=self.optimizer.defaults.get('lr') if automatic else None
        if automatic: self.optimizer.defaults['lr']=float(self.rate)
        try:
            result=self.inner.restore(changed,state)
        except BaseException:
            if automatic: self.optimizer.defaults['lr']=previous
            raise
        from kohakumoss_common.log import get_logger
        get_logger(__name__).info(f'Explicit resume LR {old:g} -> {self.rate:g}; optimizer moments and step retained')
        return result


@contextmanager
def resume_lr_override(entry,rate,current_schedule,automagic_kwargs=None):
    if rate is None and not constant_rate_schedule(current_schedule,allow_warmup=True):
        yield
        return
    old=entry._parts

    def parts(ctx,live,names):
        return LRParts(old(ctx,live,names),rate,current_schedule,getattr(live[1],'optimizer',None),automagic_kwargs)

    entry._parts=parts
    try:
        yield
    finally:
        entry._parts=old
