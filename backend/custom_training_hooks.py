"""Narrow opt-in, deterministic hooks around the native TrainStep lifecycle."""
from contextlib import contextmanager
from dataclasses import replace
from custom_components import custom_settings, is_custom
from skins.aitk_errors import UnsupportedSettings


def select_hooks(raw,draft,features,errors,*,ordinary,incompatible=False):
    result={}
    for kind in ('conditioning','update'):
        name=raw.get(kind+'_component')
        params=raw.get(kind+'_component_params')
        if name is None:
            if params:
                errors.append(f'Custom {kind} settings require a selected component')
            continue
        if not is_custom(name):
            errors.append(f'Choose an installed custom {kind} component')
            continue
        try:
            result[kind]={'name':name,'options':custom_settings(kind,name,params or {})}
        except UnsupportedSettings as exc:
            errors.append(str(exc))
    if result and (not ordinary or incompatible or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1
                   or any(draft.get(k) for k in ('CAPTION_PRIORITY_SCHEDULE','GROUPED_CAPTION_VIEWS',
                      'CLEAN_END_SHARE','GRAD_OFFLOAD','TRAIN_QWEN_TEXT','MASKED_TRAINING','ELEMENT_BOOST',
                      'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','POSITIVE_CONTRAST_ENABLED',
                      'CONCENTRATION_LOSS','STREAM_LOSS','TEACHER','FUSED_STEP','KANDINSKY_UPSCALE',
                      'MASK_PRIOR_WEIGHT','RESOLUTION_SCHEDULE'))
                   or any(features.get(k) for k in ('scheduled_updates','subject_boost','custom_mask_provider'))
                   or any(raw.get(k) for k in ('diff_output_preservation','blank_prompt_preservation',
                      'do_cfg','t0_loss_target','target_norm_std','do_fft_loss','diffusion_feature_extractor_path',
                      'inverted_mask_prior','reg_batch_schedule'))):
        errors.append('Custom conditioning/update hooks v1 need ordinary batch-one Base adapter training without other objectives or in-backward updates')
    return result


def load_hooks(specs):
    from custom_component_runtime import load_callable_component
    return {kind:load_callable_component(kind,spec['name'],spec['options'],
              'build_conditioning' if kind=='conditioning' else 'build_update_hook')
            for kind,spec in specs.items()}


@contextmanager
def training_hooks(specs):
    if not specs:
        yield
        return
    import torch
    from kohakumoss.training.step import TrainStep
    from kohakumoss_common.log import get_logger
    hooks=load_hooks(specs)
    log=get_logger(__name__)
    before=TrainStep.noise
    call=TrainStep.__call__
    def checked(value,original,kind):
        if (not isinstance(value,torch.Tensor) or value.shape!=original.shape
                or value.dtype!=original.dtype or value.device!=original.device):
            raise ValueError(f'Custom {kind} must preserve tensor shape, dtype and device')
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f'Custom {kind} returned non-finite values')
        if original.requires_grad and not value.requires_grad:
            raise ValueError(f'Custom {kind} detached the gradient')
        return value
    def noise(self,batch,step):
        p=before(self,batch,step)
        # A cached embedding belongs to the dataset. Never pass that tensor by reference.
        text=checked(hooks['conditioning'](p.text.clone(),int(step)),p.text,'conditioning')
        log.info(f'Custom conditioning {specs["conditioning"]["name"]} at completed step {step}')
        return replace(p,text=text)
    def invoke(self,batch,denom,step=0):
        out=call(self,batch,denom,step)
        # Native loss has already been normalized; do not normalize again.
        loss=checked(hooks['update'](out.loss,int(step)),out.loss,'update')
        log.info(f'Custom update {specs["update"]["name"]} at completed step {step}')
        return replace(out,loss=loss,metrics={**out.metrics,'custom_update_loss':loss.detach()})
    try:
        if 'conditioning' in hooks:
            TrainStep.noise=noise
        if 'update' in hooks:
            TrainStep.__call__=invoke
        yield
    finally:
        TrainStep.noise=before
        TrainStep.__call__=call
