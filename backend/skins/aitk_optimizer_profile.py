"""AI Toolkit optimizer profile policy and translation."""

from skins.aitk_optimizer_config import DADAPT_OPTIMIZERS


def optimizer_profile(
    draft, edit_mode, algo, areas, resume_rate, raw_train, x0, std_enabled, fft_enabled, dfe_config,
    external_masks_active, regularization_rows, teacher_prior, errors, compile_model, exact_resume,
):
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
    return exact_resume
