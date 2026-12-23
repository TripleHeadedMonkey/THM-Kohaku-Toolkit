"""AI Toolkit objective config policy and translation."""

import math
from pathlib import Path


def x0_settings(
    raw_train, errors, edit_mode, external_masks_active, sample_loss, network_scales_active,
    regularization_rows, teacher_prior, draft, compile_model,
):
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
    return (x0, explicit_x0)


def prediction_std_settings(
    raw_train, errors, edit_mode, algo, draft, x0, sample_loss, teacher_prior,
    external_masks_active, network_scales_active, regularization_rows,
):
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
    return (std_enabled, target_std)


def fft_settings(
    raw_train, errors, edit_mode, algo, draft, x0, std_enabled, sample_loss, teacher_prior,
    external_masks_active, network_scales_active, regularization_rows,
):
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
    return (fft_enabled, fft_config)


def perceptual_settings(
    raw_train, errors, edit_mode, algo, draft, x0, std_enabled, fft_enabled, areas, sample_loss,
    teacher_prior, external_masks_active, network_scales_active, regularization_rows,
):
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
    return dfe_config


def spatial_settings(
    raw_train, draft, errors, fused_blank, edit_mode, external_masks_active, sample_loss,
    network_scales_active, regularization_rows, teacher_prior,
):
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
    return (spatial, stepped_grid, dynamic_recovery)


def next_sample_settings(
    raw_train, edit_mode, draft, sample_loss, network_scales_active, external_masks_active, spatial,
    regularization_rows, noise_cfg, errors,
):
    next_sample=None
    if raw_train.get('timestep_type')=='next_sample':
        if (edit_mode or draft.get('PRECISION')!='bf16' or sample_loss or network_scales_active or external_masks_active
                or spatial or any(regularization_rows) or noise_cfg
                or (raw_train.get('optimizer_params') or {}).get('fused')
                or any(draft.get(key) for key in ('DOP_ENABLED','BLANK_PRESERVE_WEIGHT','SDA_ENABLED',
                    'CAPTION_PRIORITY_SCHEDULE','TRAIN_QWEN_TEXT','MASKED_TRAINING','ELEMENT_BOOST','DISTILL_WEIGHT'))):
            errors.append('Next-sample currently supports ordinary BF16 unmasked transformer adapters without extra objectives or modified noise')
        next_sample={'steps':raw_train.get('next_sample_timesteps',8),'shift':raw_train.get('timestep_shift',1.)}
    return next_sample


def guidance_settings(
    raw_train, errors, edit_mode, next_sample, spatial, external_masks_active, dataset_text_prefill,
    regularization_rows, teacher_prior, draft, areas, x0, std_enabled, fft_enabled,
):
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
    return cfg_train


def ema_settings(draft, raw_train, algo, edit_mode, official_edit, errors):
    ema_artifact = bool(draft.get('EMA'))
    raw_ema = raw_train.get('ema_config') or {}
    ema_feedback = None
    if ema_artifact and isinstance(raw_ema,dict) and (raw_ema.get('use_feedback') or raw_ema.get('param_multiplier',1.)!=1.):
        ema_feedback = {'feedback_rate':float(raw_ema.get('feedback_rate',.001)) if raw_ema.get('use_feedback') else 0.,
                        'param_multiplier':float(raw_ema.get('param_multiplier',1.))}
    if ema_artifact and (algo not in ('lora','loha','lokr') or (edit_mode and official_edit is None) or draft.get('TRAIN_QWEN_TEXT')
                         or draft.get('PRECISION')!='bf16'):
        errors.append('AI Toolkit EMA previews and exports need a BF16 transformer-only adapter (ordinary images or official edit)')
    return (ema_artifact, ema_feedback)


def dropout_and_loss_policy(
    neuron_dropout, algo, edit_mode, draft, network_scales_active,
    teacher_prior, inverted_prior, raw_train, errors, external_masks_active,
):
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
