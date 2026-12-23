"""AI Toolkit full profile policy and translation."""



def full_model_profile(
    algo, process, errors, model, edit_mode, translated, draft, raw_train, official_edit,
    official_target_flips, unload_requested, areas, per_preview, compile_model, regularization_rows,
    dataset_dropout_rates, live_tag_ops, network_scales_active, external_masks_active,
    inverted_prior, teacher_prior, val_active, init_lora, neuron_dropout, excluded, included,
    first_preset,
):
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
        packed_priority=(process.get('network',{}).get('whole_hadamard_int8') is True
                         and bool(opts.get('CAPTION_PRIORITY_SCHEDULE')) and not edit_mode
                         and not arc_full and not low_vram_full)
        if packed_priority:
            ordinary_keys.add('CAPTION_PRIORITY_SCHEDULE')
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
            if packed_priority:
                draft['GRAD_OFFLOAD']=True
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
    return (full_profile, full_base_lr_resume, arc_probe, arc_full)
