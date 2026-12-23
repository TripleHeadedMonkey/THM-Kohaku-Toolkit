"""AI Toolkit regularization config policy and translation."""

def regularization_policy(
    translated, edit_mode, draft, external_masks_active, raw_train,
    errors, regularization_rows, flip_options, prior_regularization_flags, dataset_network_scales,
    algo, train, external_mask_policies,
):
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
    return (
        sample_loss, alternate_reg, network_scales_active, packed_scale, teacher_prior,
        inverted_prior,
    )
