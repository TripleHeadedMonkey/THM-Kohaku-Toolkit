"""AI Toolkit preservation config policy and translation."""

def preservation_settings(
    raw_train, train, process, errors, draft,
    trigger, dataset_trigger_values, edit_mode,
):
    dop_activation_trigger = ''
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
    return (
        aitk_dop, dop_class, dop_dataset_triggers, dop_activation_trigger,
    )


def mask_preservation_profile(
    external_mask_policies, edit_mode, algo, areas, draft,
    raw_train, regularization_rows, aitk_dop, official_edit, flip_options,
    errors,
):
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
    return (
        external_masks_active, fused_blank,
    )
