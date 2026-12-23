"""AI Toolkit edit profile policy and translation."""

def edit_profile(
    official_edit, draft, dataset_latent_cache_flags, model_kwargs, process,
    errors, dataset_dropout_rates, regularization_rows, raw_train, external_mask_policies,
    official_preview_controls, official_preview_vision,
):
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
    return (
        official_preview_controls, official_preview_vision,
    )
