"""AI Toolkit encoder profile policy and translation."""



def encoder_profile(
    raw_train, official_edit, draft, live_tag_ops, val_active, dataset_dropout_rates, errors,
    first_preset, translated, official_preview_controls, external_masks_active, native_edit_masks,
    dataset_text_prefill, edit_mode, per_preview, workers,
):
    unload_requested=raw_train.get('unload_text_encoder') is True
    if unload_requested and official_edit is not None:
        if workers is None:
            draft['NUM_WORKERS'] = workers = 0
        if (not official_edit.get('cache_text')
                or draft.get('SAMPLE_AT_START') or workers!=0
                or live_tag_ops or val_active or any(dataset_dropout_rates)):
            errors.append('Official edit text unload needs cached fixed captions, zero workers and Skip First Sample for the regular preset')
        elif first_preset and any(d.get('same_folder_count',0) for d in translated):
            errors.append('A separate startup preview with encoder release currently requires fixed training references')
        elif draft.get('SAMPLE_EVERY',0) and (
                not official_preview_controls
                or len(official_preview_controls)+len((first_preset or {}).get('settings',{}).get('prompts',()))>8
                or external_masks_active or draft.get('MASKED_TRAINING')
                or any(draft.get(k) for k in ('DOP_ENABLED','SDA_ENABLED','DISTILL_WEIGHT',
                                             'BLANK_PRESERVE_WEIGHT','POSITIVE_CONTRAST_ENABLED'))):
            errors.append('Encoder release with periodic previews requires explicit preview references, at most eight total preview rows, and no masks or auxiliary objectives')
        elif any(d.get('same_folder_count',0) for d in translated):
            from skins.aitk_edit_prefill import occurrence_prefill_step_limit
            prefill_step_limit=occurrence_prefill_step_limit(
                bool(draft.get('MASKED_TRAINING') or external_masks_active or native_edit_masks))
            if (len(translated)!=1 or not translated[0].get('same_folder_count',0)
                    or draft.get('BATCH_SIZE')!=1 or draft.get('GRAD_ACC')!=1
                    or not 1<=draft.get('STEPS',0)<=prefill_step_limit
                    or (draft.get('MASKED_TRAINING') and not (external_masks_active or native_edit_masks))
                    or any(draft.get(k) for k in ('DOP_ENABLED','SDA_ENABLED','CAPTION_PRIORITY_SCHEDULE',
                        'DISTILL_WEIGHT','BLANK_PRESERVE_WEIGHT','RESOLUTION_SCHEDULE','KANDINSKY_UPSCALE',
                        'POSITIVE_CONTRAST_ENABLED','TRAIN_QWEN_TEXT'))):
                errors.append(f'Same-folder encoder release requires one same-folder dataset, batch and accumulation one, at most {prefill_step_limit} planned steps, and no auxiliary objectives')
            else:
                official_edit.update(prefill_release=True,occurrence_prefill=True)
        else:
            official_edit['prefill_release']=True
    unload_text = official_edit is None and (unload_requested or dataset_text_prefill)
    if unload_text:
        if workers is None:
            draft['NUM_WORKERS'] = workers = 0
        if (workers != 0 or edit_mode or (live_tag_ops and raw_train.get('cache_text_embeddings')) or val_active or first_preset
                or any('neg' in row for row in (per_preview or ()))
                or any(draft.get(key) for key in ('TRAIN_QWEN_TEXT', 'PLATO_KEY',
                     'CAPTION_PRIORITY_SCHEDULE', 'DOP_ENABLED', 'RESOLUTION_SCHEDULE',
                     'KANDINSKY_UPSCALE',
                     'POSITIVE_CONTRAST_ENABLED', 'SDA_ENABLED', 'DISTILL_WEIGHT'))):
            errors.append('Unload text encoder currently needs frozen Qwen, fixed ordinary captions and previews, and zero workers; live text objectives, edit and validation are not yet supported')
    return (unload_requested, unload_text)
