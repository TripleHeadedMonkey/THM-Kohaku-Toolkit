"""AI Toolkit validation profile policy and translation."""

import math


def validation_profile(
    raw_train, draft, errors, edit_mode, spatial,
    noise_cfg, loss_cap, next_sample, cfg_train, teacher_prior,
    inverted_prior, sample_loss, network_scales_active, alternate_reg, regularization_rows,
):
    val_active=raw_train.get('validation_config') is not None
    if val_active:
        from skins.validation_items import validation_settings
        try:
            val=validation_settings(raw_train['validation_config'])
            draft.update(val)
            cadence=draft.get('METRICS_EVERY') or draft.get('LOG_EVERY',10)
            if type(cadence) is int and cadence>0:
                draft['METRICS_EVERY']=math.gcd(cadence,val['VALIDATE_EVERY'])
        except (ValueError,TypeError,OSError) as exc:
            errors.append(str(exc))
        if (edit_mode or spatial or noise_cfg or loss_cap or next_sample or cfg_train or draft.get('LOSS')!='mse' or draft.get('PRECISION')!='bf16'
                or teacher_prior or inverted_prior or sample_loss or network_scales_active
                or alternate_reg or any(regularization_rows)
                or draft.get('WEIGHTING','none')!='none'
                or (raw_train.get('optimizer_params') or {}).get('fused')
                or any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','TRAIN_QWEN_TEXT',
                    'DOP_ENABLED','SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','FIXED_IMAGE_NOISE',
                    'STATIC_NOISE_FILE','CAPTION_PRIORITY_SCHEDULE','POSITIVE_CONTRAST_ENABLED','KANDINSKY_UPSCALE'))):
            errors.append('Held-out validation requires ordinary BF16 MSE training without masks, auxiliary objectives or per-source loss/network weights')
    return val_active
