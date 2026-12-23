"""AI Toolkit noise config policy and translation."""

import math


def noise_settings(raw_train, errors, draft, edit_mode):
    offset=raw_train.get('noise_offset',0.)
    count=raw_train.get('optimal_noise_pairing_samples',1)
    consistent=raw_train.get('force_consistent_noise',False)
    cap=raw_train.get('max_loss')
    cap_debug=raw_train.get('max_loss_debug',False)
    noise_cfg=loss_cap=None
    if (type(offset) not in (int,float) or not math.isfinite(offset) or offset<0 or
            type(count) is not int or abs(count)>256 or type(consistent) is not bool):
        errors.append('Noise offset must be nonnegative, optimal noise candidate count must be between -256 and 256, and consistent noise must be a boolean')
    else:
        selected=int(abs(count)>1)+bool(offset)+bool(consistent)
        if selected>1 or (selected and draft.get('STATIC_NOISE_FILE')):
            errors.append('Choose one AI Toolkit noise mode and do not combine it with imported noise')
        elif consistent:
            draft['FIXED_IMAGE_NOISE']=True
        elif selected:
            if (draft.get('FIXED_IMAGE_NOISE') or edit_mode or any(draft.get(key) for key in ('SDA_ENABLED','DISTILL_WEIGHT'))):
                errors.append('Noise offset and optimal pairing need ordinary MOSS without competing noise sources or SDA')
            noise_cfg={'offset':float(offset),'candidates':count}
    if type(cap_debug) is not bool or (cap is not None and (type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0)):
        errors.append('Maximum loss must be positive and finite, with a boolean debug flag')
    elif cap is not None:
        if (draft.get('GRAD_ACC')!=1 or (raw_train.get('optimizer_params') or {}).get('fused')
                or any(draft.get(key) for key in ('BLANK_PRESERVE_WEIGHT','DOP_ENABLED','CAPTION_PRIORITY_SCHEDULE'))):
            errors.append('A maximum loss cap needs accumulation one and a non-fused optimizer without separately backpropagated objectives')
        loss_cap={'value':float(cap),'debug':cap_debug}
    return (noise_cfg, loss_cap)
