"""AI Toolkit resume config policy and translation."""

def resume_control_policy(
    flip_options, errors, exact_resume, raw_train, edit_mode,
    draft,
):
    resume_controls=flip_options.get('RESUME_CONTROL_CHANGES') or []
    if (not isinstance(resume_controls,list) or any(not isinstance(name,str) or name not in ('grad_clip','loss_cap') for name in resume_controls)
            or len(set(resume_controls))!=len(resume_controls)):
        errors.append('Resume controls may contain grad_clip and loss_cap once each')
        resume_controls=[]
    if resume_controls and (not exact_resume or (raw_train.get('optimizer_params') or {}).get('fused')
            or edit_mode or draft.get('PRECISION')!='bf16' or draft.get('TRAIN_QWEN_TEXT')
            or draft.get('GRAD_ACC')!=1 or any(draft.get(key) for key in
              ('DOP_ENABLED','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE'))):
        errors.append('Explicit resume controls require strict resume and an ordinary non-fused BF16 transformer profile')
    return resume_controls
