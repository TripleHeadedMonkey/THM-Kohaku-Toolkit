"""AI Toolkit quantization profile policy and translation."""

def quantization_profile(
    model, process, errors, draft, transformer_convrot,
    transformer_w4, text_convrot, text_w4, transformer_int8, edit_mode,
    stock_uintx_bits, algo, areas, external_mask_policies, regularization_rows,
    raw_train, transformer_fp8, text_fp8, exact_resume,
):
    if model.get('layer_offloading') is True:
        from skins.offloading import plan as offload_plan
        explicit = process.get('kohaku_options', {})
        if any(key in explicit for key in ('STREAM', 'STREAM_RESIDENT')) or any(key in (explicit.get('TEXT_ENCODE') or {}) for key in ('memory','stream_resident')):
            errors.append('Layer offloading conflicts with explicit Kohaku streaming placement')
        else:
            try:
                placement = offload_plan(model.get('layer_offloading_transformer_percent', 1.0),
                                         model.get('layer_offloading_text_encoder_percent', 1.0),
                                         draft.get('TEXT_ENCODER', ''), draft.get('PLATO_CONFIG', ''))
                draft.update({k:v for k,v in placement.items() if k != 'TEXT_ENCODE'})
                draft['TEXT_ENCODE'] = {**(draft.get('TEXT_ENCODE') or {}), **placement['TEXT_ENCODE']}
            except (OSError, ValueError, TypeError) as exc:
                errors.append('Layer offloading: ' + str(exc))
    if model.get('low_vram') is True:
        if draft.get('STREAM', 'ring') == 'off':
            errors.append('Low-VRAM mode conflicts with disabled transformer streaming')
        else:
            draft.setdefault('STREAM', 'ring')
            draft.setdefault('STREAM_RESIDENT', 2)
        text_plan = draft.get('TEXT_ENCODE') or {}
        if not isinstance(text_plan, dict) or text_plan.get('memory', 'ring') not in ('ring', 'offload', 'cpu'):
            errors.append('Low-VRAM mode requires a streamed or offloaded text encoder')
        else:
            draft['TEXT_ENCODE'] = {**{'memory':'ring', 'stream_resident':2}, **text_plan}
    if transformer_convrot and draft.get('BASE_PRECISION') not in (None, 'auto'):
        errors.append('ConvRot transformer quantization requires Kohaku transformer precision auto')
    if transformer_w4 and draft.get('BASE_PRECISION') not in (None, 'auto'):
        errors.append('W4A8 transformer weights require Kohaku transformer precision auto')
    if text_convrot and (draft.get('TEXT_ENCODE') or {}).get('precision', 'auto') != 'auto':
        errors.append('ConvRot text quantization requires text encoder precision auto')
    if text_w4 and (draft.get('TEXT_ENCODE') or {}).get('precision', 'auto') not in ('auto', 'w4a8'):
        errors.append('W4A8 text weights require text encoder precision auto or w4a8')
    if transformer_int8:
        from skins.compile_profile import is_base_model
        if (not is_base_model(model) or edit_mode
                or draft.get('BASE_PRECISION') not in (None, 'auto', 'int8')
                or draft.get('INT8_COMPUTE')):
            errors.append('AI Toolkit int8 maps only to MOSS Base weight-only INT8, without a conflicting transformer precision or INT8 compute')
        else:
            draft['BASE_PRECISION'] = 'int8'
    if stock_uintx_bits:
        from skins.compile_profile import is_base_model
        if (not is_base_model(model) or edit_mode or algo != 'lora'
                or areas != {256**2} or draft.get('PRECISION') != 'bf16'
                or draft.get('OPTIMIZER') != 'adamw'
                or draft.get('BATCH_SIZE') != 1 or draft.get('GRAD_ACC') != 1
                or draft.get('STREAM') != 'ring' or draft.get('SAMPLE_EVERY', 0)
                or draft.get('BASE_PRECISION') not in (None, 'auto', 'int8')
                or draft.get('INT8_COMPUTE') or model.get('compile') or model.get('quantize_te')
                or any(external_mask_policies) or any(regularization_rows)
                or raw_train.get('loss_type', 'mse') != 'mse'
                or any(raw_train.get(k) for k in ('do_cfg', 'do_fft_loss', 't0_loss_target',
                    'target_norm_std', 'inverted_mask_prior', 'diffusion_feature_extractor_path',
                    'diff_output_preservation', 'blank_prompt_preservation'))):
            errors.append('Stock UIntX needs 256px MOSS Base BF16 LoRA with ring streaming, AdamW MSE, batch and accumulation one, no masks, extra objectives, previews, compile or encoder quantization')
        else:
            draft['BASE_PRECISION'] = 'int8'
            exact_resume = True
    if transformer_fp8:
        if draft.get('BASE_PRECISION') not in (None, 'auto', 'fp8'):
            errors.append('AI Toolkit float8 quantization conflicts with the selected transformer precision')
        else:
            draft['BASE_PRECISION'] = 'fp8'
    if text_fp8:
        text_plan = draft.get('TEXT_ENCODE') or {}
        if not isinstance(text_plan, dict) or text_plan.get('precision', 'auto') not in ('auto', 'fp8'):
            errors.append('AI Toolkit float8 text quantization conflicts with the selected encoder precision')
        else:
            draft['TEXT_ENCODE'] = {**text_plan, 'precision':'fp8'}
    return exact_resume
