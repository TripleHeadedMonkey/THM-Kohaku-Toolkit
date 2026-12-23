"""AI Toolkit model config policy and translation."""

import math
from skins.aitk_errors import UnsupportedSettings


def model_settings(process, errors, outputs):
    model = dict(process['model'])
    arch=model.get('arch')
    if 'name_or_path' not in model and arch in ('moss_image','moss_image:base','moss_image:edit','moss_image:base_edit'):
        base=arch in ('moss_image:base','moss_image:base_edit')
        model['name_or_path']='OpenMOSS-Team/MOSS-Image-'+('Base' if base else 'SFT')
    from engines.moss_starter_assets import normalize_model_page, setup_supported
    original_model = model.get('name_or_path')
    try:
        model['name_or_path'] = normalize_model_page(original_model)
    except ValueError as exc:
        errors.append(str(exc))
    for key in sorted(set(model) - {'arch', 'name_or_path', 'quantize', 'quantize_te', 'model_kwargs', 'qtype', 'qtype_te', 'low_vram',
                                    'compile', 'block_compile', 'layer_offloading', 'layer_offloading_text_encoder_percent', 'layer_offloading_transformer_percent', 'te_name_or_path', 'vae_path'}):
        errors.append('Unmapped model setting: ' + key)
    if model.get('arch') not in ('moss_image', 'moss_image:base', 'moss_image:edit', 'moss_image:base_edit'):
        errors.append('Only MOSS-Image is currently available')
    compile_model=model.get('compile',False)
    if type(compile_model) is not bool:
        errors.append('Model compilation must be a boolean')
        compile_model=False
    stock_block_compile=model.get('block_compile',True)
    if type(stock_block_compile) is not bool:
        errors.append('Block compilation must be a boolean')
        stock_block_compile=True
    if 'block_compile' in model and 'compile' not in model:
        errors.append('block_compile requires an explicit compile setting')
    whole_model_compile=compile_model and not stock_block_compile
    if type(model.get('layer_offloading', False)) is not bool:
        errors.append('Layer offloading must be a boolean')
    if not isinstance(model.get('name_or_path'), str) or not model.get('name_or_path', '').strip():
        errors.append('A MOSS model path is required')
    transformer_convrot = model.get('quantize', False) is True and model.get('qtype') == 'convrot8'
    text_convrot = model.get('quantize_te', False) is True and model.get('qtype_te') == 'convrot8'
    transformer_int8 = model.get('quantize', False) is True and model.get('qtype') == 'int8'
    transformer_fp8 = model.get('quantize', False) is True and model.get('qtype') in ('qfloat8', 'float8')
    text_fp8 = model.get('quantize_te', False) is True and model.get('qtype_te') in ('qfloat8', 'float8')
    transformer_w4 = model.get('quantize', False) is True and model.get('qtype') == 'uint4'
    text_w4 = model.get('quantize_te', False) is True and model.get('qtype_te') == 'uint4'
    stock_uintx_bits = {
        'uint2': 2, 'uint3': 3, 'stock_uint4': 4, 'uint5': 5, 'uint6': 6, 'uint7': 7,
    }.get(model.get('qtype')) if model.get('quantize') is True and isinstance(model.get('qtype'), str) else None
    if model.get('quantize') and not (transformer_convrot or transformer_fp8 or transformer_w4 or transformer_int8 or stock_uintx_bits):
        errors.append('This AI Toolkit transformer quantization choice is not mapped to Kohaku')
    if model.get('quantize_te') and not (text_convrot or text_fp8 or text_w4):
        errors.append('This AI Toolkit text-encoder quantization choice is not mapped to Kohaku')
    model_kwargs = model.get('model_kwargs') or {}
    explicit_assets = process.get('kohaku_options', {})
    # Reject unmapped contrast profiles before Edit-specific native imports.
    if isinstance(explicit_assets, dict) and 'POSITIVE_CONTRAST_SCHEDULE' in explicit_assets:
        from skins.contrast_schedule import keyframes
        try:
            if keyframes(explicit_assets['POSITIVE_CONTRAST_SCHEDULE']) is not None:
                if (arch != 'moss_image:base' or explicit_assets.get('EDIT_TRAINING')
                        or (isinstance(model_kwargs, dict) and model_kwargs.get('edit'))):
                    raise ValueError('Fixed contrast schedules require ordinary MOSS Base, not Edit or SFT.')
                if compile_model:
                    raise ValueError('Fixed contrast schedules do not support model compilation.')
        except ValueError as exc:
            raise UnsupportedSettings(str(exc)) from exc
    def component_path(label, *choices):
        for value in choices:
            if value is not None and value != '':
                if not isinstance(value, str) or not value.strip():
                    errors.append(f'{label} path must be nonempty text')
                    return ''
                return value
        return ''
    imported_text = component_path('Text encoder', model.get('te_name_or_path'),
                                   model_kwargs.get('text_encoder_path') if isinstance(model_kwargs,dict) else None)
    imported_vae = component_path('VAE', model.get('vae_path'))
    default_convrot_text = ''
    starter_setup = setup_supported(model.get('name_or_path'), {
        'model_asset_variant': 'base' if arch == 'moss_image:base' else 'sft',
        'convrot_transformer': transformer_convrot, 'convrot_text': text_convrot,
        'official_moss_edit': (isinstance(model_kwargs, dict) and model_kwargs.get('edit') is True)
                              or explicit_assets.get('EDIT_TRAINING') is True,
    })
    if isinstance(original_model, str) and '://' in original_model:
        from engines.aitk_asset_resolver import alias_file
        if not alias_file(model.get('name_or_path'))[0]:
            errors.append('This Hugging Face repository has no supported MOSS layout. Select existing compatible local model files.')
    if text_convrot and not explicit_assets.get('TEXT_ENCODER') and not imported_text:
        from engines.host_settings import default_convrot_text_encoder
        try:
            default_convrot_text = default_convrot_text_encoder()
        except ValueError as exc:
            errors.append(str(exc))
        if not default_convrot_text and not starter_setup:
            errors.append('Select an existing ConvRot text encoder in the Kohaku model options or configure a host default')
    if text_w4 and not explicit_assets.get('TEXT_ENCODER') and not imported_text:
        errors.append('Select an existing W4A8 text encoder in the Kohaku model options')
    official_edit = None
    known_moss={'uncond_skip_layers','max_text_length','sample_shift','text_encoder_path',
                'edit','kv_cache','match_target_res','control_image_max_pixels','vlm_max_pixels','dropout_text_only'}
    if not isinstance(model_kwargs, dict) or set(model_kwargs) - known_moss:
        errors.append('Model-specific options have not been mapped')
    elif 'uncond_skip_layers' in model_kwargs:
        skipped = model_kwargs['uncond_skip_layers']
        if not isinstance(skipped, list) or any(type(i) is not int or not 0 <= i < 42 for i in skipped):
            errors.append('Unconditional skip layers must be layer indices from 0 through 41')
        else:
            outputs['SAMPLE_SKIP_LAYERS'] = skipped
    if isinstance(model_kwargs, dict):
        suffix_edit=model.get('arch') in ('moss_image:edit','moss_image:base_edit')
        if type(model_kwargs.get('edit',suffix_edit)) is not bool or (suffix_edit and model_kwargs.get('edit') is False):
            errors.append('The official MOSS edit preset must use model_kwargs.edit=true')
        if suffix_edit or model_kwargs.get('edit') is True:
            official_edit={}
            defaults={'kv_cache':suffix_edit,'match_target_res':suffix_edit,
                      'control_image_max_pixels':1024**2,'vlm_max_pixels':384**2}
            for name, default in defaults.items():
                v=model_kwargs.get(name,default)
                if (type(v) is not type(default) or
                        (type(default) is int and not 1024<=v<=16*1024**2)):
                    errors.append(f'Invalid official MOSS edit option: {name}')
                else:
                    official_edit[name]=v
        elif set(model_kwargs)&{'kv_cache','match_target_res','control_image_max_pixels','vlm_max_pixels','dropout_text_only'}:
            errors.append('Reference settings require an official MOSS edit preset')
        if 'max_text_length' in model_kwargs:
            cap = model_kwargs['max_text_length']
            if type(cap) is not int or not 16 <= cap <= 32768:
                errors.append('Maximum encoded text length must be an integer from 16 to 32768')
            else:
                outputs['TEXT_MAX_LENGTH'] = cap
        if 'sample_shift' in model_kwargs:
            shift = model_kwargs['sample_shift']
            if type(shift) not in (int,float) or not math.isfinite(shift) or shift<=0:
                errors.append('Preview sigma shift must be positive and finite')
            else:
                outputs['SAMPLE_SHIFT'] = float(shift)
    if type(model.get('low_vram', False)) is not bool:
        errors.append('Low-VRAM mode must be a boolean')
    return (
        model, arch, compile_model, whole_model_compile, transformer_convrot, text_convrot,
        transformer_int8, transformer_fp8, text_fp8, transformer_w4, text_w4, stock_uintx_bits,
        model_kwargs, imported_text, imported_vae, default_convrot_text, official_edit,
    )
