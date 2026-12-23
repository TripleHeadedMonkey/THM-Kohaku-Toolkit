"""Strict translation of an initial AI Toolkit MOSS train-settings subset.

This module does not launch jobs or modify the AI Toolkit UI. Unsupported fields
are reported explicitly; this is not a general AI Toolkit compatibility layer.
"""
import re
import math
from pathlib import Path
from skins.timestep_config import TIMESTEP_FIELDS, timestep_settings
from skins.aitk_errors import UnsupportedSettings
from custom_components import is_custom, custom_settings
from custom_data_components import apply_planner_component, selected_data_components
from skins.aitk_validation_profile import (
    validation_profile,
)
from skins.aitk_resume_config import (
    resume_control_policy,
)
from skins.aitk_objective_config import (
    dropout_and_loss_policy,
)
from skins.aitk_regularization_config import (
    regularization_policy,
)
from skins.aitk_caption_config import (
    caption_policy,
)
from skins.aitk_edit_profile import (
    edit_profile,
)
from skins.aitk_preservation_config import (
    preservation_settings, mask_preservation_profile,
)
from skins.aitk_quantization_profile import (
    quantization_profile,
)
from skins.aitk_network_config import (
    lokr_settings,
)
from skins.aitk_dataset_config import (
    dataset_planner_settings,
)
from skins.aitk_full_profile import (
    full_model_profile,
)
from skins.aitk_encoder_profile import (
    encoder_profile,
)
from skins.aitk_optimizer_profile import (
    optimizer_profile,
)
from skins.aitk_noise_config import (
    noise_settings,
)
from skins.aitk_objective_config import (
    x0_settings, prediction_std_settings, fft_settings, perceptual_settings, spatial_settings, next_sample_settings, guidance_settings, ema_settings,
)
from skins.aitk_dataset_config import (
    dataset_settings,
)
from skins.aitk_network_config import (
    network_settings,
)
from skins.aitk_model_config import (
    model_settings,
)
from skins.aitk_optimizer_config import (
    EXTRA_OPTIMIZERS, optimizer_inputs, optimizer_problems,
    optimizer_epsilon, optimizer_settings,
)
from skins.aitk_schedule_config import schedule_settings


TRAIN_FIELDS = {'batch_size', 'bypass_guidance_embedding', 'steps', 'gradient_accumulation',
                'train_unet', 'train_text_encoder', 'gradient_checkpointing',
                'noise_scheduler', 'optimizer',
                'optimizer_params', 'unload_text_encoder', 'cache_text_embeddings',
                'lr','unet_lr','text_encoder_lr', 'ema_config', 'eps', 'dtype', 'loss_type', 'max_grad_norm',
                'loss_component_params','weighting_component','weighting_component_params',
                'planner_component','planner_component_params',
                'conditioning_component','conditioning_component_params','update_component','update_component_params',
                'skip_first_sample', 'force_first_sample', 'disable_sampling',
                'diff_output_preservation', 'diff_output_preservation_multiplier',
                'diff_output_preservation_class', 'blank_prompt_preservation', 'blank_prompt_preservation_multiplier',
                'switch_boundary_every', 'lr_scheduler', 'lr_scheduler_params', 'reg_weight',
                'inverted_mask_prior', 'inverted_mask_prior_multiplier', 'reg_batch_schedule','validation_config','pool_datasets',
                'noise_offset','optimal_noise_pairing_samples','force_consistent_noise','max_loss','max_loss_debug',
                'do_cfg','cfg_scale','cfg_rescale','negative_prompt','t0_loss_target','t0_velocity_equiv_weight','target_norm_std','target_norm_std_value','do_fft_loss','do_fft_velocity_equiv_weight','diffusion_feature_extractor_path','diffusion_feature_extractor_weight','moss_vgg16_features_path','moss_tipsv2_features_path','moss_siglip_features_path','moss_siglip_fixed_features_path','moss_sapiens2_features_path','moss_dinov3_features_path'} | TIMESTEP_FIELDS


def translate_train(train):
    unknown = set(train) - TRAIN_FIELDS
    if unknown:
        raise UnsupportedSettings('Unsupported train fields: ' + ', '.join(sorted(unknown)))
    optimizer, opt, extra_kwargs = optimizer_inputs(train)
    problems = []
    for name, default in (('batch_size', None), ('steps', None), ('gradient_accumulation', 1)):
        value = train.get(name, default)
        if type(value) is not int or value < 1:
            problems.append(f'{name} must be a positive integer')
    role='unet_lr' if train.get('train_unet',True) else 'text_encoder_lr'
    lr_value=train.get(role,train.get('lr'))
    text_rate=train.get('text_encoder_lr',train.get('lr')) if train.get('train_text_encoder',False) else None
    split_rate=(train.get('train_unet',True) and train.get('train_text_encoder',False)
                and text_rate is not None and text_rate!=lr_value)
    if type(lr_value) not in (int,float) or not math.isfinite(lr_value) or lr_value<=0:
        problems.append('lr must be a positive finite number')
    if train.get('train_text_encoder',False) and (type(text_rate) not in (int,float) or not math.isfinite(text_rate) or text_rate<=0):
        problems.append('Text encoder learning rate must be positive and finite')
    for key in ('unet_lr','text_encoder_lr'):
        if key in train and (type(train[key]) not in (int,float) or not math.isfinite(train[key]) or train[key]<=0):
            problems.append(f'{key} must be positive and finite')
    optimizer_problems(optimizer, opt, problems)
    if train.get('noise_scheduler') != 'flowmatch': problems.append('noise_scheduler must be flowmatch')
    timestep = timestep_settings(train, problems)
    weighting=train.get("weighting_component")
    if weighting is not None:
        if not is_custom(weighting):
            problems.append("Choose a custom weighting component or leave it unset")
        elif timestep.get("WEIGHTING") not in (None,"none"):
            problems.append("Custom weighting cannot be combined with a built-in weighting")
        else:
            try:
                timestep["WEIGHTING"]={"name":weighting,**custom_settings("weighting",weighting,train.get("weighting_component_params") or {})}
            except UnsupportedSettings as exc:
                problems.append(str(exc))
    elif train.get("weighting_component_params"):
        problems.append("Custom weighting settings require a selected weighting")
    if type(train.get('train_unet')) is not bool or type(train.get('train_text_encoder', False)) is not bool:
        problems.append('train_unet and train_text_encoder must be booleans')
    if not train.get('train_unet') and not train.get('train_text_encoder', False):
        problems.append('At least one of transformer or text encoder must be trained')
    if train.get('bypass_guidance_embedding', False): problems.append('guidance embedding bypass is unavailable for MOSS')
    if type(train.get('unload_text_encoder', False)) is not bool:
        problems.append('Unload text encoder must be a boolean')
    if train.get('unload_text_encoder', False) and train.get('train_text_encoder', False):
        problems.append('Unloading requires a frozen text encoder')
    if type(train.get('cache_text_embeddings', False)) is not bool:
        problems.append('Cache text embeddings must be a boolean')
    if train.get('cache_text_embeddings', False) and train.get('train_text_encoder', False):
        problems.append('Text embedding caching requires a frozen text encoder')
    raw_dtype=train.get('dtype','bf16')
    precision={'bfloat16':'bf16','float16':'fp16'}.get(raw_dtype,raw_dtype) if isinstance(raw_dtype,str) else raw_dtype
    if precision not in ('bf16','fp16'): problems.append('Training dtype must be bf16 or fp16')
    loss_type=train.get('loss_type','mse')
    custom_loss_options=None
    if is_custom(loss_type):
        try:
            custom_loss_options=custom_settings("loss",loss_type,train.get("loss_component_params") or {})
        except UnsupportedSettings as exc:
            problems.append(str(exc))
    else:
        if loss_type not in ('mse','mae','pseudo_huber','wavelet','band','stepped'):
            problems.append('Loss type is not mapped')
        if train.get("loss_component_params"):
            problems.append("Custom loss settings require a selected custom loss")
    dop = train.get('diff_output_preservation', False)
    dop_weight = train.get('diff_output_preservation_multiplier', 1.0)
    if dop and (type(dop_weight) not in (int, float) or not math.isfinite(dop_weight) or dop_weight <= 0):
        problems.append('Differential preservation multiplier must be positive and finite')
    blank = train.get('blank_prompt_preservation', False)
    blank_weight = train.get('blank_prompt_preservation_multiplier', 1.0)
    if blank and (type(blank_weight) not in (int, float) or not math.isfinite(blank_weight) or blank_weight <= 0):
        problems.append('Blank-prompt preservation multiplier must be positive and finite')
    if train.get('switch_boundary_every', 1) != 1: problems.append('Switch boundary behavior is not mapped')
    schedule_mode, warmup, schedule_options = schedule_settings(train, lr_value, problems)
    if split_rate and (schedule_mode!='constant' or optimizer not in ('adam','adamw','adam8bit','adamw8bit')):
        problems.append('Separate transformer/text rates require a regular Adam-family optimizer with a constant schedule')
    if optimizer == 'automagic3' and (warmup or schedule_mode != 'constant'):
        problems.append('Automagic3 controls its own learning rate and requires a constant schedule')
    clip = 0.0 if optimizer=='adafactor' else train.get('max_grad_norm', 0.0 if opt.get('fused', False) else 1.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        problems.append('max_grad_norm must be a nonnegative finite number')
    elif opt.get('fused', False) and clip:
        problems.append('Fused Automagic3 does not support gradient clipping')
    if train.get('reg_batch_schedule','mixed') not in ('mixed','alternating'):
        problems.append('Regularization batch schedule must be mixed or alternating')
    inverted_weight = train.get('inverted_mask_prior_multiplier',.5)
    if type(inverted_weight) not in (int,float) or not math.isfinite(inverted_weight) or inverted_weight <= 0:
        problems.append('Inverted mask prior multiplier must be positive and finite')
    for name in ('skip_first_sample', 'force_first_sample', 'disable_sampling', 'diff_output_preservation',
                 'blank_prompt_preservation','inverted_mask_prior'):
        if name in train and type(train[name]) is not bool: problems.append(f'{name} must be a boolean')
    if opt.get('fused', False) and train.get('gradient_accumulation', 1) != 1:
        problems.append('fused Automagic3 requires gradient_accumulation=1')
    eps_value = optimizer_epsilon(train, optimizer, opt, extra_kwargs, problems)
    ema = train.get('ema_config')
    if ema is None:
        ema = {}
    if not isinstance(ema,dict):
        problems.append('EMA config must be an object')
        ema = {}
    if set(ema) - {'use_ema','ema_decay','use_feedback','feedback_rate','param_multiplier'}:
        problems.append('unknown EMA options')
    feedback=ema.get('use_feedback',False)
    feedback_rate=ema.get('feedback_rate',.001)
    param_multiplier=ema.get('param_multiplier',1.)
    if type(feedback) is not bool or type(feedback_rate) not in (int,float) or not math.isfinite(feedback_rate):
        problems.append('EMA feedback options must be a boolean and a finite rate')
    if type(param_multiplier) not in (int,float) or not math.isfinite(param_multiplier):
        problems.append('EMA parameter multiplier must be finite')
    if type(ema.get('use_ema', False)) is not bool:
        problems.append('EMA enable flag must be a boolean')
    ema_decay=ema.get('ema_decay',.999)
    if ema.get('use_ema'):
        if type(ema_decay) not in (int,float) or not 0 < ema_decay < 1:
            problems.append('EMA decay must be strictly between zero and one')
        if opt.get('fused',False):
            problems.append('fused Automagic3 does not support EMA in Kohaku')
        if (type(feedback_rate) in (int,float) and math.isfinite(feedback_rate)
                and feedback and not 0 <= feedback_rate <= 1):
            problems.append('EMA feedback rate must be between zero and one')
        if (type(param_multiplier) in (int,float) and math.isfinite(param_multiplier) and param_multiplier <= 0):
            problems.append('EMA parameter multiplier must be positive')
    if problems: raise UnsupportedSettings('; '.join(problems))
    optimizer_config = optimizer_settings(optimizer, opt, extra_kwargs, eps_value)
    lr = float(lr_value)
    return {
        'BATCHING': 'count', 'BATCH_SIZE': int(train['batch_size']),
        'MAX_SAMPLES': int(train['batch_size']), 'STEPS': int(train['steps']),
        'GRAD_ACC': int(train.get('gradient_accumulation', 1)),
        'TRAIN_QWEN_TEXT': train.get('train_text_encoder', False),
        'QWEN_TEXT_ONLY': not train.get('train_unet', True),
        **timestep,
        'OPTIMIZER': optimizer, 'OPTIMIZER_KWARGS': optimizer_config['OPTIMIZER_KWARGS'],
        'LR': lr, 'BETAS': optimizer_config['BETAS'],
        **({'QWEN_TEXT_LR':float(text_rate)} if split_rate else {}),
        'EPS': optimizer_config['EPS'], 'WEIGHT_DECAY': optimizer_config['WEIGHT_DECAY'],
        'WD_RULES': optimizer_config['WD_RULES'],
        'SCHEDULE': {'mode':schedule_mode, 'warmup':warmup, **schedule_options},
        'GRAD_CLIP': float(clip),
        'EMA': {'kind':'constant','decay':float(ema_decay),'warmup':False} if ema.get('use_ema', False) else 0.0,
        'TEXT_CACHE': 'online' if train.get('cache_text_embeddings', False) or train.get('unload_text_encoder', False) else 'off',
        'MEMORY_PROFILE': 'manual',
        'CHECKPOINT': 'block' if train.get('gradient_checkpointing', False) else 'none',
        'PRECISION': precision,
        'LOSS': loss_type if custom_loss_options is not None else {'mae':'l1','pseudo_huber':'aitk_pseudo_huber','wavelet':'mse','band':'mse','stepped':'mse'}.get(train.get('loss_type'),'mse'),
        **({'LOSS_KWARGS':custom_loss_options} if custom_loss_options is not None else {}),
    }


def inspect_job(job):
    """Translate only a narrow, real-model-tested single-GPU profile."""
    errors = []
    try:
        if set(job) - {'job', 'config', 'meta'} or set(job['config']) - {'name', 'process'}:
            errors.append('Unmapped top-level job settings')
        process = job['config']['process']
        if len(process) != 1:
            raise UnsupportedSettings('Exactly one trainer process is supported')
        process = process[0]
        if process.get('type', 'diffusion_trainer') not in ('diffusion_trainer','sd_trainer','ui_trainer'):
            errors.append('Only diffusion trainer jobs are supported')
        if process.get('device', 'cuda') not in ('cuda','cuda:0'):
            errors.append('Only the single selected CUDA device is currently supported')
        for key in sorted(set(process) - {'type', 'training_folder', 'sqlite_db_path', 'device',
                                           'trigger_word', 'preserve_trigger_on_caption_dropout', 'performance_log_every', 'network', 'save',
                                           'datasets', 'train', 'logging', 'model', 'sample', 'first_sample', 'kohaku_options',
                                           'kohaku_signed_loss', 'kohaku_name_only', 'kohaku_caption_cuts_folder'}):
            errors.append('Unmapped process setting: ' + key)
        outputs = {}
        from skins.aitk_outputs import preview, preview_format, preview_options, save, official_preview_inputs
        official_preview_controls=official_preview_vision=None
        per_preview = None
        preview_ext='png'
        for key, translator in (('save', save), ('sample', preview)):
            if process.get(key):
                try:
                    values=process[key]
                    if key=='sample':
                        raw_model=process.get('model') or {}
                        raw_kw=raw_model.get('model_kwargs') or {}
                        if (raw_model.get('arch') in ('moss_image:edit','moss_image:base_edit') or
                                (isinstance(raw_kw,dict) and raw_kw.get('edit') is True)):
                            values,official_preview_controls,official_preview_vision=official_preview_inputs(values,include_vision=True)
                        per_preview=preview_options(values)
                        preview_ext=preview_format(values)
                    outputs.update(translator(values))
                except (UnsupportedSettings, TypeError, ValueError) as exc:
                    errors.append(f'{key} settings: {exc}')
        first_preset = None
        if process.get('first_sample') is not None:
            from skins.first_preview import translate_first_preview
            try:
                first_trigger = process.get('trigger_word')
                first_model=process.get('model') or {}
                first_kw=first_model.get('model_kwargs') or {}
                first_official=first_model.get('arch') in ('moss_image:edit','moss_image:base_edit') or (
                    isinstance(first_kw,dict) and first_kw.get('edit') is True)
                first_preset = translate_first_preview(process['first_sample'],
                    first_trigger if isinstance(first_trigger,str) else '',first_official)
            except (UnsupportedSettings, TypeError, ValueError) as exc:
                errors.append(f'first_sample settings: {exc}')
        if process.get('logging'):
            logging = process['logging']
            extra_logging = set(logging) - {'log_every', 'use_ui_logger'}
            if extra_logging:
                errors.append('Unmapped logging settings: ' + ', '.join(sorted(extra_logging)))
            interval = logging.get('log_every', 1)
            if type(interval) is not int or interval < 1:
                errors.append('Logging interval must be a positive integer')
            else:
                outputs['LOG_EVERY'] = interval
        output_dir, run_name = process.get('training_folder'), job['config'].get('name')
        if output_dir is not None:
            if not isinstance(output_dir, str) or not output_dir.strip():
                errors.append('Training output directory must be a nonempty path')
            else:
                outputs['OUTPUT_DIR'] = output_dir
        if run_name is not None:
            if not isinstance(run_name, str) or not re.fullmatch(r'[^\\/:*?"<>|\x00-\x1f]+', run_name) or run_name in ('.', '..') or run_name.endswith((' ', '.')):
                errors.append('Training name is not a valid single folder name')
            else:
                outputs['RUN_NAME'] = run_name
        trigger = process.get('trigger_word') or ''
        if not isinstance(trigger, str):
            errors.append('Trigger word must be text')
            trigger = ''
        preserve_trigger = process.get('preserve_trigger_on_caption_dropout', True)
        if type(preserve_trigger) is not bool:
            errors.append('Preserve trigger on caption dropout must be a boolean')
            preserve_trigger = True
        if trigger and 'SAMPLE_PROMPTS' in outputs:
            outputs['SAMPLE_PROMPTS'] = [p.replace('[name]', trigger).replace('[trigger]', trigger)
                                         for p in outputs['SAMPLE_PROMPTS']]
        (model, arch, compile_model, whole_model_compile, transformer_convrot, text_convrot,
         transformer_int8, transformer_fp8, text_fp8, transformer_w4, text_w4, stock_uintx_bits,
         model_kwargs, imported_text, imported_vae, default_convrot_text, official_edit) = model_settings(process, errors, outputs)
        network, neuron_dropout, algo, init_lora, excluded, included = network_settings(process, errors)
        (raw_train, datasets, areas, translated, dropouts, latent_caches,
         horizontal_flips, dataset_resolutions, dataset_dropout_rates, dataset_flip_flags, dataset_latent_cache_flags, edit_mode,
         flip_options, native_edit_masks, used_virtual_flips, official_target_flips, dataset_network_scales, dataset_trigger_values,
         regularization_rows, prior_regularization_flags, external_mask_policies, live_tag_ops, dataset_image_policies, dataset_batch_sizes) = dataset_settings(process, errors, official_edit, trigger)
        if 'gradient_accumulation_steps' in raw_train:
            raw_train=dict(raw_train)
            legacy=raw_train.pop('gradient_accumulation_steps')
            if 'gradient_accumulation' in raw_train and raw_train['gradient_accumulation']!=legacy:
                errors.append('Gradient accumulation aliases disagree')
            else:
                raw_train['gradient_accumulation']=legacy
        dataset_text_flags=[d.get('cache_text_embeddings',False) for d in datasets]
        if any(type(flag) is not bool for flag in dataset_text_flags):
            errors.append('Dataset text embedding cache flag must be a boolean')
        dataset_text_prefill=any(flag is True for flag in dataset_text_flags)
        if dataset_text_prefill and not all(flag is True for flag in dataset_text_flags) and raw_train.get('cache_text_embeddings') is not True:
            errors.append('AI Toolkit requires every dataset to enable text caching when set per dataset')
        if dataset_text_prefill:
            raw_train={**raw_train,'cache_text_embeddings':True}
        try:
            train = translate_train(raw_train)
        except (KeyError, ValueError, TypeError, UnsupportedSettings) as exc:
            train = {}
            errors.append(str(exc))
        draft = {**train, **outputs, 'WEIGHTS': model.get('name_or_path', ''), 'ALGO': algo,
                 'DIM': network.get('linear'), 'ALPHA': network.get('linear_alpha'), 'DATASETS': translated,
                 'CAPTION': {'template': 'nl'}, 'TEXT_DROP': max(dropouts, default=0.0),
                 'LATENT_CACHE': 'online' if True in latent_caches else 'off',
                 'FLIP': horizontal_flips == {True}}
        if draft['LATENT_CACHE'] == 'online':
            draft['LATENT_DRAW'] = 'sample'
        if compile_model:
            if (edit_mode or draft.get('PRECISION')!='bf16' or raw_train.get('train_text_encoder')
                    or (raw_train.get('optimizer_params') or {}).get('fused')
                    or any(raw_train.get(key) for key in ('blank_prompt_preservation','diff_output_preservation','do_cfg'))
                    or raw_train.get('timestep_type')=='next_sample'
                    or any(flip_options.get(key) for key in ('CAPTION_PRIORITY_SCHEDULE','SDA_ENABLED',
                         'MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED'))):
                errors.append('Native block compilation currently needs ordinary BF16 transformer adapter training without extra objectives')
            else:
                draft['COMPILE']='model' if whole_model_compile else 'block'
        if included or excluded:
            from skins.adapter_target_filters import target_filter_preset
            draft['PRESET']=target_filter_preset(included,excluded)
        if 'skip_first_sample' in raw_train or 'disable_sampling' in raw_train:
            draft['SAMPLE_AT_START'] = not raw_train.get('skip_first_sample', False) and not raw_train.get('disable_sampling', False)
        if raw_train.get('disable_sampling', False):
            draft['SAMPLE_EVERY'] = 0
        dataset_planner_settings(
            raw_train, errors, dataset_batch_sizes, dataset_image_policies, dataset_resolutions,
            datasets, draft, edit_mode, areas, horizontal_flips,
            dataset_flip_flags, process,
        )
        lokr_settings(
            algo, network, errors, draft,
        )
        exact_resume=flip_options.get('STRICT_RESUME_RECIPE',False)
        if type(exact_resume) is not bool:
            errors.append('STRICT_RESUME_RECIPE must be a boolean')
            exact_resume=False
        resume_rate=flip_options.get('RESUME_LR_OVERRIDE')
        if resume_rate is not None and (type(resume_rate) not in (int,float) or not math.isfinite(resume_rate) or resume_rate<=0):
            errors.append('Resume learning rate must be positive and finite')
            resume_rate=None
        if 'kohaku_options' in process:
            from skins.kohaku_features import merge, BRIDGE_OPTIONS
            try:
                draft = merge(draft, {k:v for k,v in process['kohaku_options'].items() if k not in BRIDGE_OPTIONS})
            except UnsupportedSettings as exc:
                errors.append(str(exc))
        if official_edit is not None:
            draft['EDIT_TRAINING']=True
        if not draft.get('TEXT_ENCODER') and (imported_text or default_convrot_text):
            draft['TEXT_ENCODER'] = imported_text or default_convrot_text
        if not draft.get('VAE') and imported_vae:
            draft['VAE'] = imported_vae
        stock_mode=str(draft.get('WEIGHTING','')).startswith('aitk_stock_')
        if raw_train.get('timestep_type') == 'weighted' and not stock_mode and process.get('kohaku_options', {}).get('WEIGHTING', 'aitk_bell') != 'aitk_bell':
            errors.append('Weighted timesteps conflict with the explicit Kohaku loss weighting')
        if stock_mode:
            from skins.compile_profile import is_base_model
            exact_resume=True
        if stock_mode and (edit_mode or not is_base_model(model)
                or draft.get('LOSS')!='mse' or draft.get('PRECISION')!='bf16' or draft.get('BATCH_SIZE')!=1
                or draft.get('GRAD_ACC')!=1 or raw_train.get('do_cfg') or raw_train.get('train_text_encoder')
                or (raw_train.get('optimizer_params') or {}).get('fused')
                or raw_train.get('t0_loss_target') or raw_train.get('do_fft_loss')
                or raw_train.get('target_norm_std') or raw_train.get('diffusion_feature_extractor_path')
                or raw_train.get('blank_prompt_preservation') or raw_train.get('diff_output_preservation')
                or raw_train.get('inverted_mask_prior') or any(external_mask_policies)
                or any(draft.get(k) for k in ('MASKED_TRAINING','SDA_ENABLED','DISTILL_WEIGHT',
                    'DOP_ENABLED','ELEMENT_BOOST','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE'))):
            errors.append('Stock timestep weighting currently requires ordinary single-image BF16 Base MSE with no other objective')
        exact_resume = quantization_profile(
            model, process, errors, draft, transformer_convrot,
            transformer_w4, text_convrot, text_w4, transformer_int8, edit_mode,
            stock_uintx_bits, algo, areas, external_mask_policies, regularization_rows,
            raw_train, transformer_fp8, text_fp8, exact_resume,
        )
        aitk_dop, dop_class, dop_dataset_triggers, dop_activation_trigger = preservation_settings(
            raw_train, train, process, errors, draft,
            trigger, dataset_trigger_values, edit_mode,
        )
        official_preview_controls, official_preview_vision = edit_profile(
            official_edit, draft, dataset_latent_cache_flags, model_kwargs, process,
            errors, dataset_dropout_rates, regularization_rows, raw_train, external_mask_policies,
            official_preview_controls, official_preview_vision,
        )
        external_masks_active, fused_blank = mask_preservation_profile(
            external_mask_policies, edit_mode, algo, areas, draft,
            raw_train, regularization_rows, aitk_dop, official_edit, flip_options,
            errors,
        )
        (priority_dataset_triggers, preserve_active, per_dataset_preservation, workers, worker_caption_policy,
         worker_priority_policy) = caption_policy(
            draft, dataset_trigger_values, errors, trigger, preserve_trigger,
            dataset_dropout_rates, live_tag_ops, aitk_dop, regularization_rows,
        )
        (sample_loss, alternate_reg, network_scales_active, packed_scale, teacher_prior,
         inverted_prior) = regularization_policy(
            translated, edit_mode, draft, external_masks_active, raw_train,
            errors, regularization_rows, flip_options, prior_regularization_flags, dataset_network_scales,
            algo, train, external_mask_policies,
        )
        dropout_and_loss_policy(
            neuron_dropout, algo, edit_mode, draft, network_scales_active,
            teacher_prior, inverted_prior, raw_train, errors, external_masks_active,
        )
        x0, explicit_x0 = x0_settings(raw_train, errors, edit_mode, external_masks_active, sample_loss, network_scales_active,
            regularization_rows, teacher_prior, draft, compile_model)
        std_enabled, target_std = prediction_std_settings(raw_train, errors, edit_mode, algo, draft, x0,
            sample_loss, teacher_prior, external_masks_active, network_scales_active, regularization_rows)
        fft_enabled, fft_config = fft_settings(raw_train, errors, edit_mode, algo, draft, x0,
            std_enabled, sample_loss, teacher_prior, external_masks_active, network_scales_active, regularization_rows)
        dfe_config = perceptual_settings(raw_train, errors, edit_mode, algo, draft, x0,
            std_enabled, fft_enabled, areas, sample_loss, teacher_prior, external_masks_active,
            network_scales_active, regularization_rows)
        spatial, stepped_grid, dynamic_recovery = spatial_settings(raw_train, draft, errors, fused_blank, edit_mode, external_masks_active,
            sample_loss, network_scales_active, regularization_rows, teacher_prior)
        noise_cfg, loss_cap = noise_settings(raw_train, errors, draft, edit_mode)
        next_sample = next_sample_settings(raw_train, edit_mode, draft, sample_loss, network_scales_active, external_masks_active,
            spatial, regularization_rows, noise_cfg, errors)
        cfg_train = guidance_settings(raw_train, errors, edit_mode, next_sample, spatial, external_masks_active,
            dataset_text_prefill, regularization_rows, teacher_prior, draft, areas, x0,
            std_enabled, fft_enabled)
        ema_artifact, ema_feedback = ema_settings(draft, raw_train, algo, edit_mode, official_edit, errors)
        if init_lora and (algo!='lora' or draft.get('PRECISION')!='bf16' or draft.get('TRAIN_QWEN_TEXT')):
            errors.append('Pretrained LoRA warm start requires a BF16 transformer-only LoRA')
        from skins.aitk_outputs import save_dtype_for
        save_dtype = save_dtype_for(process.get('save') or {})
        save_style='diffusion_model' if (process.get('save') or {}).get('save_format') in ('safetensors','diffusers') else None
        if save_dtype != 'bf16' and draft.get('TRAIN_QWEN_TEXT'):
            errors.append('Non-BF16 text-encoder adapter exports are not yet supported')
        if (draft.get('KANDINSKY_UPSCALE') or draft.get('TEXT_CACHE') == 'online' or draft.get('LATENT_CACHE') == 'online') and draft.get('OUTPUT_DIR') and draft.get('RUN_NAME'):
            # Cache files belong to this run, rather than the source dataset.
            draft['CACHE_DIR'] = str(Path(draft['OUTPUT_DIR']) / draft['RUN_NAME'] / 'cache')
        resume_controls = resume_control_policy(
            flip_options, errors, exact_resume, raw_train, edit_mode,
            draft,
        )
        exact_resume = optimizer_profile(draft, edit_mode, algo, areas, resume_rate, raw_train,
            x0, std_enabled, fft_enabled, dfe_config, external_masks_active, regularization_rows,
            teacher_prior, errors, compile_model, exact_resume)
        if resume_rate is not None:
            from skins.resume_lr import constant_rate_schedule
            fused_auto=(draft.get('OPTIMIZER')=='automagic3' and (raw_train.get('optimizer_params') or {}).get('fused') is True)
            if (draft.get('OPTIMIZER') not in ('adam','adamw','adam8bit','adamw8bit','prodigy',*EXTRA_OPTIMIZERS,'automagic3') or not constant_rate_schedule(draft.get('SCHEDULE'),allow_warmup=not fused_auto)
                    or edit_mode or draft.get('TRAIN_QWEN_TEXT') or draft.get('QWEN_TEXT_ONLY') or draft.get('PRECISION')!='bf16'
                    or ((raw_train.get('optimizer_params') or {}).get('fused') and not fused_auto)
                    or (draft.get('OPTIMIZER')=='automagic3' and not fused_auto)):
                errors.append('Resume LR override needs a supported BF16 transformer optimizer and constant schedule; fused Automagic3 requires no warmup')
        if first_preset:
            if raw_train.get('disable_sampling') is True:
                first_preset = None
            elif ((edit_mode and official_edit is None) or draft.get('TRAIN_QWEN_TEXT') or draft.get('QWEN_TEXT_ONLY')
                  or draft.get('PRECISION')!='bf16' or not draft.get('SAMPLE_EVERY')):
                errors.append('First sample requires BF16 transformer training with periodic previews and supported reference inputs')
        required = ('OUTPUT_DIR', 'RUN_NAME', 'SAVE_EVERY', 'SAMPLE_EVERY')
        for key in required:
            if key not in draft:
                errors.append(f'{key} must be explicitly configured')
        dim, alpha = draft.get('DIM'), draft.get('ALPHA')
        if ((not is_custom(draft.get('ALGO')) and draft.get('ALGO') not in ('lora', 'loha', 'lokr', 'full')) or type(dim) is not int or dim < 1
                or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0):
            errors.append('Choose LoRA, LoHa, LoKr, or the verified Full Model profile')
        if train and not is_custom(draft.get('OPTIMIZER')) and draft.get('OPTIMIZER') not in ('prodigy','automagic3','adam','adam8bit','adamw','adamw8bit',*EXTRA_OPTIMIZERS):
            errors.append('This MOSS optimizer is not mapped')
        if train and draft.get('PRECISION') == 'fp16':
            if (draft.get('FP16_FIX') != 'fp32_residual' or draft.get('BASE_PRECISION') != 'int8' or
                    algo != 'lora' or draft.get('OPTIMIZER') != 'adamw' or draft.get('BATCH_SIZE') != 1 or
                    draft.get('GRAD_ACC') != 1 or teacher_prior or network_scales_active or sample_loss or
                    any(regularization_rows) or edit_mode or
                    any(draft.get(key) for key in ('MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED',
                        'SDA_ENABLED','BLANK_PRESERVE_WEIGHT','CAPTION_PRIORITY_SCHEDULE','TRAIN_QWEN_TEXT',
                        'POSITIVE_CONTRAST_ENABLED'))):
                errors.append('FP16 requires the fp32_residual fix, int8 base, and ordinary batch-one LoRA with AdamW')
        elif draft.get('FP16_FIX') not in (None,'none'):
            errors.append('The FP32 residual fix is only mapped for the validated FP16 profile')
        if draft.get('ELEMENT_BOOST') and draft.get('ELEMENT_BOOST_AREA', 'head') not in ('face', 'head'):
            errors.append('Only face and head Element boost regions are currently available')
        from skins.kohaku_features import VERIFIED_QUEUE_OPTIONS
        additional_options = set(process.get('kohaku_options', {})) - VERIFIED_QUEUE_OPTIONS
        if additional_options:
            errors.append('Kohaku features not yet validated through the queue: ' + ', '.join(sorted(additional_options)))
        quant_note = (' Float8 uses Kohaku’s weight-only FP8 implementation.' if transformer_fp8 or text_fp8 else '')
        if transformer_int8:
            quant_note += ' AI Toolkit int8 uses native Kohaku weight-only INT8, not torchao arithmetic or INT8 compute.'
        if default_convrot_text:
            quant_note += ' ConvRot text encoder resolved from the machine default; an explicit job path takes precedence.'
        if raw_train.get('timestep_dynamic_shift') and draft.get('CLEAN_END_SHARE'):
            quant_note += ' Clean-end share targets the proportion at final sigma <= 0.5 after dynamic shifting; the uniform mix and discrete grid limit extreme percentages.'
        if raw_train.get('blank_prompt_preservation') and raw_train.get('train_text_encoder'):
            quant_note += ' Blank preservation uses the current trainable text encoder for both branches; teacher predictions are detached.'
        if raw_train.get('blank_prompt_preservation') and raw_train.get('loss_type', 'mse') != 'mse':
            quant_note += ' Blank preservation uses the selected training loss.'
        if transformer_fp8:
            quant_note += ' On older GPUs the transformer uses Kohaku’s dequantizing fallback instead of FP8 matrix hardware.'
        if transformer_w4 or text_w4:
            quant_note += ' The 4-bit option uses existing pre-quantized W4A8 weights; it does not quantize a full-precision file.'
        if used_virtual_flips:
            quant_note += ' Ordinary image flips add deterministic orientation variants.'
        if official_target_flips:
            quant_note += ' Official MOSS edit flips augment the target; raw reference images stay unflipped.'
        if any(horizontal_flips):
            quant_note += ' Horizontal flipping uses Kohaku’s random per-occurrence augmentation.'
        if model.get('layer_offloading') is True:
            quant_note += ' Offload percentages are rounded to whole Kohaku streaming slots, with at least two slots while streaming.'
        if model.get('low_vram') is True:
            quant_note += ' Low-VRAM mode uses Kohaku weight streaming and encoder offloading.'
        val_active = validation_profile(
            raw_train, draft, errors, edit_mode, spatial,
            noise_cfg, loss_cap, next_sample, cfg_train, teacher_prior,
            inverted_prior, sample_loss, network_scales_active, alternate_reg, regularization_rows,
        )
        unload_requested, unload_text = encoder_profile(raw_train, official_edit, draft, live_tag_ops, val_active, dataset_dropout_rates,
            errors, first_preset, translated, official_preview_controls, external_masks_active, native_edit_masks,
            dataset_text_prefill, edit_mode, per_preview, workers)
        if per_preview and draft.get('TRAIN_QWEN_TEXT'):
            errors.append('Per-prompt preview overrides currently require transformer-only adapter training')
        if whole_model_compile:
            from skins.compile_profile import whole_model_compile_issue
            compile_issue=whole_model_compile_issue(model, process, draft, algo, edit_mode)
            if compile_issue:
                errors.append(compile_issue)
            else:
                exact_resume=True
        full_profile, full_base_lr_resume, arc_probe, arc_full = full_model_profile(algo, process, errors, model, edit_mode, translated,
            draft, raw_train, official_edit, official_target_flips, unload_requested, areas,
            per_preview, compile_model, regularization_rows, dataset_dropout_rates, live_tag_ops, network_scales_active,
            external_masks_active, inverted_prior, teacher_prior, val_active, init_lora, neuron_dropout,
            excluded, included, first_preset)
        arc_edit=process.get('kohaku_options', {}).get('ARC_XPU_EDIT', False)
        if type(arc_edit) is not bool:
            errors.append('ARC_XPU_EDIT must be a boolean opt-in')
        elif arc_edit:
            from engines.arc_edit import apply_profile
            if (arch not in ('moss_image:base_edit', 'moss_image:edit')
                    or model.get('quantize') or transformer_fp8 or text_w4 or text_fp8):
                errors.append('Intel XPU Edit requires an official Edit architecture and BF16 transformer weights')
            try:
                apply_profile(draft, official_edit)
                exact_resume=True
            except ValueError as exc:
                errors.append(str(exc))
        from skins.contrast_schedule import prepare_bridge
        try:
            if prepare_bridge(draft, arch, compile_model=compile_model, edit_mode=edit_mode):
                exact_resume = True
        except ValueError as exc:
            errors.append(str(exc))
        detector_root = process.get('kohaku_options', {}).get('ELEMENT_BOOST_MODEL_ROOT', '')
        if not isinstance(detector_root, str):
            errors.append('Element Boost model root must be a path')
        from training_feature_policies import compose_training_policies
        training_features, feature_exact_resume, feature_errors = compose_training_policies(
            process, datasets, draft,
            base=arch in ('moss_image', 'moss_image:base') and not edit_mode and not full_profile,
            reviewed_full_base=(full_profile and arch in ('moss_image','moss_image:base')
                                and not edit_mode and network.get('whole_hadamard_int8') is True
                                and draft.get('GRAD_OFFLOAD') is True),
            external_masks=external_masks_active,
            unload_text=unload_text,
            alternate_resume=bool(resume_controls or resume_rate is not None or init_lora),
            trigger=trigger, priority_dataset_triggers=priority_dataset_triggers,
        )
        from custom_mask_provider import policy as custom_mask_policy
        try:
            provider=custom_mask_policy(datasets,draft,training_features,
                base=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile,
                external_masks=external_masks_active,raw_train=raw_train)
            if provider:
                training_features["custom_mask_provider"]=provider
                exact_resume=True
        except (ValueError,OSError) as exc:
            errors.append(str(exc))
        custom_data=selected_data_components(raw_train,datasets)
        apply_planner_component(raw_train,draft,errors)
        if custom_data:
            # Locally loaded Python modules are not spawn-picklable in v1.
            # Default only absent workers; explicitly incompatible counts are refused.
            draft.setdefault("NUM_WORKERS",0)
            draft.setdefault("DATA_SCAN_WORKERS",1)
            if draft.get("NUM_WORKERS")!=0 or draft.get("DATA_SCAN_WORKERS")!=1:
                errors.append("Local data components need zero loader workers and one scan worker")
            if not draft.get("CACHE_DIR") and draft.get("OUTPUT_DIR") and draft.get("RUN_NAME"):
                draft["CACHE_DIR"]=str(Path(draft["OUTPUT_DIR"])/draft["RUN_NAME"]/"cache")
            if draft.get("CAPTION_PRIORITY_SCHEDULE") or draft.get("GROUPED_CAPTION_VIEWS") or draft.get("KANDINSKY_UPSCALE"):
                errors.append("Custom data components cannot yet be combined with grouped or priority captions or Kandinsky")
        from custom_training_hooks import select_hooks
        custom_hooks=select_hooks(raw_train,draft,training_features,errors,
                                  ordinary=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile,
                                  incompatible=bool(spatial or stepped_grid or noise_cfg or next_sample or cfg_train
                                                    or loss_cap or sample_loss or dynamic_recovery))
        if custom_hooks:
            training_features['custom_training_hooks']=custom_hooks
        from custom_adapter_components import adapter_profile_errors
        from custom_full_weights import select_full_weights
        full_weights=select_full_weights(network,draft,training_features,errors,
            ordinary=full_profile and arch in ('moss_image','moss_image:base') and not edit_mode and not arc_full)
        if full_weights:
            training_features['custom_full_weights']=full_weights
            exact_resume=True
        from whole_hadamard import select as select_whole_hadamard
        if select_whole_hadamard(network,draft,training_features,errors,
                ordinary=full_profile and arch in ('moss_image','moss_image:base') and not edit_mode and not arc_full,
                resume_lr=resume_rate is not None):
            training_features['whole_hadamard_int8']=True
            exact_resume=True
        custom_adapter=is_custom(algo)
        if custom_adapter:
            errors.extend(adapter_profile_errors(draft,network,training_features,raw_train,ordinary=arch in ('moss_image','moss_image:base') and not edit_mode and not full_profile))
        custom_opt=is_custom(draft.get('OPTIMIZER'))
        custom_schedule=is_custom((draft.get('SCHEDULE') or {}).get('mode'))
        custom_sampler=is_custom(raw_train.get("timestep_type"))
        custom_loss=is_custom(raw_train.get("loss_type"))
        custom_weighting=is_custom(raw_train.get("weighting_component"))
        if custom_opt or custom_schedule or custom_sampler or custom_loss or custom_weighting or custom_data or custom_hooks or custom_adapter:
            # v1 exposes ordinary native non-fused adapters; other runtime
            # profiles must be deliberately verified, not silently rewritten.
            if (arch not in ('moss_image','moss_image:base') or edit_mode or full_profile
                    or draft.get('PRECISION')!='bf16' or draft.get('TRAIN_QWEN_TEXT')
                    or draft.get('FUSED_STEP') or (raw_train.get('optimizer_params') or {}).get('fused')
                    or draft.get('OPTIM_STATE') not in (None,'gpu') or (not custom_loss and raw_train.get('loss_type','mse')!='mse')
                    or draft.get('CLEAN_END_SHARE') or any(raw_train.get(k) for k in ('t0_loss_target','target_norm_std','do_fft_loss','diffusion_feature_extractor_path','do_cfg','inverted_mask_prior'))
                    or any(draft.get(k) for k in ('MASKED_TRAINING','ELEMENT_BOOST','DOP_ENABLED',
                         'SDA_ENABLED','BLANK_PRESERVE_WEIGHT','DISTILL_WEIGHT','POSITIVE_CONTRAST_ENABLED'))
                    or training_features.get('scheduled_updates') or training_features.get('subject_boost')):
                errors.append('Custom components v1 require ordinary BF16 Base adapter training without additional objectives or in-backward updates')
            exact_resume=True
        exact_resume = exact_resume or feature_exact_resume
        errors.extend(feature_errors)
        return {'draft': draft, 'compat': {**training_features, 'preserve_dropped_trigger': trigger if preserve_active else '', 'adapter_export_dtype':save_dtype,
                                            **({'dataset_preserve_triggers':per_dataset_preservation} if per_dataset_preservation is not None else {}),
                                            **({'adapter_export_style':save_style} if save_style else {}),
                                            'per_example_loss':sample_loss,
                                            **({'full_base_adafactor':True} if full_profile else {}),
                                            **({'arc_xpu_full': True} if arc_full else {}),
                                            **({'arc_xpu_full_probe': True} if arc_probe is True else {}),
                                            **({'arc_xpu_edit': True} if arc_edit is True else {}),
                                            **({'spatial_loss':spatial} if spatial else {}),
                                            **({'stepped_grid':stepped_grid} if stepped_grid else {}),
                                            **({'dynamic_recovery':True} if dynamic_recovery else {}),
                                            **({'noise_config':noise_cfg} if noise_cfg else {}),
                                            **({'next_sample':next_sample} if next_sample else {}),
                                            **({'train_cfg':cfg_train} if cfg_train else {}),
                                            **({'loss_cap':loss_cap} if loss_cap else {}),
                                            **({'resume_control_changes':resume_controls} if resume_controls else {}),
                                            **({'model_asset_variant':('base' if model.get('arch') in ('moss_image:base','moss_image:base_edit') else 'sft')}
                                               if str(model.get('name_or_path','')).startswith('Comfy-Org/MOSS-Image') else {}),
                                            **({'official_moss_edit':official_edit} if official_edit is not None else {}),
                                            **({'official_moss_edit_preview':official_preview_controls} if official_preview_controls else {}),
                                            **({'official_moss_edit_vision_preview':official_preview_vision} if official_preview_vision else {}),
                                            'pretrained_lora_path':init_lora or '',
                                            'dataset_network_scales':dataset_network_scales if network_scales_active else None,
                                            'lora_neuron_dropout':neuron_dropout,
                                            'packed_network_scale':packed_scale,
                                            'external_mask_policies':external_mask_policies if external_masks_active else None,
                                            'inverted_mask_prior':inverted_prior,
                                            'ema_artifacts':ema_artifact,
                                            **({'ema_feedback':ema_feedback} if ema_feedback is not None else {}),
                                            'live_tag_ops':live_tag_ops,
                                            **({'unload_text_encoder':{'training_prompt':trigger or '',
                                                'dataset_captions':raw_train.get('cache_text_embeddings') is True}}
                                               if unload_text else {}),
                                            **({'worker_caption_policy':True} if worker_caption_policy else {}),
                                            **({'worker_priority_policy':worker_priority_policy} if worker_priority_policy else {}),
                                            'prior_regularization_flags':prior_regularization_flags if teacher_prior else None,
                                            'regularization_caption_flags':regularization_rows if any(regularization_rows) else None,
                                            'regularization_lanes':regularization_rows if alternate_reg else None,
                                            'dataset_latent_cache_flags':dataset_latent_cache_flags if len(latent_caches) > 1 else None,
                                            'dataset_dropout_rates':dataset_dropout_rates if len(dropouts) > 1 else None,
                                            'caption_priority_job_trigger':trigger if draft.get('CAPTION_PRIORITY_SCHEDULE') else '',
                                            **({'caption_priority_dataset_triggers':priority_dataset_triggers,
                                                'caption_priority_preserve_dropout':preserve_active} if priority_dataset_triggers is not None else {}),
                                            'element_boost_model_root':detector_root,
                                            'preserve_trigger_cached':bool(official_edit is None and preserve_active and (raw_train.get('cache_text_embeddings', False) or unload_text)),
                                            'dynamic_shift': {'base_seq':raw_train.get('dynamic_shift_base_sequence',256), 'max_seq':raw_train.get('dynamic_shift_max_sequence',4096), 'base_shift':raw_train.get('dynamic_shift_base',0.5), 'max_shift':raw_train.get('dynamic_shift_max',1.16)} if raw_train.get('timestep_dynamic_shift') else None,
                                            'convrot_transformer':transformer_convrot, 'convrot_text':text_convrot,
                                            'w4_transformer':transformer_w4, 'w4_text':text_w4,
                                            **({'stock_uintx_bits': stock_uintx_bits} if stock_uintx_bits else {}),
                                            'portable_fp8':transformer_fp8, 'fused_blank':fused_blank, **({'shared_experimental':True} if draft.get('OPTIMIZER')=='automagicexperiment' and draft.get('OPTIMIZER_KWARGS',{}).get('in_backward') else {}), 'aitk_dop_trigger':dop_activation_trigger if aitk_dop else '',
                                            **({'aitk_dop_dataset_triggers':dop_dataset_triggers} if dop_dataset_triggers is not None else {}),
                                            'aitk_dop_cached':bool(aitk_dop and raw_train.get('cache_text_embeddings', False)),
                                            'aitk_dop_class':dop_class if aitk_dop else '',
                                            'periodic_preview_start':(process.get('sample') or {}).get('sample_start_step',0),
                                            'preview_options':per_preview,
                                            **({'preview_format':preview_ext} if preview_ext!='png' else {}),
                                            'strict_resume_recipe':exact_resume,
                                            'resume_lr_override':resume_rate,
                                            **({'target_prediction_std':target_std} if target_std is not None else {}),
                                            **({'aitk_fft_loss':fft_config} if fft_config is not None else {}),
                                            **({'aitk_x0_loss':explicit_x0} if explicit_x0 is not None else {}),
                                            **({'aitk_dfe_v10':dfe_config} if dfe_config is not None else {}),
                                            'full_base_lr_resume':full_base_lr_resume,
                                            'validation_items_active':val_active,
                                            'first_preview':first_preset,
                                            'preview_on_resume':bool(raw_train.get('force_first_sample') and not raw_train.get('skip_first_sample') and not raw_train.get('disable_sampling'))}, 'errors': errors,
                'ready': not errors, 'note': 'Only the narrow tested MOSS profile is available; other settings remain gated.' + quant_note}
    except (KeyError, TypeError, AttributeError, UnsupportedSettings) as exc:
        return {'draft': {}, 'errors': [str(exc)], 'ready': False, 'note': 'Invalid or unsupported job structure.'}

