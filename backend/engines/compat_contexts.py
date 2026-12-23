"""Composition point for independently scoped AI Toolkit runtime features.

Entry hooks can wrap the same native callback. Keep the documented order:
outer hooks start first, and ExitStack restores every prior hook on error or stop.
Native validation and model placement remain in the engine adapter.
"""
from contextlib import contextmanager, ExitStack


@contextmanager
def entered_hooks(hooks):
    with ExitStack() as stack:
        for hook in hooks:
            stack.enter_context(hook)
        yield


def runtime_hooks(entry, progress_store, settings, compat):
    from engines.progress_hook import progress_hook
    from skins.trigger_dropout import trigger_dropout
    from skins.regularization_lanes import regularization_lanes
    from skins.optimizer_resume_identity import guard_optimizer_resume
    from skins.resume_recipe import strict_resume_recipe
    from skins.resume_lr import resume_lr_override
    from skins.adapter_export import export_dtype
    from skins.lora_neuron_dropout import lora_neuron_dropout
    from skins.ema_artifacts import ema_artifacts
    from skins.fused_blank import fused_blank_compat
    from skins.per_example_loss import per_example_loss
    from skins.aitk_spatial_loss import spatial_loss
    from skins.aitk_noise_and_cap import noise_and_cap
    from skins.aitk_next_sample import train_next_sample
    from skins.aitk_train_cfg import train_cfg
    from skins.external_masks import external_masks
    from skins.live_tag_operations import live_tag_operations
    from skins.worker_caption_policy import worker_caption_policy
    from skins.teacher_prior_regularization import teacher_prior_regularization
    from skins.pretrained_lora import pretrained_lora
    from skins.dataset_network_scale import dataset_network_scale
    from skins.aitk_dop import aitk_dop
    from skins.preview_resume import preview_on_resume
    from skins.preview_schedule import delayed_periodic_preview
    from skins.first_preview import first_preview
    from skins.preview_options import individual_preview_options
    from skins.preview_format import preview_encoding
    from skins.dynamic_shift import dynamic_shift
    from skins.detector_environment import detector_environment
    from skins.edit_preview import mixed_edit_previews
    from skins.dataset_dropout import dataset_dropout
    from skins.validation_items import isolated_validation_data
    from skins.caption_priority_trigger import caption_priority_trigger
    from skins.mixed_latent_cache import mixed_latent_cache
    from skins.mixed_edit_reference_cache import mixed_edit_reference_cache
    from skins.text_prefill_unload import release_after_prefill

    from skins.aitk_moss_multimodal import official_edit_runtime

    if compat.get('full_base_adafactor') and not compat.get('arc_xpu_full') and not compat.get('custom_full_weights'):
        from skins.full_base_adafactor import resident_bf16_adafactor
        yield resident_bf16_adafactor(True)
    from whole_hadamard import runtime as packed_hadamard
    yield packed_hadamard(entry, settings, compat.get('whole_hadamard_int8'))
    from custom_full_weights import full_weight_scope
    yield full_weight_scope(compat.get('custom_full_weights'))
    yield progress_hook(entry, progress_store, resumable=not compat.get('arc_xpu_full_probe'))
    yield official_edit_runtime(entry, compat.get('official_moss_edit'),compat.get('official_moss_edit_preview'),
                                compat.get('official_moss_edit_vision_preview'),compat.get('preview_options'),compat.get('first_preview'))
    yield isolated_validation_data(entry, compat.get('validation_items_active',False))
    yield guard_optimizer_resume(entry)
    yield strict_resume_recipe(entry, settings, compat)
    full_rate=compat.get('full_base_lr_resume')
    rate=compat.get('resume_lr_override')
    yield resume_lr_override(entry, None if full_rate else rate, settings.get('SCHEDULE'), settings.get('OPTIMIZER_KWARGS'))
    if full_rate:
        from skins.full_adafactor_resume import full_adafactor_resume
        yield full_adafactor_resume(entry,settings.get('SCHEDULE'),rate)
    yield detector_environment(compat.get('element_boost_model_root', ''))
    yield mixed_edit_previews(bool(settings.get('EDIT_TRAINING')))
    yield dynamic_shift(compat.get('dynamic_shift'), recovery=compat.get('dynamic_recovery', False))
    yield preview_on_resume(entry, compat.get('preview_on_resume', False))
    yield delayed_periodic_preview(entry, compat.get('periodic_preview_start',0))
    yield ema_artifacts(entry, compat.get('ema_artifacts', False), compat.get('ema_feedback'))
    yield preview_encoding(entry,compat.get('preview_format'))
    yield first_preview(entry, compat.get('first_preview'))
    yield individual_preview_options(entry, compat.get('preview_options'))
    yield mixed_latent_cache(entry, compat.get('dataset_latent_cache_flags'))
    yield mixed_edit_reference_cache(
        entry,
        compat.get('dataset_latent_cache_flags'),
        bool(settings.get('EDIT_TRAINING') and not compat.get('official_moss_edit')),
    )
    yield dataset_dropout(entry, compat.get('dataset_dropout_rates'))
    priority = compat.get('worker_priority_policy')
    if not priority:
        yield caption_priority_trigger(
            compat.get('caption_priority_job_trigger', ''),
            compat.get('caption_priority_preserve_dropout', bool(compat.get('preserve_dropped_trigger'))),
            compat.get('caption_priority_dataset_triggers'),
        )
    yield aitk_dop(
        entry,
        compat.get('aitk_dop_trigger', ''),
        compat.get('aitk_dop_class', ''),
        compat.get('aitk_dop_cached', False),
        compat.get('aitk_dop_dataset_triggers'),
        workers=settings.get('NUM_WORKERS', 4) > 0,
    )
    worker_captions = compat.get('worker_caption_policy', False)
    if worker_captions:
        yield worker_caption_policy(
            entry, compat.get('live_tag_ops', False),
            compat.get('preserve_dropped_trigger', ''), compat.get('dataset_preserve_triggers'), priority,
        )
    else:
        yield trigger_dropout(
            entry,
            compat.get('preserve_dropped_trigger', ''),
            compat.get('preserve_trigger_cached', False),
            compat.get('regularization_caption_flags'),
            compat.get('dataset_preserve_triggers'),
        )
    yield release_after_prefill(entry, compat)
    yield export_dtype(compat.get('adapter_export_dtype', 'bf16'),compat.get('adapter_export_style'))
    yield lora_neuron_dropout(compat.get('lora_neuron_dropout',0.))
    yield spatial_loss(compat.get('spatial_loss'),compat.get('stepped_grid'),
                       dynamic_recovery=compat.get('dynamic_recovery', False))
    # The fused blank wrapper must capture the selected task loss so it can
    # backpropagate it before the separate preservation pass.
    from skins.automagic_experiment_backward import shared_experimental
    yield shared_experimental(compat.get('shared_experimental',False))
    from skins.target_prediction_std import target_prediction_std
    yield target_prediction_std(compat.get('target_prediction_std'))
    from skins.aitk_x0_loss import aitk_x0_loss
    yield aitk_x0_loss(compat.get('aitk_x0_loss'))
    from skins.aitk_fft_loss import aitk_fft_loss
    yield aitk_fft_loss(compat.get('aitk_fft_loss'))
    from skins.aitk_dfe_v10 import aitk_dfe_v10
    yield aitk_dfe_v10(entry,compat.get('aitk_dfe_v10'))
    yield fused_blank_compat(compat.get('fused_blank', False))
    yield noise_and_cap(compat.get('noise_config'),compat.get('loss_cap'))
    yield train_next_sample(compat.get('next_sample'))
    yield train_cfg(entry,compat.get('train_cfg'))
    yield per_example_loss(
        compat.get('per_example_loss', False),
        settings.get('GRAD_ACC', 1),
        dataset_masks=bool(compat.get('external_mask_policies')),
    )
    yield external_masks(entry, compat.get('external_mask_policies'), compat.get('inverted_mask_prior', False))
    yield live_tag_operations(compat.get('live_tag_ops', False) and not worker_captions)
    yield teacher_prior_regularization(entry, compat.get('prior_regularization_flags'))
    yield pretrained_lora(entry, compat.get('pretrained_lora_path'))
    # Install before invoking older _inputs wrappers so they see the lane-aware planner.
    yield regularization_lanes(entry, compat.get('regularization_lanes'),
                              compat.get('periodic_preview_start',0))
    from custom_training_hooks import training_hooks
    yield training_hooks(compat.get('custom_training_hooks'))
    yield dataset_network_scale(
        entry,
        compat.get('dataset_network_scales'),
        compat.get('packed_network_scale', False),
    )


def runtime_compatibility(entry, progress_store, settings, compat):
    return entered_hooks(runtime_hooks(entry,progress_store,settings,compat))
