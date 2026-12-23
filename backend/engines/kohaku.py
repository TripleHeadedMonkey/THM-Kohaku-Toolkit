"""Kohaku MOSS adapter: native capability discovery, validation and execution."""
from contextlib import contextmanager, nullcontext
import runpy
from pathlib import Path

from engines.native_location import native_script


def register_compatibility():
    """Load the same repo-owned registry plugins in each worker process."""
    import skins.caption_fallback  # Register the optional skin-specific caption template.
    import skins.aitk_image_manifest  # Register the AI Toolkit JSON source.
    import skins.caption_source  # Register explicit sidecar extensions.
    import skins.flip_source  # Register AI Toolkit-style folder flip variants.
    import skins.priority_fallback_source  # Register pre-planning structured caption fallback.
    import skins.paired_caption_source  # Register paired instruction extensions.
    import skins.aitk_moss_control_folder  # Register official AITK MOSS control-folder inputs.
    import skins.aitk_adam  # Register the classic coupled-decay variants.
    import skins.aitk_prodigy  # Register forwarding for Prodigy configuration.
    import skins.aitk_extra_optimizers  # Register other installed stock optimizers.
    import skins.aitk_pseudo_huber  # Register the compatible AI Toolkit loss.
    import skins.lr_schedules  # Register skin-specific schedules with Kohaku's scheduler.
    import skins.timesteps  # Register additional timestep sampling modes.
    import skins.aitk_stock_weighting  # Register the explicit stock timestep curves.
    import skins.dataset_resolutions  # Register per-dataset resolution planning.


class KohakuMossEngine:
    id = 'kohaku_moss'

    def __init__(self, progress_store=None):
        self.progress_store = progress_store

    def capabilities(self):
        import skins.aitk_extra_optimizers
        from kohakumoss.diffusion.timestep import TIMESTEPS
        from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS
        from kohakumoss.training.knobs import KNOWN
        return {'id': self.id, 'optimizers': sorted(OPTIMIZERS.names()),
                'timesteps': sorted(TIMESTEPS.names()), 'settings': sorted(KNOWN),
                'execution': False}

    def validate(self, settings):
        register_compatibility()
        from kohakumoss.training.knobs import KNOWN, check
        if not isinstance(settings, dict):
            return {'ok': False, 'errors': ['Settings must be a JSON object']}
        if settings.get('OPTIMIZER')=='adafactor_bf16_full':
            from skins.full_base_adafactor import register
            register()
        bad = sorted(set(settings) - KNOWN)
        if bad: return {'ok': False, 'errors': ['Unknown Kohaku settings: ' + ', '.join(bad)]}
        try:
            from custom_component_runtime import register_selected
            register_selected(settings)
            g = runpy.run_path(str(native_script('train/moss.py')), run_name='kohaku_toolkit_validation')
            g.update(settings)
            check(g)
            return {'ok': True, 'errors': []}
        except SystemExit as exc:
            return {'ok': False, 'errors': [str(exc)]}
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {'ok': False, 'errors': [f'{type(exc).__name__}: {exc}']}

    @contextmanager
    def validation_scope(self, compat):
        from engines.portable_fp8 import portable_fp8
        from skins.external_masks import validate_dataset_mask_sources
        with portable_fp8(compat.get('portable_fp8', False)), validate_dataset_mask_sources(compat.get('external_mask_policies'), compat.get('inverted_mask_prior', False)):
            yield

    @staticmethod
    def caption_policy_problems(compat):
        from kohakumoss_data.dataset import MossDataset
        needed = (
            ('worker_caption_policy', 'occurrence_caption'),
            ('caption_priority_dataset_triggers', 'priority_variants'),
        )
        errors=[f'MOSS caption compatibility requires the native trainer hook {method}'
                for option,method in needed if compat.get(option) and not hasattr(MossDataset, method)]
        if any(not Path(p).is_file() for row in (compat.get('official_moss_edit_preview') or ()) for p in row):
            errors.append('Each official MOSS edit preview reference must be an existing image file')
        return errors

    @staticmethod
    def check_prepared_quantized_assets(settings, compat):
        if compat.get('w4_transformer') or compat.get('w4_text'):
            from engines.convrot import has_w4a8
            if compat.get('w4_transformer') and not has_w4a8(settings.get('WEIGHTS', '')):
                raise ValueError('The 4-bit transformer option requires an existing W4A8 model file')
            if compat.get('w4_text') and not has_w4a8(settings.get('TEXT_ENCODER', '')):
                raise ValueError('The 4-bit text option requires an existing W4A8 encoder file')
        if compat.get('convrot_text'):
            from engines.convrot import has_convrot
            if not has_convrot(settings.get('TEXT_ENCODER', '')):
                raise ValueError('The selected text encoder is not an existing ConvRot INT8 file')

    def preflight(self, request):
        """Validate the translated plan under the same compatibility scope as launch."""
        from skins.contrast_schedule import require_native
        compat = request.get('compat', {})
        raw_settings = request.get('settings') or {}
        try:
            require_native(raw_settings)
            if compat.get('custom_training_hooks'):
                from custom_training_hooks import load_hooks
                load_hooks(compat['custom_training_hooks'])
            if compat.get('reviewed_caption_cuts'):
                from caption_cuts import load
                load(compat['reviewed_caption_cuts'])
            if compat.get('subject_boost'):
                from engines.accelerator_location import visible_worker_device
                from subject_boost_job import eligible_images, host_models
                if eligible_images(compat['subject_boost']):
                    kind, gpu = visible_worker_device(raw_settings.get('DEVICES', [0]))
                    if kind != 'cuda' or gpu != 0:
                        raise ValueError('Subject Boost preview requires CUDA device 0 for mask preparation.')
                    host_models()
        except (ValueError, OSError, RuntimeError) as exc:
            return {'ok': False, 'errors': [str(exc)]}
        problems = self.caption_policy_problems(compat)
        if problems:
            return {'ok': False, 'errors': problems}
        from engines.aitk_asset_resolver import resolve_assets
        from engines.moss_starter_assets import asset_plan
        try:
            assets = asset_plan(raw_settings, compat)
            if assets is not None and assets[1]:
                return {'ok': True, 'errors': [], 'model_assets_pending': assets[1]}
            settings = resolve_assets(assets[0] if assets is not None else raw_settings, compat)
            self.check_prepared_quantized_assets(settings, compat)
            if compat.get('full_base_adafactor'):
                from skins.full_base_adafactor import file_budget
                if compat.get('custom_full_weights'):
                    from custom_full_weights import full_weight_budget, load_method
                    full_weight_budget(settings,compat['custom_full_weights'])
                    load_method(compat['custom_full_weights'])
                elif compat.get('whole_hadamard_int8'):
                    from whole_hadamard import file_budget as packed_budget, require_native
                    require_native()
                    packed_budget(settings)
                else:
                    file_budget(settings, save=not compat.get('arc_xpu_full_probe'))
        except (ValueError,OSError) as exc:
            return {'ok':False,'errors':[str(exc)]}
        with self.validation_scope(compat):
            return self.validate(settings)

    def execute(self, request):
        from engines.stock_uintx import stock_uintx
        compat = request.get('compat', {})
        with self.validation_scope(compat), stock_uintx(compat.get('stock_uintx_bits')):
            return self._execute(request)

    def _execute(self, request):
        """Execute one already-claimed job in an isolated single-GPU worker process."""
        from skins.contrast_schedule import require_native
        raw_settings = request.get('settings') or {}
        require_native(raw_settings)
        from engines.accelerator_location import visible_worker_device, require_supported_xpu
        kind, selected_gpu = visible_worker_device(raw_settings.get('DEVICES', [0]))
        if request.get('compat', {}).get('arc_xpu_edit') and kind != 'xpu':
            raise ValueError('Intel Edit LoRA requires the Intel XPU runtime')
        arc_full = request.get('compat', {}).get('arc_xpu_full', False)
        arc_smoke = request.get('compat', {}).get('arc_xpu_full_probe', False)
        if arc_full:
            if kind != 'xpu':
                raise ValueError('Intel Full Model smoke test requires the Intel XPU runtime')
            from engines.arc_full_probe import arc_full_runtime, prepare_caption_cache, require_arc_device
            require_arc_device(selected_gpu)
        if kind == 'xpu':
            require_supported_xpu(raw_settings, request.get('compat', {}))
        from kohakumoss.training import entry
        from aitk_job_store import JobStopped
        from core.runner import RequestedStop
        from engines.compat_contexts import runtime_compatibility

        if self.progress_store is None:
            raise ValueError('A progress store is required to execute a job')
        from engines.aitk_asset_resolver import resolve_assets
        compat = request.get('compat', {})
        if compat.get('subject_boost'):
            from subject_boost_job import eligible_images, host_models
            if eligible_images(compat['subject_boost']):
                if kind != 'cuda' or selected_gpu != 0:
                    raise ValueError('Subject Boost preview currently requires CUDA device 0 for mask preparation.')
                host_models()
        from engines.moss_starter_assets import asset_plan, download_assets
        problems = self.caption_policy_problems(compat)
        if problems:
            raise ValueError('; '.join(problems))
        assets = asset_plan(raw_settings, compat)
        if assets is not None:
            raw_settings = download_assets(assets, request.get('approved_model_downloads'),
                                           report=lambda info: self.progress_store.update(info=info))
        settings = resolve_assets(raw_settings, compat)
        if compat.get('full_base_adafactor'):
            from skins.full_base_adafactor import file_budget
            if compat.get('custom_full_weights'):
                from custom_full_weights import full_weight_budget
                full_weight_budget(settings,compat['custom_full_weights'])
            elif compat.get('whole_hadamard_int8'):
                from whole_hadamard import file_budget as packed_budget, require_native
                if kind != 'cuda':
                    raise ValueError('Whole Transformer Hadamard INT8 requires the CUDA worker.')
                require_native()
                packed_budget(settings)
            else:
                file_budget(settings, save=not arc_smoke)
        if compat.get('resume_lr_override') is not None and not settings.get('RESUME'):
            raise ValueError('Resume learning rate override is only available for a job with a resume checkpoint')
        checked = self.validate(settings)
        if not checked['ok']:
            raise ValueError('; '.join(checked['errors']))
        self.check_prepared_quantized_assets(settings, compat)
        if compat.get('full_base_adafactor') and not arc_full:
            from skins.full_base_adafactor import resident_device_budget
            if settings.get('STREAM') != 'swap':
                resident_device_budget(selected_gpu)
            else:
                import torch
                free, _ = torch.cuda.mem_get_info(selected_gpu)
                if free < 8 * 2**30:
                    raise ValueError('Low-VRAM Full Model needs at least 8 GiB free to attempt training; 8 GB cards are not verified')
        if compat.get('convrot_transformer'):
            from engines.convrot import prepare_transformer
            self.progress_store.update(info='Preparing ConvRot transformer weights')
            cache = Path(settings['OUTPUT_DIR']) / '.kohaku_convrot_cache'
            settings['WEIGHTS'] = str(prepare_transformer(settings['WEIGHTS'], cache, cuda_device=selected_gpu))
            checked = self.validate(settings)
            if not checked['ok']:
                raise ValueError('; '.join(checked['errors']))
            self.progress_store.update(info='Preparing Kohaku model and encoders')
        g = runpy.run_path(str(native_script('train/moss.py')), run_name='kohaku_toolkit_worker')
        g.update(settings)
        if g.get('PARALLEL') != 'none' or g.get('ENCODE_DEVICES') or len(g.get('DEVICES', ())) != 1:
            raise ValueError('Execution currently requires one GPU and no separate encoder device')
        if arc_full:
            prepare_caption_cache(g, self.progress_store)
            stop, requeue = self.progress_store.flags()
            if stop or requeue:
                if arc_smoke or not settings.get('RESUME'):
                    raise RequestedStop(None)
        if compat.get("custom_mask_provider"):
            from custom_mask_provider import prepare as prepare_custom_masks
            policies=prepare_custom_masks(settings,compat["custom_mask_provider"],self.progress_store)
            # Include mask contents in the strict checkpoint identity.
            compat=compat|{"external_mask_policies":policies}
        cuts, cut_hook = None, nullcontext()
        if compat.get('reviewed_caption_cuts'):
            from caption_cuts import fingerprint, load, use_cuts, use_packed_cuts
            cuts = load(compat['reviewed_caption_cuts'])
            compat = compat | {'reviewed_caption_cuts_digest': fingerprint(cuts)}
            if not compat.get('scheduled_updates'):
                cut_hook = use_packed_cuts(entry,cuts) if compat.get("whole_hadamard_int8") else use_cuts(cuts)
        if arc_smoke:
            from engines.progress_hook import progress_hook
            hooks = progress_hook(entry, self.progress_store, resumable=False)
        else:
            hooks = runtime_compatibility(entry, self.progress_store, settings, compat)
        region_hook = nullcontext()
        mask_manifest = None
        if compat.get('subject_boost'):
            from subject_boost_job import prepare
            from subject_boost_runtime import load_subject_boost_manifest, subject_boost_context
            policy = compat['subject_boost']
            mask_manifest = prepare(policy, settings['OUTPUT_DIR'], self.progress_store)
            if mask_manifest is not None:
                masks, _ = load_subject_boost_manifest(mask_manifest, policy['dataset'])
                if not any(masks.values()):
                    raise ValueError('Subject Boost was requested but no named region passed the mask review. '
                                     'Review the masks before retrying; ordinary training was not started.')
                if not compat.get('scheduled_updates'):
                    region_hook = subject_boost_context(mask_manifest, policy['dataset'], strength=policy['strength'])
        try:
            with (arc_full_runtime(settings, audit_smoke=arc_smoke) if arc_full else nullcontext()), hooks, region_hook, cut_hook:
                if compat.get('scheduled_updates'):
                    if kind != 'cuda':
                        raise ValueError('Scheduled updates are verified on one CUDA GPU.')
                    from scheduled_job import run_job
                    run_job(g, compat['scheduled_updates'], self.progress_store,
                            region=compat.get('subject_boost'), mask_manifest=mask_manifest, reviewed_cuts=cuts)
                else:
                    entry.run(g)
        except JobStopped as exc:
            raise RequestedStop(exc.checkpoint) from exc
