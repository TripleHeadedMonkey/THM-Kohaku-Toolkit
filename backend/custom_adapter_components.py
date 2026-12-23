"""Use the native Kohaku Kind and LyCORIS construction registries for local adapters."""
from dataclasses import replace
import inspect
from custom_components import is_custom, custom_settings
from skins.aitk_errors import UnsupportedSettings


def adapter_profile_errors(settings,network,features,train,*,ordinary):
    if (not ordinary or settings.get('BATCH_SIZE')!=1 or settings.get('GRAD_ACC')!=1
        or network.get('dropout') or network.get('pretrained_lora_path')
        or any(settings.get(k) for k in ('DORA','TRAIN_QWEN_TEXT','FUSED_STEP','GRAD_OFFLOAD','COMPILE',
               'GROUPED_CAPTION_VIEWS','CAPTION_PRIORITY_SCHEDULE','MASKED_TRAINING','ELEMENT_BOOST',
               'POSITIVE_CONTRAST_ENABLED','SDA_ENABLED','DISTILL_WEIGHT','BLANK_PRESERVE_WEIGHT',
               'DOP_ENABLED','MASK_PRIOR_WEIGHT','STREAM_LOSS','CONCENTRATION_LOSS'))
        or any(features.get(k) for k in ('scheduled_updates','subject_boost','custom_mask_provider'))
        or any(train.get(k) for k in ('do_cfg','target_norm_std','do_fft_loss','t0_loss_target',
                    'diffusion_feature_extractor_path','inverted_mask_prior','diff_output_preservation',
                    'blank_prompt_preservation','reg_batch_schedule'))
        or settings.get('SAVE_FORMAT','comfy')!='comfy'):
        return ['Custom adapter v1 requires ordinary batch-one BF16 Base training with Comfy export, no text adapters, extra objectives or fused updates']
    return []


def register_adapter(settings):
    name=settings.get('ALGO')
    if not is_custom(name):
        return
    from custom_component_runtime import _implementation, _LOADED
    from kohakumoss.adapters.kinds import Kind, BY_ALGO, BY_MODULE, REGISTRY, register
    from lycoris.wrapper import network_module_dict
    from lycoris.modules.base import LycorisBaseModule
    options=settings.get('ALGO_KWARGS')
    module,spec=_implementation('adapter',name,options,set(BY_ALGO)|set(REGISTRY)|set(network_module_dict))
    if module is None:
        return
    builder=getattr(module,'build_adapter_kind',None)
    if not callable(builder):
        raise UnsupportedSettings(f'{name} must export build_adapter_kind(name)')
    record=builder(name)
    if (not isinstance(record,Kind) or record.name!=name or record.algos!={name:name}
            or not isinstance(record.module,type) or not issubclass(record.module,LycorisBaseModule)
            or record.module in BY_MODULE or not callable(record.diff_weight)
            or not callable(record.comfy_tensors)):
        raise UnsupportedSettings(f'{name} must return a new LyCORIS Kind, with unique module type and explicit Comfy export')
    if record.rankless or record.training_dependent or record.per_token_mask or record.draw_step:
        raise UnsupportedSettings('Local adapter v1 supports deterministic rank-based adapters without additional step state')
    # The native adapter validator inspects module __init__ for ALGO_KWARGS.
    # Inject only the manifest fields and the pinned version, without changing native knobs.
    base=record.module
    fields=spec['fields']
    class VerifiedAdapter(base):
        def __init__(self,*args,component_sha256=None,**kwargs):
            given={k:kwargs[k] for k in fields if k in kwargs}
            if custom_settings('adapter',name,given)['component_sha256']!=component_sha256 or component_sha256!=spec['sha256']:
                raise UnsupportedSettings('Selected custom adapter changed before construction')
            super().__init__(*args,**kwargs)
    VerifiedAdapter.__name__=base.__name__
    VerifiedAdapter.__init__.__signature__=inspect.Signature([
        inspect.Parameter('self',inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter('component_sha256',inspect.Parameter.KEYWORD_ONLY),
        *(inspect.Parameter(key,inspect.Parameter.KEYWORD_ONLY,default=rule['default']) for key,rule in fields.items())])
    register(replace(record,module=VerifiedAdapter))
    network_module_dict[name]=VerifiedAdapter
    from kohakumoss.training import knobs
    if name not in knobs.ALGOS:
        knobs.ALGOS=(*knobs.ALGOS,name)
    _LOADED[('adapter',name)]=spec['sha256']
