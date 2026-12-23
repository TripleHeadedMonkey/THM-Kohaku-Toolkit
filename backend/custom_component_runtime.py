"""Register selected trusted local components in the pinned Kohaku registries."""
import inspect
import sys
import types

from custom_components import is_custom, read_component, custom_settings
from skins.aitk_errors import UnsupportedSettings

_LOADED = {}

def _selected(kind, name, options):
    if not isinstance(options, dict):
        raise UnsupportedSettings("Custom component options must be an object")
    spec, code, source = read_component(kind, name)
    raw = {key:value for key,value in options.items() if key!="component_sha256"}
    expected = custom_settings(kind,name,raw)
    if expected != options or expected["component_sha256"]!=spec["sha256"]:
        raise UnsupportedSettings(f"Custom {kind} {name} changed or its options differ; inspect the job again")
    return spec,code,source

def _validate_module(module,name,options):
    validator=getattr(module,"validate_options",None)
    if validator is not None:
        if not callable(validator):
            raise UnsupportedSettings(f"{name} validate_options must be callable")
        try:
            validator(**{k:v for k,v in options.items() if k!="component_sha256"})
        except (ValueError,TypeError) as exc:
            raise UnsupportedSettings(f"{name}: {exc}") from exc


def _implementation(kind,name,options,registry_names):
    spec,code,source = _selected(kind,name,options)
    key=(kind,name)
    module_name=f"_thm_component_{kind}_{name}_{spec['sha256'][:12]}"
    if key in _LOADED:
        if _LOADED[key]!=spec["sha256"]:
            raise UnsupportedSettings(f"{name} changed; restart the worker")
        _validate_module(sys.modules[module_name],name,options)
        return None,spec
    if name in registry_names:
        raise UnsupportedSettings(f"Custom component name collides with an existing {kind}: {name}")
    module=types.ModuleType(module_name)
    module.__file__=str(source)
    sys.modules[module_name]=module
    try:
        exec(compile(code,str(source),"exec"),module.__dict__)
    except Exception as exc:
        sys.modules.pop(module_name,None)
        raise UnsupportedSettings(f"Cannot load {name}: {exc}") from exc
    _validate_module(module,name,options)
    return module,spec

def register_selected(settings):
    from custom_adapter_components import register_adapter
    register_adapter(settings)
    register_objectives(settings)
    register_data_components(settings)
    optimizer=settings.get("OPTIMIZER")
    if is_custom(optimizer):
        from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS, STATE_BYTES
        module,opt_spec=_implementation("optimizer",optimizer,settings.get("OPTIMIZER_KWARGS"),OPTIMIZERS.names())
        if module is not None:
            builder=getattr(module,"build_optimizer",None)
            if not callable(builder):
                raise UnsupportedSettings(f"{optimizer} must export build_optimizer")
            def wrapped(groups,device,lr,betas,eps,component_sha256=None,**options):
                resolved=custom_settings("optimizer",optimizer,options)
                if component_sha256!=opt_spec["sha256"] or resolved["component_sha256"]!=component_sha256:
                    raise UnsupportedSettings("Selected custom optimizer changed before construction")
                return builder(groups,device,lr=lr,betas=betas,eps=eps,**options)
            # Native Kohaku validates builder kwargs from the callable signature.
            wrapped.__signature__=inspect.Signature([
                *(inspect.Parameter(key,inspect.Parameter.POSITIONAL_OR_KEYWORD)
                  for key in ("groups","device","lr","betas","eps")),
                inspect.Parameter("component_sha256",inspect.Parameter.KEYWORD_ONLY),
                *(inspect.Parameter(key,inspect.Parameter.KEYWORD_ONLY,default=rule["default"])
                  for key,rule in opt_spec["fields"].items()),
            ])
            OPTIMIZERS.add(optimizer,wrapped)
            STATE_BYTES[optimizer]=opt_spec["state_bytes"]
            _LOADED[("optimizer",optimizer)]=opt_spec["sha256"]
    schedule=settings.get("SCHEDULE",{})
    name=schedule.get("mode") if isinstance(schedule,dict) else None
    if is_custom(name):
        from anyschedule.base import BaseScheduler, registered_schedulers, register_scheduler
        custom={k:v for k,v in schedule.items() if k not in ("mode","warmup","end")}
        module,spec=_implementation("scheduler",name,custom,registered_schedulers)
        if module is not None:
            cls=getattr(module,"Scheduler",None)
            if not isinstance(cls,type) or not issubclass(cls,BaseScheduler):
                raise UnsupportedSettings(f"{name} must export a Scheduler subclass of BaseScheduler")
            class VerifiedScheduler(cls):
                def _sub_init(self,component_sha256=None,**options):
                    resolved=custom_settings("scheduler",name,options)
                    if component_sha256!=spec["sha256"] or resolved["component_sha256"]!=component_sha256:
                        raise UnsupportedSettings("Selected custom scheduler changed before construction")
                    return super()._sub_init(**options)
            register_scheduler(name)(VerifiedScheduler)
            _LOADED[("scheduler",name)]=spec["sha256"]


def _register_factory(kind, name, options, registry, export, injected=()):
    module,spec=_implementation(kind,name,options,registry.names())
    if module is None:
        return
    factory=getattr(module,export,None)
    if not callable(factory):
        raise UnsupportedSettings(f"{name} must export {export}")
    def verified(component_sha256=None,**kwargs):
        native={k:v for k,v in kwargs.items() if k in injected}
        fields={k:v for k,v in kwargs.items() if k not in injected}
        resolved=custom_settings(kind,name,fields)
        if component_sha256!=spec["sha256"] or resolved["component_sha256"]!=component_sha256:
            raise UnsupportedSettings(f"Selected custom {kind} changed before construction")
        result=factory(**native,**fields)
        if kind=="timestep":
            if not callable(getattr(result,"sample",None)):
                raise UnsupportedSettings(f"{name} must return a sampler with sample(batch,generator,step)")
        elif kind in ("caption","dataset","planner"):
            required={"caption":("render","estimate_chars"),"dataset":("walk","open"),"planner":("plan",)}[kind]
            if not all(callable(getattr(result,key,None)) for key in required):
                raise UnsupportedSettings(f"{name} must return a {kind} with {', '.join(required)}")
        elif not callable(result):
            raise UnsupportedSettings(f"{name} must return a callable {kind}")
        return result
    registry.add(name,verified)
    _LOADED[(kind,name)]=spec["sha256"]


def register_objectives(settings):
    timestep=settings.get("TIMESTEP")
    if is_custom(timestep):
        from kohakumoss.diffusion.timestep import TIMESTEPS
        _register_factory("timestep",timestep,settings.get("TIMESTEP_KWARGS"),TIMESTEPS,"build_sampler")
    loss=settings.get("LOSS")
    if is_custom(loss):
        from kohakumoss.diffusion.objective import LOSSES
        _register_factory("loss",loss,settings.get("LOSS_KWARGS"),LOSSES,"build_loss",("token_mse","masked"))
    weighting=settings.get("WEIGHTING")
    if isinstance(weighting,dict) and is_custom(weighting.get("name")):
        from kohakumoss.diffusion.objective import WEIGHTINGS
        _register_factory("weighting",weighting["name"],{k:v for k,v in weighting.items() if k!="name"},WEIGHTINGS,"build_weighting")


def register_data_components(settings):
    from kohakumoss_data.registry import CAPTIONS, SOURCES, PLANNERS
    for entry in settings.get("DATASETS") or ():
        source=entry.get("source")
        if is_custom(source):
            options={k:v for k,v in entry.items() if k not in
                     ("source","path","txt_as","caption","weight","loss_weight","catalog","import_to")}
            _register_factory("dataset",source,options,SOURCES,"build_source",("path","txt_as"))
        caption=entry.get("caption")
        if isinstance(caption,dict) and is_custom(caption.get("template")):
            _register_factory("caption",caption["template"],{k:v for k,v in caption.items() if k!="template"},CAPTIONS,"build_caption")
    planner=settings.get("RESOLUTION_MODE")
    if is_custom(planner):
        injected=("catalog","geometry","seed","flip","caption_variants","text_len","batching","overlong",
                  "max_tokens","max_samples","batch_size","balance","reference_tokens")
        _register_factory("planner",planner,settings.get("PLANNER_KWARGS"),PLANNERS,"build_planner",injected)


def load_mask_provider(name,options):
    module,spec=_implementation("mask",name,options,())
    if module is None:
        module=sys.modules[f"_thm_component_mask_{name}_{spec['sha256'][:12]}"]
    builder=getattr(module,"build_mask_provider",None)
    if not callable(builder):
        raise UnsupportedSettings(f"{name} must export build_mask_provider")
    provider=builder(**{k:v for k,v in options.items() if k!="component_sha256"})
    if not callable(provider):
        raise UnsupportedSettings(f"{name} must return a callable mask provider")
    _LOADED[("mask",name)]=spec["sha256"]
    return provider


def load_callable_component(kind,name,options,export):
    """Construct a selected, reviewed callable from its pinned local descriptor."""
    module,spec=_implementation(kind,name,options,())
    if module is None:
        module=sys.modules[f"_thm_component_{kind}_{name}_{spec['sha256'][:12]}"]
    builder=getattr(module,export,None)
    if not callable(builder):
        raise UnsupportedSettings(f"{name} must export {export}")
    result=builder(**{k:v for k,v in options.items() if k!="component_sha256"})
    if not callable(result):
        raise UnsupportedSettings(f"{name} must return a callable {kind}")
    _LOADED[(kind,name)]=spec["sha256"]
    return result
