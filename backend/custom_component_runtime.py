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

def _implementation(kind,name,options,registry_names):
    spec,code,source = _selected(kind,name,options)
    key=(kind,name)
    if key in _LOADED:
        if _LOADED[key]!=spec["sha256"]:
            raise UnsupportedSettings(f"{name} changed; restart the worker")
        return None,spec
    if name in registry_names:
        raise UnsupportedSettings(f"Custom component name collides with an existing {kind}: {name}")
    module_name=f"_thm_component_{kind}_{name}_{spec['sha256'][:12]}"
    module=types.ModuleType(module_name)
    module.__file__=str(source)
    sys.modules[module_name]=module
    try:
        exec(compile(code,str(source),"exec"),module.__dict__)
    except Exception as exc:
        sys.modules.pop(module_name,None)
        raise UnsupportedSettings(f"Cannot load {name}: {exc}") from exc
    return module,spec

def register_selected(settings):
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
