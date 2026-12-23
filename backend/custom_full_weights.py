"""Selective full-matrix training, with native FullTrainable checkpoint/export lifecycle."""
from contextlib import contextmanager
from pathlib import Path
import re
from shutil import disk_usage
from custom_components import custom_settings, is_custom
from skins.aitk_errors import UnsupportedSettings


def select_full_weights(network,draft,features,errors,*,ordinary):
    name=network.get('full_weight_component')
    if name is None:
        if network.get('full_weight_component_params') or network.get('full_weight_targets'):
            errors.append('Select a local full-weight method before its settings or targets')
        return None
    if not is_custom(name) or not ordinary or draft.get('STREAM')!='off' or draft.get('SAMPLE_EVERY',0):
        errors.append('Local full-weight methods require ordinary resident Full Model Base training with previews off')
        return None
    targets=network.get('full_weight_targets')
    limit=network.get('full_weight_max_elements',1_000_000)
    if (not isinstance(targets,list) or not targets or len(targets)>64 or any(not isinstance(x,str) or not re.fullmatch(r'[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*',x)
                                      or x.startswith('text_embedder.') for x in targets) or len(set(targets))!=len(targets)
            or type(limit) is not int or not 1<=limit<=16_000_000):
        errors.append('Choose exact distinct transformer linear module paths and a trainable-element budget of 1 to 16 million')
        return None
    if any(features.get(k) for k in ('scheduled_updates','subject_boost','custom_mask_provider')):
        errors.append('Additional objectives are not verified for local full-weight methods')
        return None
    try:
        options=custom_settings('full_weight',name,network.get('full_weight_component_params') or {})
    except UnsupportedSettings as exc:
        errors.append(str(exc));return None
    # Preserve small selected trainables at FP32 master precision. Ordinary full
    # training uses its own in-backward BF16 Adafactor profile and is unchanged.
    draft.update(FUSED_STEP=False,CHECKPOINT_EXPORT=False,KEEP_LAST=1)
    return {'name':name,'options':options,'targets':targets,'max_elements':limit}


def full_weight_budget(settings,spec):
    from skins.full_base_adafactor import file_budget
    file_budget(settings,save=False)
    weights=Path(settings['WEIGHTS'])
    target=Path(settings['OUTPUT_DIR']).resolve()
    parent=next((x for x in (target,*target.parents) if x.is_dir()),None)
    # One final full checkpoint, two small atomic-rotation training states,
    # optimizer state and generous headroom. No intermediate merged exports.
    budget=weights.stat().st_size+64*spec['max_elements']+(4<<30)
    if parent is None or disk_usage(parent).free<budget:
        raise ValueError(f'Selective full-weight training needs {budget/2**30:.1f} GiB free on the output drive')


def load_method(spec):
    from custom_component_runtime import load_callable_component
    return load_callable_component('full_weight',spec['name'],spec['options'],'build_full_weight_method')


def construct_trainable(backbone,spec,method):
    import torch
    from torch import nn
    from torch.nn.utils import parametrize
    from kohakumoss.model.linear import MossLinear
    from kohakumoss.training.full import FullTrainable
    from kohakumoss.model.io.save import export_state
    from safetensors.torch import save_file
    modules=dict(backbone.named_modules())
    targets=[]
    for name in spec['targets']:
        module=modules.get(name)
        if not isinstance(module,MossLinear) or module.base is not None or module.compute is not None or module.weight.ndim!=2:
            raise ValueError(f'Full-weight target {name} is not a dense native MossLinear matrix')
        targets.append((name,module))
    if sum(m.weight.numel() for _,m in targets)>spec['max_elements']:
        raise ValueError('Selected full-size matrices exceed the trainable-element budget')
    backbone.requires_grad_(False)
    names=set()
    parametrized={}
    for name,module in targets:
        # A plugin may train the actual weight directly, or return a deterministic
        # nn.Module parametrization with one or more full-size trainable factors.
        transform=method(name,module.weight.detach())
        if transform is None:
            names.add(name+'.weight')
            continue
        if not isinstance(transform,nn.Module):
            raise ValueError('Full-weight method must return a torch module or None')
        params=list(transform.named_parameters())
        if not params or any(p.shape!=module.weight.shape or p.device!=module.weight.device or not p.is_floating_point() for _,p in params):
            raise ValueError('Full-weight factors must be full-size floating point matrices on the weight device')
        if list(transform.named_buffers()):
            raise ValueError('Full-weight v1 does not support additional mutable buffers')
        before=module.weight.detach()
        with torch.no_grad():
            initial=transform(before)
        if initial.shape!=before.shape or initial.dtype!=before.dtype or not torch.equal(initial,before):
            raise ValueError('Full-weight parametrization must start at the original weight exactly')
        parametrize.register_parametrization(module,'weight',transform)
        parametrized[name+'.weight']=module
        names.update(name+'.parametrizations.weight.0.'+key for key,_ in params)
    live=dict(backbone.named_parameters())
    if sum(live[n].numel() for n in names)>spec['max_elements']:
        raise ValueError('Actual full-weight trainable factors exceed the configured budget')
    # Native FullTrainable selects, groups and restores parameters by exact name.
    pattern=r'^(?!(?:'+'|'.join(re.escape(n) for n in sorted(names))+r')$)'
    class SelectedFullTrainable(FullTrainable):
        @torch.no_grad()
        def load_state_dict(self,state):
            if set(state)!=self.names:
                raise ValueError('Selected full-weight checkpoint parameter names differ')
            return super().load_state_dict(state)
        def export(self,path,fmt,metadata,row_scales=None,fused_qkv=False):
            if fmt!='merged':
                raise ValueError('Local full-weight v1 exports a merged Comfy model')
            if not parametrized:
                return super().export(path,fmt,metadata,row_scales,fused_qkv)
            with torch.no_grad():
                effective={key:module.weight.detach() for key,module in parametrized.items()}
                result=export_state(self.model,self.dtype,fused_qkv,weights=effective)
                save_file(result,str(path),dict(metadata or {}) or None)
    selected=SelectedFullTrainable(backbone,(pattern,))
    if selected.names!=names:
        raise ValueError('Native selected full-weight parameters differ')
    from kohakumoss_common.log import get_logger
    get_logger(__name__).info(f'Full-weight method {spec["name"]}: {len(names)} trainable matrices, {sum(p.numel() for p in selected.trainable_params())} elements')
    return selected


@contextmanager
def full_weight_scope(spec):
    if not spec:
        yield
        return
    from kohakumoss.training.build import model
    original=model.build_trainable
    method=load_method(spec)
    def build(k,backbone,prec,device):
        if k.get('ALGO')!='full':
            raise ValueError('Full-weight method can only construct Full Model training')
        return construct_trainable(backbone,spec,method)
    model.build_trainable=build
    try:
        yield
    finally:
        model.build_trainable=original
