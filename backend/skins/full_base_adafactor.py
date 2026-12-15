"""Narrow BF16 full-Base profile, reusing Kohaku's resident memory plan."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from shutil import disk_usage
import json
import struct

import torch
from transformers.optimization import Adafactor

NAME='adafactor_bf16_full'
FLOAT_STATE=frozenset(('exp_avg_sq_row','exp_avg_sq_col','exp_avg_sq','RMS'))


def file_budget(settings):
    """A 16-bit Base checkpoint plus headroom; final export and atomic rotation fit."""
    weights=Path(settings['WEIGHTS'])
    if not weights.is_file() or weights.suffix.casefold()!='.safetensors':
        raise ValueError('Full training needs the local BF16 MOSS Base transformer file')
    with weights.open('rb') as stream:
        prefix=stream.read(8)
        if len(prefix)!=8:
            raise ValueError('Full training needs a complete BF16 safetensors header')
        size=struct.unpack('<Q',prefix)[0]
        if not 2<=size<=16_000_000:
            raise ValueError('Full training needs a readable BF16 safetensors header')
        header=json.loads(stream.read(size))
    dtypes={row['dtype'] for k,row in header.items() if k!='__metadata__'}
    if 'BF16' not in dtypes or not dtypes <= {'BF16','F32'} or weights.stat().st_size < (8<<30):
        raise ValueError('Full training needs the unquantized BF16 MOSS Base transformer')
    target=Path(settings['OUTPUT_DIR']).resolve()
    parent=next((x for x in (target,*target.parents) if x.is_dir()),None)
    if parent is None:
        raise ValueError('Choose an existing drive for full-model output')
    # Native save keeps one previous checkpoint until atomic replacement,
    # and writes the final export after pruning, not inside each checkpoint.
    budget=2*weights.stat().st_size+(4<<30)
    if disk_usage(parent).free < budget:
        raise ValueError(f'Full training needs {budget/2**30:.1f} GiB free on the output drive')


def resident_device_budget(device):
    free,total=torch.cuda.mem_get_info(device)
    if total < 22.8*2**30 or free < 19*2**30:
        raise ValueError('The verified Full Model profile needs a 24 GiB GPU with at least 19 GiB free')


class FactoredResumeAdafactor(Adafactor):
    def load_state_dict(self,state):
        super().load_state_dict(state)
        for live,saved in zip(self.param_groups,state['param_groups'],strict=True):
            for p,index in zip(live['params'],saved['params'],strict=True):
                for key,value in state['state'].get(index,{}).items():
                    if key in FLOAT_STATE and torch.is_tensor(value):
                        self.state[p][key]=value.to(device=p.device,dtype=torch.float32,copy=True)


def register():
    from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS,STATE_BYTES,_plain_groups
    if NAME not in OPTIMIZERS.names():
        @OPTIMIZERS.register(NAME)
        def build(groups,device,lr,betas,eps,**_):
            return FactoredResumeAdafactor(_plain_groups(groups),lr=lr,relative_step=False,
                                         scale_parameter=False,warmup_init=False,beta1=None)
        STATE_BYTES[NAME]=1  # Conservative native planner allowance, not the exact factored state.


@contextmanager
def resident_bf16_adafactor(enabled):
    if not enabled:
        yield
        return
    from kohakumoss.training.build import model
    from kohakumoss.training.optim.bundle.fused import FusedStepBundle
    base_dtype=model.apply_param_dtypes
    base_workload=model.workload
    base_accumulate=FusedStepBundle._accumulate
    def apply(backbone,prec,trainable,master_16bit):
        return base_dtype(backbone,prec,trainable,True)
    def workload(k,*args,**kwargs):
        w=base_workload(k,*args,**kwargs)
        return replace(w,master_bytes=w.compute_bytes) if k.get('OPTIMIZER')==NAME else w
    @torch.no_grad()
    def accumulate(self,bad_acc,sq_acc,g):
        if not g.is_cuda or g.dtype != torch.bfloat16:
            return base_accumulate(self,bad_acc,sq_acc,g)
        # On this Windows CUDA build the native AMP foreach kernel rejects BF16.
        inv=self._inv.to(g.device)
        norm=torch.linalg.vector_norm(g,dtype=torch.float32)
        sq_acc += (norm*inv).square().reshape(()).to(sq_acc.device)
        finite=torch.isfinite(g).all()
        factor=self.factor(self,inv)
        g.mul_(torch.where(finite,factor,torch.ones_like(factor)).reshape(()))
        found=(~finite).float()
        bad_acc += found.to(dtype=bad_acc.dtype,device=bad_acc.device)
        return found
    model.apply_param_dtypes,model.workload=apply,workload
    FusedStepBundle._accumulate=accumulate
    try:
        yield
    finally:
        model.apply_param_dtypes,model.workload=base_dtype,base_workload
        FusedStepBundle._accumulate=base_accumulate
