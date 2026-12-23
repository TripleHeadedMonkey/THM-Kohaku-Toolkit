from dataclasses import replace
import torch
from lycoris.modules import LohaModule
from kohakumoss.adapters.kinds.lowrank import LOHA
from kohakumoss.adapters.export.convert import native

class InitializedLoha(LohaModule):
    def __init__(self,*args,init_gain=.75,**kwargs):
        super().__init__(*args,**kwargs)
        # Adjust only the initial nonzero factors. Keep LoHa's zero-start update.
        with torch.no_grad():
            self.hada_w1_b.mul_(init_gain)
            self.hada_w2_b.mul_(init_gain)

def build_adapter_kind(name):
    return replace(LOHA,name=name,module=InitializedLoha,algos={name:name},comfy_tensors=native)
