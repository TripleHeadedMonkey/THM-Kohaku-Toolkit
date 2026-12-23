import torch
from torch import nn

class HadamardWeight(nn.Module):
    def __init__(self,weight):
        super().__init__()
        self.delta=nn.Parameter(torch.zeros_like(weight,dtype=torch.float32))
        self.gate=nn.Parameter(torch.ones_like(weight,dtype=torch.float32))
    def forward(self,base):
        return (base.float()+self.delta*self.gate).to(base.dtype)

def build_full_weight_method():
    return lambda name,weight: HadamardWeight(weight)
