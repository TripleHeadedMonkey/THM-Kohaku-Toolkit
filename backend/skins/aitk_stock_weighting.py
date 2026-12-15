"""Pinned AI Toolkit timestep curves evaluated with Kohaku's native weighting hook."""
from functools import lru_cache
from pathlib import Path
import json
import torch
from kohakumoss.diffusion.objective import WEIGHTINGS

CURVES=("full_bell","half_bell","weighted")


@lru_cache(maxsize=12)
def curve_table(mode,device):
    if mode=="weighted":
        numbers=json.loads(Path(__file__).with_name("aitk_stock_velocity_weights.json").read_text(encoding="utf8"))["velocity_weights"]
        if len(numbers)!=1000:
            raise ValueError("Pinned MOSS velocity-weight table must contain 1000 weights")
        return torch.tensor(numbers,dtype=torch.float32,device=device)
    # Stock's table coordinate is a schedule index, not a normalized sigma.
    index=(torch.arange(1000,dtype=torch.float32)-500)/1000
    bell=torch.exp(-2*index.square())
    bell=bell-bell.min()
    bell=bell*(1000/bell.sum())
    if mode=="half_bell":
        bell[500:]=bell[500]
    elif mode!="full_bell":
        raise ValueError(f"Unknown stock weighting curve: {mode}")
    return bell.to(device)


def make_weighting(mode):
    def apply(sigma,weight):
        index=(1000-torch.round(sigma.float()*1000).long()).clamp(0,999)
        return weight.float()*curve_table(mode,sigma.device).index_select(0,index)
    return apply


for mode in CURVES:
    WEIGHTINGS.add(f"aitk_stock_{mode}", lambda mode=mode:make_weighting(mode))
