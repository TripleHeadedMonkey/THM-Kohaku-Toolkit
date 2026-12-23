"""Delegate to Kohaku's original uniform timestep sampler."""
from kohakumoss.diffusion.timestep.simple import UniformTimestep

def validate_options(low=0.05, high=0.95, shift=1.0):
    if low >= high:
        raise ValueError("Minimum sigma must be below maximum sigma")

def build_sampler(low=0.05, high=0.95, shift=1.0):
    validate_options(low,high,shift)
    return UniformTimestep(low=low, high=high, shift=shift)
