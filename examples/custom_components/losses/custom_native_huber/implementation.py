"""Reuse Kohaku's native Huber loss implementation."""
from kohakumoss.diffusion.objective.loss import HuberLoss

def build_loss(token_mse, masked, delta=0.5):
    return HuberLoss(token_mse=token_mse, masked=masked, delta=delta)
