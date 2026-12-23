"""Compose native weighting functions."""
from kohakumoss.diffusion.objective.weighting import no_weighting, x0_weighting

def build_weighting(strength=0.5):
    def weighting(sigma, weight):
        return (1-strength)*no_weighting(sigma,weight) + strength*x0_weighting(sigma,weight)
    return weighting
