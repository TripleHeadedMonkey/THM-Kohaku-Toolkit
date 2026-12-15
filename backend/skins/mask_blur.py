"""Opt-in AI Toolkit mask degradation before native geometry transforms."""
from random import random

from PIL import ImageFilter


def blur_mask(image):
    # Radius follows AI Toolkit: source-image pixels, discrete, strictly below 0.5%.
    radius = int(min(image.size) * random() * 0.005)
    return image.filter(ImageFilter.GaussianBlur(radius)) if radius else image
