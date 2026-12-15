"""AI Toolkit-style per-dataset fallback, using Kohaku's caption registry."""
import numpy as np

from kohakumoss_data.caption.template import NaturalTemplate
from kohakumoss_data.registry import CAPTIONS


@CAPTIONS.register('aitk_default_caption')
class DefaultCaption(NaturalTemplate):
    """Use the configured text only when the image caption is empty."""

    def __init__(self, default: str = '', trigger: str = '', prepend_trigger: bool = True):
        super().__init__()
        self.default = default
        self.trigger = trigger
        self.prepend_trigger = prepend_trigger

    def render(self, row, rng):
        caption = row.caption_nl
        caption = caption if caption and caption.strip() else self.default
        caption = caption.replace('[name]', self.trigger).replace('[trigger]', self.trigger)
        if self.prepend_trigger and self.trigger.strip() and self.trigger not in caption:
            caption = self.trigger + ' ' + caption
        return caption

    def estimate_chars(self, catalog):
        return np.maximum(catalog.chars['nl_chars'], len(self.default)) + (len(self.trigger) + 1 if self.trigger else 0)
