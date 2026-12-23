"""Wrap Kohaku's natural-language caption template without changing source captions."""
from kohakumoss_data.caption.template import NaturalTemplate

def build_caption(prefix="",suffix=""):
    template=NaturalTemplate()
    class PrefixedCaption:
        def render(self,row,rng):
            return prefix+template.render(row,rng)+suffix
        def estimate_chars(self,catalog):
            return template.estimate_chars(catalog)+len(prefix)+len(suffix)
    return PrefixedCaption()
