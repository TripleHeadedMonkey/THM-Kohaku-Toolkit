"""Literal AI Toolkit targeting filters constrained to Kohaku's adapted MOSS layers."""
import re
from kohakumoss.adapters.build.presets import resolve_preset


def _literal(word):
    if word.startswith('lora_unet.'):
        return '^'+re.escape(word[len('lora_unet.'):])
    if word.startswith('lora_unet$$'):
        return '^'+re.escape(word[len('lora_unet$$'):].replace('$$','.'))
    if word.startswith('lora_unet_'):
        rest=word[len('lora_unet_'):]
        # In the encoded name an underscore may be literal or a path separator.
        return '^'+''.join('[._]' if c=='_' else re.escape(c) for c in rest)
    if '$$' in word:
        return re.escape(word.replace('$$','.'))
    if '.' not in word and '_' in word:
        return ''.join('[._]' if c=='_' else re.escape(c) for c in word)
    return re.escape(word)


def target_filter_preset(include,exclude):
    base,norms=resolve_preset('attn-mlp','lora_unet')
    # Strip ^ only by moving it onto its original position in the lookahead.
    def matches(word):
        p=_literal(word)
        return p[1:] if p.startswith('^') else '.*'+p
    if include:
        positive='(?=(?:'+'|'.join(matches(v) for v in include)+'))'
        base['target_name']=[positive+'(?:'+p+')' for p in base['target_name']]
    if exclude:
        base['exclude_name']=[matches(v) for v in exclude]
    return base
