"""Explicit opt-in Kohaku features carried by the AI Toolkit compatibility skin.

Some options are exposed in the graphical form; other values are available in advanced configuration.
Kohaku's own validation must run after merging these options.
"""
from aitk_bridge import UnsupportedSettings

FEATURES = frozenset('''
POSITIVE_CONTRAST_ENABLED POSITIVE_CONTRAST POSITIVE_CONTRAST_BLEND POSITIVE_CONTRAST_SCHEDULE
POSITIVE_CONTRAST_BLEND_LEFT POSITIVE_CONTRAST_BLEND_RIGHT
SDA_ENABLED SDA_ANCHOR_WEIGHT SDA_DIVERSITY_WEIGHT SDA_HUBER_DELTA SDA_POOL_KERNEL SDA_SKIP_THRESHOLD
BLANK_PRESERVE_WEIGHT TEACHER TEACHER_PRECISION TEACHER_STREAM
FIXED_IMAGE_NOISE STATIC_NOISE_FILE STATIC_NOISE_FIT
MASKED_TRAINING MASK_FLOOR MASK_PRIOR_WEIGHT ELEMENT_BOOST ELEMENT_BOOST_AREA
ELEMENT_BOOST_WEIGHT ELEMENT_BOOST_STEPS_PER_EPOCH ELEMENT_BOOST_DETECTOR_PYTHON
DOP_ENABLED DOP_TRIGGER DOP_CLASS DOP_WEIGHT DOP_EVERY
CLEAN_END_SHARE CLEAN_END_STEPS_PER_EPOCH
RESOLUTION_SCHEDULE CAPTION_PRIORITY_SCHEDULE CAPTION_PRIORITY_TRIGGER
KANDINSKY_UPSCALE KANDINSKY_MODEL KANDINSKY_REVISION KANDINSKY_CREATIVITY KANDINSKY_PYTHON KANDINSKY_WEIGHTS
PLATO_KEY PLATO_CONFIG TEXT_ENCODER TEXT_ENCODE VAE VAE_ENCODE
QWEN_TEXT_ALGO QWEN_TEXT_RANK QWEN_TEXT_ALPHA EDIT_TRAINING EDIT_SAMPLE_IMAGES
STREAM STREAM_RESIDENT PINNED BASE_PRECISION FP16_FIX NUM_WORKERS DATA_SCAN_WORKERS TUNE
SAMPLE_AT_START METRICS_LEVEL
'''.split())


def merge(settings, options):
    if not isinstance(options, dict):
        raise UnsupportedSettings('Kohaku options must be an object')
    unknown = set(options) - FEATURES
    if unknown:
        raise UnsupportedSettings('Unmapped Kohaku options: ' + ', '.join(sorted(unknown)))
    conflicts = set(settings) & set(options)
    if conflicts:
        raise UnsupportedSettings('Kohaku options conflict with UI settings: ' + ', '.join(sorted(conflicts)))
    return {**settings, **options}
