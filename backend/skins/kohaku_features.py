"""Explicit opt-in Kohaku features carried by the AI Toolkit compatibility skin.

Some options are exposed in the graphical form; other values are available in advanced configuration.
Kohaku's own validation must run after merging these options.
"""
from skins.aitk_errors import UnsupportedSettings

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
GROUPED_CAPTION_VIEWS ALLOW_GROUPED_CAPTION_REASSIGN
KANDINSKY_UPSCALE KANDINSKY_MODEL KANDINSKY_REVISION KANDINSKY_CREATIVITY KANDINSKY_PYTHON KANDINSKY_WEIGHTS
PLATO_KEY PLATO_CONFIG TEXT_ENCODER TEXT_ENCODE VAE VAE_ENCODE
QWEN_TEXT_ALGO QWEN_TEXT_RANK QWEN_TEXT_ALPHA EDIT_TRAINING EDIT_SAMPLE_IMAGES
STREAM STREAM_RESIDENT PINNED BASE_PRECISION FP16_FIX NUM_WORKERS DATA_SCAN_WORKERS TUNE
SAMPLE_AT_START METRICS_LEVEL
'''.split())


# These options belong to the Toolkit integration, not native trainer knobs.
BRIDGE_OPTIONS = frozenset({
    'ELEMENT_BOOST_MODEL_ROOT', 'STRICT_RESUME_RECIPE', 'RESUME_LR_OVERRIDE',
    'RESUME_CONTROL_CHANGES', 'LOW_VRAM_FULL', 'TRAIN_ATTENTION_BACKEND',
    'ALLOW_RESUME_ATTENTION_CHANGE', 'ARC_XPU_FULL_PROBE', 'ARC_XPU_FULL',
    'ARC_XPU_EDIT',
})
# Native options can exist without having passed queue integration tests.
UNVERIFIED_QUEUE_OPTIONS = frozenset({'PINNED', 'VAE_ENCODE'})
VERIFIED_QUEUE_OPTIONS = (FEATURES - UNVERIFIED_QUEUE_OPTIONS) | BRIDGE_OPTIONS


def merge(settings, options):
    if not isinstance(options, dict):
        raise UnsupportedSettings('Kohaku options must be an object')
    unknown = set(options) - FEATURES
    if unknown:
        raise UnsupportedSettings('Unmapped Kohaku options: ' + ', '.join(sorted(unknown)))
    conflicts = set(settings) & set(options)
    if conflicts:
        raise UnsupportedSettings('Kohaku options conflict with UI settings: ' + ', '.join(sorted(conflicts)))
    return grouped_options({**settings, **options})


def grouped_options(config):
    grouped = config.get('GROUPED_CAPTION_VIEWS')
    allow = config.get('ALLOW_GROUPED_CAPTION_REASSIGN', False)
    if type(allow) is not bool or (allow and not grouped):
        raise UnsupportedSettings('Caption reassignment requires enabled multi-resolution captions')
    if grouped is None:
        return config
    if not isinstance(grouped, dict) or set(grouped) != {'enabled', 'views'} or grouped['enabled'] is not True:
        raise UnsupportedSettings('Expected an enabled multi-resolution caption plan')
    views = grouped['views']
    if not isinstance(views, list) or len(views) != 3:
        raise UnsupportedSettings('Choose exactly three resolution and caption pairs')
    sizes = []
    for row in views:
        if (not isinstance(row, dict) or set(row) != {'resolution', 'caption'}
                or type(row['resolution']) is not int or row['resolution'] <= 0
                or row['resolution'] % config.get('SIZE_STEP', 16)
                or row['caption'] not in ('original', 'condensed', 'tags')):
            raise UnsupportedSettings('Each view needs an aligned resolution and one caption variant')
        sizes.append(row['resolution'])
    if not sizes[0] < sizes[1] < sizes[2] or sizes[2] ** 2 != config.get('TARGET_AREA'):
        raise UnsupportedSettings('High resolution must be the job target; the other two must be distinct and lower')
    sources = config.get('DATASETS', [])
    if (not sources or any(row.get('source') != 'folder' for row in sources)
            or config.get('PLANNER_KWARGS')
            or any(config.get(key) for key in ('DOP_ENABLED', 'CAPTION_PRIORITY_SCHEDULE', 'RESOLUTION_SCHEDULE',
                     'EDIT_TRAINING', 'MASKED_TRAINING', 'SDA_ENABLED', 'POSITIVE_CONTRAST_ENABLED',
                     'KANDINSKY_UPSCALE', 'TRAIN_QWEN_TEXT'))):
        raise UnsupportedSettings('Grouped captions need ordinary Base training on structured folder captions without other resolution or caption modes')
    return {**config, 'RESOLUTION_MODE': 'square_crop', 'BATCHING': 'count',
            'BATCH_SIZE': 1, 'GRAD_ACC': 3, 'DATA_BALANCE': False,
            'NUM_WORKERS': 0, 'TEXT_DROP': 0.0, 'CAPTION_VARIANTS': 1,
            'TEXT_CACHE': 'off', 'LATENT_CACHE': 'off', 'CAPTION': {'template':'nl'},
            'DATASETS': [{**row, 'txt_as': 'nl', 'caption': {'template': 'nl'}} for row in sources]}
