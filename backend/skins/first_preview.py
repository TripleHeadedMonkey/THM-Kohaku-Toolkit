"""An extra AI Toolkit first_sample preset, separate from normal previews."""
from contextlib import contextmanager
from copy import copy
from functools import partial
from uuid import uuid4

from skins.preview_options import render_preview_options


def translate_first_preview(raw, trigger, official_edit=False):
    # Share the established validator and legacy row handling, but don't let
    # this independent preset change the cadence of normal previews.
    from skins.aitk_outputs import preview, preview_format, preview_options, official_preview_inputs
    from skins.aitk_errors import UnsupportedSettings

    references=vision=None
    if official_edit:
        raw,references,vision=official_preview_inputs(raw,include_vision=True)
        if not references or any(not group for group in references):
            raise UnsupportedSettings('Each official edit first sample needs at least one reference')
    mapped=preview(raw)
    prompts=mapped['SAMPLE_PROMPTS']
    if not prompts or len(prompts)>16:
        raise UnsupportedSettings('The first sample needs 1 to 16 prompts')
    return {
        'settings': {
            'prompts': [x.replace('[name]',trigger).replace('[trigger]',trigger) if trigger else x for x in prompts],
            'negative_prompts': [mapped['SAMPLE_NEGATIVE']]*len(prompts),
            'seeds': mapped['SAMPLE_SEEDS'], 'sizes': mapped['SAMPLE_SIZE'],
            'steps': mapped['SAMPLE_STEPS'], 'cfg': mapped['SAMPLE_CFG'],
            **({'official_edit_references':references} if references else {}),
            **({'official_edit_vision_references':vision} if vision else {}),
        },
        'options': preview_options(raw),
        'format':preview_format(raw),
    }


def render_startup_sample(sample,state):
    step_folder=sample.root/f'step_{state.step:08d}'
    if not step_folder.is_dir():
        return sample.on_step_end(state,None)
    # Do not leave images from the previous prompt list in a rerendered step.
    # Archive only this preset's prior step, not the normal preview at the same step.
    archive=sample.root/'history'/f'{step_folder.name}_{uuid4().hex}'
    archive.parent.mkdir(parents=True,exist_ok=True)
    step_folder.rename(archive)
    try:
        sample.on_step_end(state,None)
        # Native SampleGrid logs local write errors; also catch a swallowed write failure.
        expected=len(sample.settings['prompts'])
        if (not (step_folder/'settings.json').is_file()
                or not all((step_folder/f'{i:03d}.{getattr(sample,"preview_format","png")}').is_file() for i in range(expected))):
            raise OSError('First-sample rerender did not write its complete image set')
    except Exception:
        if step_folder.exists():
            step_folder.rename(archive.parent/f'failed_{uuid4().hex}')
        archive.rename(step_folder)
        raise


def first_preview_callback(runner, sample, preset, adapter):
    extra=copy(sample)
    extra.root=sample.root/'first_sample'
    extra.preview_format=preset.get('format','png')
    # Normal prompts may have build-time cached embeddings; never reuse them
    # for this preset. Keep general sampler knobs and the EMA pipeline wrapper.
    extra.settings={
        **{k:v for k,v in sample.settings.items() if k not in ('prompt_embeds','negative_embeds','preview_overrides',
                                                       'official_edit_references','official_edit_vision_references')},
        **preset['settings'],
    }
    options=preset['options']
    if options:
        if not callable(getattr(adapter,'set_multiplier',None)):
            raise ValueError('First-sample overrides require a scalable transformer adapter')
        extra.settings['preview_overrides']=options
        extra.pipeline=partial(render_preview_options,extra.pipeline,adapter,options)
    start=runner.start
    def start_with_extra(state):
        # AITK runs this extra preset before the normal startup preview at
        # step zero, and again when restarted from step one.
        if 0 <= state.step <= 1:
            render_startup_sample(extra,state)
        return start(state)
    runner.start=start_with_extra
    return extra


@contextmanager
def first_preview(entry,preset):
    if not preset:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid

    original=entry.build_callbacks
    def build(*args,**kwargs):
        ctx=args[0] if args else kwargs['ctx']
        runner=original(*args,**kwargs)
        sample=next((item for item in runner.ordered if isinstance(item,SampleGrid)),None)
        if sample is None:
            raise ValueError('The first sample requires the normal Kohaku preview callback')
        first_preview_callback(runner,sample,preset,ctx.built.trainable)
        return runner

    entry.build_callbacks=build
    try:
        yield
    finally:
        entry.build_callbacks=original
