"""Group preview rows by sampler settings and adapter strength, preserving row order."""
from collections import defaultdict
from contextlib import contextmanager
from functools import partial


def render_preview_options(render,adapter,options,**settings):
    listed=settings.pop('preview_overrides',None)
    prompts=settings['prompts']
    if len(prompts)!=len(options) or (listed is not None and listed!=options):
        raise ValueError('Preview options must match the prompt rows')
    by_config=defaultdict(list)
    old_neg=list(settings.get('negative_prompts', ['']*len(prompts)))
    negative=[o.get('neg',old_neg[i]) for i,o in enumerate(options)]
    edit_images=settings.get('edit_sample_images') or None
    if edit_images is not None and len(edit_images) not in (1,len(prompts)):
        raise ValueError('Paired previews need one shared reference or one per prompt')
    official_refs={k:settings[k] for k in ('official_edit_references','official_edit_vision_references') if settings.get(k) is not None}
    if any(len(rows)!=len(prompts) for rows in official_refs.values()):
        raise ValueError('Official edit previews need reference slots for each prompt')
    for i,o in enumerate(options):
        by_config[(o.get('sample_steps',settings['steps']),
                   o.get('guidance_scale',settings['cfg']),o.get('network_multiplier',1.),tuple(o.get('sigmas',())))].append(i)
    result=[None]*len(options)
    previous=adapter.multiplier
    try:
        for (steps,cfg,strength,sigmas),indices in by_config.items():
            sub={**settings,'steps':steps,'cfg':cfg,'negative_prompts':[negative[i] for i in indices]}
            if sigmas:
                sub.update(steps=len(sigmas),sample_sigmas=list(sigmas))
            for key in ('prompts','seeds','prompt_embeds','negative_embeds','noise'):
                if settings.get(key) is not None:
                    sub[key]=[settings[key][i] for i in indices]
            if not isinstance(settings['sizes'][0],int):
                sub['sizes']=[settings['sizes'][i] for i in indices]
            if edit_images is not None and len(edit_images)>1:
                sub['edit_sample_images']=[edit_images[i] for i in indices]
            for key,rows in official_refs.items():
                sub[key]=[rows[i] for i in indices]
            if any(negative[i]!=old_neg[i] for i in indices):
                # A native cached negative embedding is valid only for the original text.
                sub.pop('negative_embeds',None)
            adapter.set_multiplier(strength)
            images=render(**sub)
            if len(images)!=len(indices):
                raise ValueError('Preview renderer returned the wrong number of images')
            for i,img in zip(indices,images,strict=True):
                result[i]=img
    finally:
        adapter.set_multiplier(previous)
    return result


@contextmanager
def individual_preview_options(entry,options):
    if not options:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid
    original=entry.build_callbacks
    def build(*args,**kwargs):
        ctx=args[0] if args else kwargs['ctx']
        runner=original(*args,**kwargs)
        adapter=ctx.built.trainable
        if not callable(getattr(adapter,'set_multiplier',None)):
            raise ValueError('Preview overrides need a scalable transformer adapter')
        for item in runner.ordered:
            if isinstance(item,SampleGrid):
                item.settings={**item.settings,'preview_overrides':options}
                item.pipeline=partial(render_preview_options,item.pipeline,adapter,options)
        return runner
    entry.build_callbacks=build
    try:
        yield
    finally:
        entry.build_callbacks=original
