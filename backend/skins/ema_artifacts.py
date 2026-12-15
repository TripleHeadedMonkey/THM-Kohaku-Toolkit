"""Use the averaged adapter for artifacts, and keep the live weights for training."""
from contextlib import contextmanager

import torch
from kohakumoss_common.log import get_logger


@contextmanager
def averaged_parameters(built, ema):
    if len(ema.tags)!=1:
        raise ValueError('AI Toolkit artifact EMA needs exactly one average')
    shadow=ema.averaged(ema.tags[0])
    params=dict(built.trainable.named_trainable())
    if set(params)!=set(shadow) or any(params[n].shape!=shadow[n].shape for n in params):
        raise ValueError('EMA keys or shapes differ from the live adapter parameters')
    with torch.no_grad():
        saved={n:p.detach().clone() for n,p in params.items()}
    try:
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(shadow[n])
        built.engines.after_restore()
        yield
    finally:
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(saved[n])
        built.engines.after_restore()


@torch.no_grad()
def update_with_feedback(ema, feedback_rate, param_multiplier):
    """Use the pre-update shadow gap for both EMA and live-parameter feedback."""
    ema.before_read()
    decay=ema.decays[0]
    for p,shadow in zip(ema.params,ema.buffers[ema.tags[0]],strict=True):
        gap=shadow-p
        shadow.sub_(gap*(1.0-decay))
        if feedback_rate:
            p.add_(gap*feedback_rate)
        if param_multiplier!=1.:
            p.mul_(param_multiplier)


def install_feedback(state, feedback):
    from kohakumoss.training.ema.averagers import ConstantEMA
    if not isinstance(state,ConstantEMA) or len(state.tags)!=1:
        raise ValueError('Native AI Toolkit EMA feedback needs one constant local average')
    shadows=state.buffers[state.tags[0]]
    if any(p.dtype!=torch.float32 or p.device!=s.device for p,s in zip(state.params,shadows,strict=True)):
        raise ValueError('Native AI Toolkit EMA feedback needs same-device FP32 live adapter parameters')
    def update(_step):
        return update_with_feedback(state,feedback['feedback_rate'],feedback['param_multiplier'])
    state.update=update


@contextmanager
def ema_artifacts(entry, enabled, feedback=None):
    if not enabled:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid
    old_ema, old_export, old_callbacks=entry.build_ema_for,entry.export_into,entry.build_callbacks
    current=None

    def build_ema(k,built,*args,**kwargs):
        nonlocal current
        state=old_ema(k,built,*args,**kwargs)
        if feedback:
            install_feedback(state,feedback)
        current=(built,state)
        return state

    def export(k,layout,built,parts,step,root,is_main):
        if not is_main:
            return old_export(k,layout,built,parts,step,root,is_main)
        if current is None or current[0] is not built:
            raise ValueError('No EMA state for the adapter export')
        with averaged_parameters(built,current[1]):
            get_logger(__name__).info(f'Exporting averaged adapter at step {step}; checkpoint keeps live weights')
            return old_export(k,layout,built,parts,step,root,is_main)

    def callbacks(*args,**kwargs):
        runner=old_callbacks(*args,**kwargs)
        for item in runner.ordered:
            if isinstance(item,SampleGrid):
                def wrap(original):
                    def preview(**options):
                        if current is None:
                            raise ValueError('No EMA state for the adapter preview')
                        with averaged_parameters(*current):
                            get_logger(__name__).info('Generating preview from averaged adapter')
                            return original(**options)
                    return preview
                item.pipeline=wrap(item.pipeline)
                item.settings={**item.settings,'ema_adapter':True}
                # Store the provenance without passing it to the inference API.
                wrapped=item.pipeline
                def pipeline(_wrapped=wrapped, ema_adapter=None, **options):
                    return _wrapped(**options)
                item.pipeline=pipeline
        return runner

    entry.build_ema_for,entry.export_into,entry.build_callbacks=build_ema,export,callbacks
    try:
        yield
    finally:
        entry.build_ema_for,entry.export_into,entry.build_callbacks=old_ema,old_export,old_callbacks
