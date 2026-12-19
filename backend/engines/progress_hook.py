"""Attach the UI callback to Kohaku's single-GPU callback builder.

The caller owns the process and must use this only around one isolated run.
This module does not start a trainer or access a GPU.
"""
from contextlib import contextmanager
from inspect import signature

from aitk_job_store import CheckpointingProgress


@contextmanager
def progress_hook(entry, store, resumable=True):
    original = entry.build_callbacks
    def build(*args, **kwargs):
        bound = signature(original).bind(*args, **kwargs)
        ctx = bound.arguments['ctx']
        if (ctx.rank != 0 or ctx.world != 1 or ctx.k.get('PARALLEL') != 'none'
                or ctx.k.get('ENCODE_DEVICES')):
            raise ValueError('UI progress and pause currently require a single-GPU Kohaku run')
        runner = original(*args, **kwargs)
        callback = CheckpointingProgress(store, bound.arguments['checkpoints'], bound.arguments['parts'], resumable=resumable)
        # Kohaku's runner keeps both lists; an every-step callback belongs to both.
        runner.ordered.append(callback)
        runner.always.append(callback)
        return runner
    entry.build_callbacks = build
    try:
        yield
    finally:
        entry.build_callbacks = original
