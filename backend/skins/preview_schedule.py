"""Delay periodic previews without changing baseline, cadence or checkpoints."""
from contextlib import contextmanager


def minimum_periodic_step(callback, lower_bound):
    def preview(state, out):
        # The native runner and the forced-on-resume skin send None for a baseline.
        if out is None or state.step >= lower_bound:
            return callback(state,out)
        return None
    return preview


@contextmanager
def delayed_periodic_preview(entry, lower_bound):
    if not lower_bound:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid
    original = entry.build_callbacks

    def build(*args, **kwargs):
        runner = original(*args, **kwargs)
        for callback in runner.ordered:
            if isinstance(callback, SampleGrid):
                callback.on_step_end=minimum_periodic_step(callback.on_step_end,lower_bound)
        return runner

    entry.build_callbacks = build
    try:
        yield
    finally:
        entry.build_callbacks = original
