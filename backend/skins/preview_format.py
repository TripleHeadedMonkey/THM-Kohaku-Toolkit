"""Configure only the preview writer, not model inference."""
from contextlib import contextmanager

@contextmanager
def preview_encoding(entry,extension):
    if not extension:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid
    old=entry.build_callbacks
    def build(*args,**kwargs):
        runner=old(*args,**kwargs)
        for item in runner.ordered:
            if isinstance(item,SampleGrid):
                item.preview_format=extension
        return runner
    entry.build_callbacks=build
    try:
        yield
    finally:
        entry.build_callbacks=old
