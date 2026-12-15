"""Optional baseline preview when resuming an AI Toolkit-style job."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import uuid


@contextmanager
def preview_on_resume(entry, enabled):
    if not enabled:
        yield
        return
    from kohakumoss.training.callbacks.evaluate import SampleGrid
    original = entry.build_callbacks

    def build(*args, **kwargs):
        runner = original(*args, **kwargs)
        sample = next((item for item in runner.ordered if isinstance(item, SampleGrid)), None)
        start = runner.start

        def start_with_preview(state):
            start(state)
            if state.step <= 0 or sample is None:
                return
            existing = Path(sample.root) / f'step_{state.step:08d}'
            if existing.is_dir():
                archive = Path(sample.root) / 'resume_archive' / f'{existing.name}_{uuid.uuid4().hex}'
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(existing, archive)
            sample.on_step_end(state, None)

        runner.start = start_with_preview
        return runner

    entry.build_callbacks = build
    try:
        yield
    finally:
        entry.build_callbacks = original
