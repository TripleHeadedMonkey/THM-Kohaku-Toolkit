"""Opt-in review gate for native local training launchers; never deletes checkpoints."""
class ReviewPause(Exception): pass

from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import json,time

@contextmanager
def approval_guard(entry, settings, out, review_path, *, pause_after=1200):
    """Keep every checkpoint until explicit manual deletion. Pause safely at a saved boundary."""
    original=entry.build_callbacks
    marker=Path(review_path)
    out=Path(out)
    if settings.get('KEEP_LAST') != 0 or settings.get('SAVE_EVERY',0) <= 0:
        raise ValueError('Checkpoint review requires periodic saves and disabled automatic pruning')
    class ReviewGuard:
        every=settings['SAVE_EVERY']
        def on_step_end(self,state,_out):
            step=state.step
            if not step or step % self.every: return
            parent=out/'checkpoints'
            def complete():
                return sorted(p for p in parent.glob('step_*') if p.is_dir() and not p.is_symlink() and not getattr(p,'is_junction',lambda:False)() and p.name[5:].isdigit() and all((p/f).is_file() and (p/f).stat().st_size>0 for f in ('state.json','optim.pt','rng.0.pt','trainable.safetensors')))
            fresh=parent/f'step_{step:08d}';done=complete()
            if fresh not in done: raise ReviewPause(f'Checkpoint {step} was not verified; saved predecessors remain.')
            if len(done)<2: return
            marker.write_text(json.dumps({'step':step,'review_candidates':[str(p) for p in done[:-1]],'newest':str(fresh),'final':step==settings['STEPS']},indent=2),encoding='utf-8')
            print('CHECKPOINT_REVIEW_REQUIRED',step,str(fresh),[p.name for p in done[:-1]],flush=True)
            if step==settings['STEPS']: return
            deadline=time.monotonic()+pause_after
            # No automatic prune or removal. Continue only after the approved old
            # checkpoint is removed externally; never let a third accumulate.
            while len(complete())>=2:
                if time.monotonic()>=deadline: raise ReviewPause(f'Waiting for your checkpoint review at step {step}.')
                time.sleep(10)
            if fresh not in complete(): raise ReviewPause('Newest checkpoint missing; not safe to continue.')
            marker.unlink(missing_ok=True)
            print('CHECKPOINT_REVIEW_CLEARED',step,flush=True)
    @wraps(original)
    def callbacks(*args,**kwargs):
        runner=original(*args,**kwargs);runner.ordered.append(ReviewGuard());return runner
    entry.build_callbacks=callbacks
    try:yield
    finally:entry.build_callbacks=original
