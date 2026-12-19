"""Isolated adapter for AI Toolkit's SQLite Job state (not connected to UI yet)."""
import sqlite3
import time
from contextlib import closing
from core.checkpoints import checkpoint_step


class JobStore:
    def __init__(self, path, job_id):
        self.path, self.job_id = str(path), str(job_id)

    def flags(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            row = conn.execute('SELECT stop, return_to_queue FROM Job WHERE id = ?', (self.job_id,)).fetchone()
        if row is None:
            raise KeyError('AI Toolkit job no longer exists')
        return bool(row[0]), bool(row[1])

    def update(self, *, step=None, status=None, info=None, speed=None):
        values = {'step':step, 'status':status, 'info':info, 'speed_string':speed}
        present = {k:v for k,v in values.items() if v is not None}
        if not present:
            return
        # The column names come exclusively from the fixed whitelist above.
        assignments = ', '.join(name + ' = ?' for name in present)
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            cursor = conn.execute('UPDATE Job SET ' + assignments + ' WHERE id = ?',
                                  (*present.values(), self.job_id))
            if cursor.rowcount != 1:
                raise KeyError('AI Toolkit job no longer exists')
            conn.commit()

    def finish_stopped(self, requeue):
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            cursor = conn.execute("UPDATE Job SET status=?, stop=0, return_to_queue=0, info=?, speed_string='' WHERE id=?",
                                  ('queued' if requeue else 'stopped',
                                   'Saved for resume' if not requeue else 'Saved and returned to queue', self.job_id))
            if cursor.rowcount != 1:
                raise KeyError('AI Toolkit job no longer exists')
            conn.commit()


class ProgressCallback:
    every = 1
    def __init__(self, store, stop):
        self.store, self.stop = store, stop
        self.last_time, self.last_step = time.monotonic(), None

    def on_step_end(self, state, out):
        now = time.monotonic()
        elapsed = max(now-self.last_time, 1e-9)
        speed = '' if self.last_step is None else f'{(state.step-self.last_step)/elapsed:.2f} iter/sec'
        self.store.update(step=state.step, info='Training', speed=speed)
        self.last_time, self.last_step = now, state.step
        should_stop, should_queue = self.store.flags()
        if should_stop or should_queue:
            # Caller is responsible for checkpoint-aware shutdown and final status.
            self.stop(requeue=should_queue)
        return False


class JobStopped(Exception):
    def __init__(self, requeue=False, checkpoint=None):
        super().__init__('Job returned to queue' if requeue else 'Job stopped')
        self.requeue = requeue
        self.checkpoint = checkpoint


class StopCheckpointFailed(RuntimeError):
    "Checkpoint failed at a user-requested stop; do not auto-requeue."


class CheckpointingProgress:
    """Kohaku callback: save a resumable checkpoint before honoring a stop flag.

    The wrapper that catches
    JobStopped must set the final UI status only after Kohaku has finished cleanup.
    """
    every = 1

    def __init__(self, store, checkpoints, parts, resumable=True):
        self.resumable = resumable
        self.store, self.checkpoints, self.parts = store, checkpoints, parts
        self.last_time, self.last_step = time.monotonic(), None

    def on_step_end(self, state, out):
        now = time.monotonic()
        elapsed = max(now - self.last_time, 1e-9)
        speed = '' if self.last_step is None else f'{(state.step-self.last_step)/elapsed:.2f} iter/sec'
        self.store.update(step=state.step, info='Training', speed=speed)
        self.last_time, self.last_step = now, state.step
        stop, requeue = self.store.flags()
        if stop or requeue:
            if not self.resumable:
                raise JobStopped()
            try:
                path = self.checkpoints.save(state.step, self.parts(state))
            except (OSError, RuntimeError) as error:
                raise StopCheckpointFailed(f'Could not save step {state.step}: {error}') from error
            if path is None or checkpoint_step(path) != state.step:
                raise StopCheckpointFailed(f'Could not save a complete checkpoint for step {state.step}')
            raise JobStopped(requeue=requeue, checkpoint=path)
        return False
