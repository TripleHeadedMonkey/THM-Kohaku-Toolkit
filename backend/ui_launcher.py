"""One isolated UI job. Incomplete skin translations fail before model loading."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from aitk_bridge import inspect_job
from aitk_job_store import JobStore, StopCheckpointFailed
from core.runner import RequestedStop, resume_settings
from core.checkpoints import checkpoint_step, is_complete, latest_complete, require_ema_state


def launch(db_path, job_id, engine_factory=None, inspector=inspect_job):
    store = JobStore(db_path, job_id)
    try:
        with closing(sqlite3.connect(db_path, timeout=10)) as conn:
            row = conn.execute('SELECT job_config, gpu_ids, status, step FROM Job WHERE id=?', (job_id,)).fetchone()
        if row is None:
            raise ValueError('Job no longer exists')
        config, gpu, status, step = row
        if status != 'running':
            raise ValueError('Job has not been claimed by the queue')
        if not isinstance(gpu, str) or not gpu.isdecimal():
            raise ValueError('Only one GPU can currently be selected')
        payload = json.loads(config)
        plan = inspector(payload)
        if not plan.get('ready') or plan.get('errors'):
            raise ValueError('Job mapping is incomplete: ' + '; '.join(plan.get('errors') or [plan.get('note', 'unsupported configuration')]))
        settings = dict(plan['draft'])
        settings['DEVICES'] = [int(gpu)]
        if step:
            output, name = settings.get('OUTPUT_DIR'), settings.get('RUN_NAME')
            if not isinstance(output, str) or not isinstance(name, str) or not output or not name:
                raise ValueError('Resume requires an explicit output directory and run name')
            settings = resume_settings(settings, Path(output) / name)
        if engine_factory is None:
            from engines.kohaku import KohakuMossEngine
            engine_factory = KohakuMossEngine
        store.update(info='Preparing Kohaku model and encoders')
        request = {'settings': settings, 'compat': plan.get('compat', {})}
        meta = payload.get('meta')
        if isinstance(meta, dict) and 'thm_approved_model_downloads' in meta:
            request['approved_model_downloads'] = meta['thm_approved_model_downloads']
        engine_factory(store).execute(request)
        store.update(status='completed', info='Training completed', speed='')
    except StopCheckpointFailed as exc:
        output, name = settings.get('OUTPUT_DIR'), settings.get('RUN_NAME')
        prior = latest_complete(Path(output)/name) if output and name else None
        if prior is not None:
            try:
                require_ema_state(prior,settings)
            except ValueError:
                prior=None
        step=checkpoint_step(prior) if prior is not None else 0
        remaining=f' Last complete checkpoint: step {step}.' if step else ' No complete checkpoint is available.'
        store.update(step=step,status='error',info=f'{exc}.{remaining}',speed='')
        return False
    except RequestedStop as exc:
        if exc.checkpoint is None and not step and plan.get('compat', {}).get('scheduled_updates'):
            store.update(step=0, status='stopped', info='Stopped before scheduled training started', speed='')
            return True
        if exc.checkpoint is None and plan.get('compat', {}).get('arc_xpu_full'):
            store.update(step=0, status='stopped', info='Intel Full Model stopped; no new checkpoint was saved', speed='')
            return True
        if exc.checkpoint is None or not is_complete(exc.checkpoint):
            store.update(status='error', info='Could not save a complete resume checkpoint', speed='')
            return False
        try:
            require_ema_state(exc.checkpoint, settings)
        except ValueError as missing:
            store.update(status='error',info=str(missing),speed='')
            return False
        _, requeue = store.flags()
        store.finish_stopped(requeue)
        return True
    except SystemExit as exc:
        store.update(status='error', info=f'Kohaku exited: {exc}', speed='')
        return False
    except Exception as exc:
        store.update(status='error', info=f'{type(exc).__name__}: {exc}', speed='')
        return False
    return True


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: ui_launcher.py DB_PATH JOB_ID')
    raise SystemExit(0 if launch(sys.argv[1], sys.argv[2]) else 1)
