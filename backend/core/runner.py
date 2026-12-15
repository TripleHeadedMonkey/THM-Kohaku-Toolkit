"""Worker lifecycle around a registered engine; this module does not start a worker."""
from core.checkpoints import latest_complete, is_complete, require_ema_state


class RequestedStop(Exception):
    """An engine has safely saved a resumable checkpoint and stopped."""
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint


class Worker:
    def __init__(self, store, engines, owner):
        if not owner:
            raise ValueError('Worker owner is required')
        self.store, self.engines, self.owner = store, engines, owner

    def run_one(self):
        ident = self.store.claim_next(self.owner)
        if ident is None:
            return None
        try:
            job = self.store.get(ident)
            request = job['request']
            engine = self.engines.get(request['engine'])
            result = engine.execute(request)
            if result is not None:
                raise ValueError('Engine returned an unsupported completion result')
            self.store.finish(ident, self.owner, 'complete')
        except RequestedStop as exc:
            if exc.checkpoint is None or not is_complete(exc.checkpoint):
                self.store.finish(ident, self.owner, 'failed', 'Stop did not produce a complete checkpoint')
            else:
                self.store.finish(ident, self.owner, 'stopped')
        except Exception as exc:
            self.store.finish(ident, self.owner, 'failed', f'{type(exc).__name__}: {exc}')
        return ident


def resume_settings(settings, output_dir):
    checkpoint = latest_complete(output_dir)
    if checkpoint is None:
        raise ValueError('No complete single-GPU checkpoint is available to resume')
    if settings.get('RESUME') not in (None, '', 'latest'):
        raise ValueError('Explicit resume path conflicts with automatic resume')
    require_ema_state(checkpoint,settings)
    return {**settings, 'RESUME': str(checkpoint)}
