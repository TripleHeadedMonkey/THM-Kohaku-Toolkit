from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

from core.contracts import JobRequest
from core.jobs import JobStore
from core.registry import Registry
from core.service import JobService
from skins.native import NativeSkin


def main():
    registry = Registry('engine')
    registry.register('x', object())
    try: registry.register('x', object()); raise AssertionError('duplicate accepted')
    except ValueError: pass
    try: JobRequest.from_dict({'name':'x','engine':'e','settings':{},'unknown':True}); raise AssertionError('unknown accepted')
    except ValueError: pass
    with tempfile.TemporaryDirectory() as td:
        store = JobStore(Path(td)/'jobs.sqlite')
        service = JobService(store)
        class FakeEngine:
            id = 'fake'
            def validate(self, settings):
                return {'ok': bool(settings.get('allowed')), 'errors':['invalid']}
        service.register_engine(FakeEngine())
        service.register_skin(NativeSkin())
        assert not service.create_draft('native', {'name':'bad','engine':'fake','settings':{}})['ok']
        created = service.create_draft('native', {'name':'demo','engine':'fake','settings':{'allowed':True}})
        ident = created['id']
        assert store.get(ident)['status'] == 'draft'
        store.enqueue(ident)
        with ThreadPoolExecutor(max_workers=2) as pool:
            claims = list(pool.map(store.claim_next, ['w1','w2']))
        assert claims.count(ident) == 1 and claims.count(None) == 1
        owner = store.get(ident)['owner']
        try: store.finish(ident,'wrong','complete'); raise AssertionError('wrong owner accepted')
        except ValueError: pass
        store.request_stop(ident)
        assert store.get(ident)['status'] == 'stopping'
        store.finish(ident,owner,'stopped')
        assert store.get(ident)['status'] == 'stopped'
    print('versioned contract, plugins, validation and atomic job lifecycle passed')

if __name__ == '__main__': main()
