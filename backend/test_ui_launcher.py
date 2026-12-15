import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from ui_launcher import launch
from core.runner import RequestedStop


def main():
    with TemporaryDirectory() as td:
        db = Path(td)/'ui.sqlite'
        with closing(sqlite3.connect(db)) as c:
            c.execute('CREATE TABLE Job (id TEXT PRIMARY KEY, job_config TEXT, gpu_ids TEXT, status TEXT, stop INTEGER, return_to_queue INTEGER, step INTEGER, info TEXT, speed_string TEXT)')
            c.execute('INSERT INTO Job VALUES (?,?,?,?,?,?,?,?,?)', ('a', json.dumps({}), '0', 'running', 0, 0, 0, '', ''))
            c.commit()
        calls = []
        class FakeEngine:
            def __init__(self, store): self.store = store
            def execute(self, request): calls.append(request)
        assert not launch(db, 'a', FakeEngine)
        assert not calls
        with closing(sqlite3.connect(db)) as c:
            assert c.execute('SELECT status FROM Job').fetchone()[0] == 'error'
            c.execute("UPDATE Job SET status='running'")
            c.commit()
        inspector = lambda _: {'ready':True, 'errors':[], 'draft':{'STEPS':2}}
        assert launch(db, 'a', FakeEngine, inspector)
        assert calls[0]['settings'] == {'STEPS':2, 'DEVICES':[0]}
        with closing(sqlite3.connect(db)) as c:
            assert c.execute('SELECT status FROM Job').fetchone()[0] == 'completed'
            c.execute("UPDATE Job SET status='running', step=5, return_to_queue=1")
            c.commit()
        checkpoint = Path(td)/'run'/'checkpoints'/'step_00000005'
        checkpoint.mkdir(parents=True)
        (checkpoint/'state.json').write_text('{"step":5}', encoding='utf-8')
        for name in ('trainable.safetensors', 'optim.pt', 'rng.0.pt'):
            (checkpoint/name).write_bytes(b'simulated payload')
        class StopEngine:
            def __init__(self, store): pass
            def execute(self, request):
                assert request['settings']['RESUME'] == str(checkpoint)
                raise RequestedStop(checkpoint)
        inspector = lambda _: {'ready':True, 'errors':[], 'draft':{'OUTPUT_DIR':td, 'RUN_NAME':'run'}}
        assert launch(db, 'a', StopEngine, inspector)
        with closing(sqlite3.connect(db)) as c:
            assert c.execute('SELECT status,stop,return_to_queue FROM Job').fetchone() == ('queued',0,0)
    print('UI launcher fails closed and routes a simulated claimed job to its engine')


if __name__ == '__main__': main()
