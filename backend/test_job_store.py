import sqlite3
from contextlib import closing
import tempfile
from pathlib import Path
from types import SimpleNamespace
from aitk_job_store import JobStore, ProgressCallback, CheckpointingProgress, JobStopped, StopCheckpointFailed

def main():
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'test.sqlite'
        with closing(sqlite3.connect(path)) as c:
            c.execute('CREATE TABLE Job (id TEXT PRIMARY KEY, stop INTEGER, return_to_queue INTEGER, step INTEGER, status TEXT, info TEXT, speed_string TEXT)')
            c.execute("INSERT INTO Job VALUES ('a',0,0,0,'running','','')")
            c.commit()
        store=JobStore(path,'a'); signals=[]
        callback=ProgressCallback(store,lambda **kw:signals.append(kw))
        callback.on_step_end(SimpleNamespace(step=1),None)
        with closing(sqlite3.connect(path)) as c:
            assert c.execute("SELECT step,info FROM Job WHERE id='a'").fetchone()==(1,'Training')
            c.execute("UPDATE Job SET return_to_queue=1 WHERE id='a'")
            c.commit()
        fresh=ProgressCallback(store,lambda **kw:None)
        with closing(sqlite3.connect(path)) as c:
            c.execute("UPDATE Job SET return_to_queue=0 WHERE id='a'")
            c.commit()
        fresh.on_step_end(SimpleNamespace(step=500),None)
        with closing(sqlite3.connect(path)) as c:
            assert c.execute("SELECT speed_string FROM Job WHERE id='a'").fetchone()[0] == ''
            c.execute("UPDATE Job SET return_to_queue=1 WHERE id='a'")
            c.commit()
        callback.on_step_end(SimpleNamespace(step=2),None)
        assert signals==[{'requeue':True}]
        saved=[]
        checkpoint_path=Path(td)/'step_00000003'
        checkpoint_path.mkdir()
        (checkpoint_path/'state.json').write_text('{"step":3}', encoding='utf-8')
        for name in ('trainable.safetensors', 'optim.pt', 'rng.0.pt'):
            (checkpoint_path/name).write_bytes(b'simulated payload')
        def save(step, payload):
            saved.append((step,payload))
            return checkpoint_path
        checkpoint=SimpleNamespace(save=save)
        guarded=CheckpointingProgress(store,checkpoint,lambda state:{'step':state.step})
        try:
            guarded.on_step_end(SimpleNamespace(step=3),None)
            raise AssertionError('queue request was ignored')
        except JobStopped as event:
            assert event.requeue and saved==[(3,{'step':3})]
        def fail_save(step,payload):
            raise OSError('simulated disk failure')
        failing=CheckpointingProgress(store,SimpleNamespace(save=fail_save),lambda state:{})
        try:
            failing.on_step_end(SimpleNamespace(step=4),None)
            raise AssertionError('checkpoint failure was ignored')
        except StopCheckpointFailed as event:
            assert isinstance(event.__cause__, OSError) and 'simulated disk failure' in str(event)
            with closing(sqlite3.connect(path)) as c:
                assert c.execute("SELECT status FROM Job WHERE id='a'").fetchone()[0]=='running'
        for result in (None, Path(td)/'missing'):
            failing=CheckpointingProgress(store,SimpleNamespace(save=lambda *_:result),lambda state:{})
            try:
                failing.on_step_end(SimpleNamespace(step=4),None)
                raise AssertionError('skipped checkpoint accepted')
            except RuntimeError: pass
        try:
            guarded.on_step_end(SimpleNamespace(step=4), None)
            raise AssertionError('stale checkpoint accepted for a later update')
        except RuntimeError:
            pass
        (checkpoint_path/'optim.pt').unlink()
        try:
            guarded.on_step_end(SimpleNamespace(step=3),None)
            raise AssertionError('incomplete checkpoint accepted')
        except RuntimeError: pass
        try: JobStore(path,'missing').update(step=1);raise AssertionError('missing job accepted')
        except KeyError: pass
    print('isolated UI status, progress and stop flag adapter passed')

if __name__=='__main__':main()
