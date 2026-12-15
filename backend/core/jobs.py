"""Durable, trainer-neutral job states; this module does not launch jobs."""
import json
import sqlite3
import time
import uuid
from contextlib import closing

from .contracts import JobRequest


class JobStore:
    def __init__(self, path):
        self.path = str(path)
        with closing(self._connect()) as c:
            c.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, request TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, owner TEXT, step INTEGER NOT NULL DEFAULT 0, error TEXT)')
            c.commit()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def create(self, request):
        req = JobRequest.from_dict(request)
        ident, now = uuid.uuid4().hex, time.time()
        with closing(self._connect()) as c:
            c.execute('INSERT INTO jobs(id,request,status,created,updated) VALUES(?,?,?,?,?)',
                      (ident, json.dumps(req.to_dict(), allow_nan=False), 'draft', now, now))
            c.commit()
        return ident

    def get(self, ident):
        with closing(self._connect()) as c:
            c.row_factory = sqlite3.Row
            row = c.execute('SELECT * FROM jobs WHERE id=?', (ident,)).fetchone()
        if row is None:
            raise KeyError('Job not found')
        out = dict(row)
        out['request'] = json.loads(out['request'])
        return out

    def enqueue(self, ident):
        with closing(self._connect()) as c:
            cur = c.execute("UPDATE jobs SET status='queued',updated=? WHERE id=? AND status IN ('draft','stopped')", (time.time(), ident))
            c.commit()
            if cur.rowcount != 1: raise ValueError('Only a draft or stopped job can be queued')

    def claim_next(self, owner):
        if not owner: raise ValueError('Worker owner is required')
        with closing(self._connect()) as c:
            c.execute('BEGIN IMMEDIATE')
            row = c.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
            if row is None:
                c.commit()
                return None
            c.execute("UPDATE jobs SET status='running',owner=?,updated=? WHERE id=? AND status='queued'", (owner, time.time(), row[0]))
            c.commit()
            return row[0]

    def request_stop(self, ident):
        with closing(self._connect()) as c:
            cur = c.execute("UPDATE jobs SET status=CASE status WHEN 'queued' THEN 'stopped' ELSE 'stopping' END,updated=? WHERE id=? AND status IN ('queued','running')", (time.time(), ident))
            c.commit()
            if cur.rowcount != 1: raise ValueError('Only a queued or running job can be stopped')

    def finish(self, ident, owner, status, error=None):
        if status not in ('complete', 'failed', 'stopped'):
            raise ValueError('Invalid terminal state')
        with closing(self._connect()) as c:
            cur = c.execute("UPDATE jobs SET status=?,error=?,updated=?,owner=NULL WHERE id=? AND owner=? AND status IN ('running','stopping')", (status, error, time.time(), ident, owner))
            c.commit()
            if cur.rowcount != 1: raise ValueError('Job is not owned by this worker')
