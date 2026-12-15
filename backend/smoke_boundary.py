"""Exact pause boundary for the isolated smoke database only."""
from contextlib import closing
import sqlite3


def arm_pause(db, step):
    if type(step) is not int or step < 1:
        raise ValueError('Smoke pause step must be a positive integer')
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('CREATE TABLE SmokeBoundary (step INTEGER NOT NULL)')
        conn.execute('INSERT INTO SmokeBoundary VALUES (?)', (step,))
        conn.execute("""
            CREATE TRIGGER smoke_pause_at_boundary AFTER UPDATE OF step ON Job
            WHEN NEW.id = 'smoke' AND NEW.status = 'running'
                 AND OLD.step < NEW.step
                 AND NEW.step = (SELECT step FROM SmokeBoundary)
            BEGIN
                UPDATE Job SET stop=1 WHERE id='smoke';
            END
        """)


def disarm_pause(db):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('DROP TRIGGER smoke_pause_at_boundary')
        conn.execute('DROP TABLE SmokeBoundary')
