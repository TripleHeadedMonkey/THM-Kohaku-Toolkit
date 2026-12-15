"""Regression: restarting a Pod does not start jobs or discard saved state."""
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

park = runpy.run_path(str(Path(__file__).with_name("init-state.py")))["park_stale_jobs"]
with closing(sqlite3.connect(":memory:")) as conn:
    conn.executescript("""
    CREATE TABLE Queue (is_running INTEGER);
    INSERT INTO Queue VALUES (1);
    CREATE TABLE Job (status TEXT, stop INTEGER, return_to_queue INTEGER, step INTEGER,
                      info TEXT, speed_string TEXT, job_config TEXT);
    INSERT INTO Job VALUES ('running',1,1,12,'old','speed','keep exact config');
    INSERT INTO Job VALUES ('completed',0,0,8,'complete','','keep completed config');
    """)
    park(conn)
    park(conn)
    assert conn.execute("SELECT is_running FROM Queue").fetchone() == (0,)
    assert conn.execute("SELECT status,stop,return_to_queue,step,job_config FROM Job ORDER BY rowid").fetchall() == [
        ("stopped", 0, 0, 12, "keep exact config"),
        ("completed", 0, 0, 8, "keep completed config"),
    ]
print("Pod restart parks stale jobs without dropping steps or settings.")
