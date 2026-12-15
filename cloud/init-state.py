"""Park any stale queue entries when a new Pod attaches to a persisted volume."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path


def park_stale_jobs(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE Queue SET is_running=0")
    conn.execute(
        """UPDATE Job SET status='stopped', stop=0, return_to_queue=0,
           info='Pod restarted: review the latest checkpoint before pressing Play', speed_string=''
           WHERE status IN ('running','queued','starting','stopping')"""
    )


def main() -> None:
    p = Path(os.environ["THM_DB_PATH"])
    if p != Path("/workspace/thm-kohaku/aitk_db.db") or not p.is_file() or p.is_symlink():
        raise SystemExit("Expected the local database on the THM workspace volume")
    with closing(sqlite3.connect(p, timeout=10)) as conn, conn:
        park_stale_jobs(conn)


if __name__ == "__main__":
    main()
