"""Initialize an empty SQLite store from a prebuilt schema; reject incompatible stores."""
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile


def signature(path: Path) -> tuple:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite quick check failed")
        entries = conn.execute("""
            SELECT type, name, tbl_name, sql FROM sqlite_schema
            WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name
        """)
        # One exact schema pair is expected; normalized line endings do not change it.
        return tuple((kind, name, table, (sql or "").replace("\r\n", "\n").strip())
                     for kind, name, table, sql in entries)


def check(reference: Path, persisted: Path) -> None:
    if (not reference.is_file() or reference.is_symlink()
            or persisted.is_symlink() or (persisted.exists() and not persisted.is_file())):
        raise ValueError("Invalid database paths")
    expected = signature(reference)
    if not {"Settings", "Queue", "Job"}.issubset({name for kind, name, _, _ in expected if kind == "table"}):
        raise ValueError("Missing required tables in the bundled schema")
    aux = tuple(Path(str(persisted) + suffix) for suffix in ("-wal", "-shm", "-journal"))
    if any(p.is_symlink() or (p.exists() and not p.is_file()) for p in aux):
        raise ValueError("Invalid SQLite sidecar paths")
    if persisted.is_file() and persisted.stat().st_size:
        if signature(persisted) != expected:
            raise ValueError("Persisted queue schema differs; no migration or queue changes were applied")
        return
    if any(p.exists() for p in aux):
        raise ValueError("SQLite sidecar present without a usable database")
    fd, name = tempfile.mkstemp(prefix=".db-init-", dir=persisted.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as dest, reference.open("rb") as src:
            shutil.copyfileobj(src, dest)
            dest.flush()
            os.fsync(dest.fileno())
        os.replace(temp, persisted)
    finally:
        temp.unlink(missing_ok=True)


def main():
    try:
        reference = Path(sys.argv[1])
        live = Path(os.environ["THM_DB_PATH"])
        if live != Path("/workspace/thm-kohaku/aitk_db.db"):
            raise ValueError("Unexpected persisted database path")
        check(reference, live)
    except (OSError, ValueError, sqlite3.Error):
        print("THM database refused: check the existing workspace with its original image; no migration or queue mutation was attempted", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
