"""No-network/no-GPU regression tests for release selection and queue compatibility."""
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name):
    spec = spec_from_file_location(name, HERE / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


update = load("install-latest")
schema = load("check-schema")
REC = {"version": 1, "toolkit": "a" * 40, "trainer": "b" * 40}


class Fresh(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.workspace = root / "volume"
        self.workspace.mkdir()
        (self.workspace / "output").mkdir()
        self.cache = root / "cache"
        self.cache.mkdir()
        self.bundle, self.trainer = root / "bundle", root / "trainer"
        self.marker = self.workspace / update.MANIFEST
        self.db = self.workspace / "aitk_db.db"

    def choose(self, mode="fresh"):
        return update.choose(self.workspace, self.cache, self.bundle, self.trainer, mode)

    def test_empty_success_pins_pair_before_any_queue_write(self):
        with patch.object(update, "install", return_value=(REC, "app", "trainer", "reference")) as install:
            self.assertEqual(self.choose(), ("app", "trainer", "reference"))
            install.assert_called_once_with(self.cache, self.workspace, self.bundle, self.trainer, None)
        self.assertEqual(json.loads(self.marker.read_text()), REC)
        self.assertFalse(self.db.exists())

    def test_retry_can_follow_fresh_build_failure_without_data_mutation(self):
        with patch.object(update, "install", side_effect=update.InstallError("build failed")):
            with self.assertRaisesRegex(update.InstallError, "build failed"):
                self.choose()
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.db.exists())
        with patch.object(update, "install", return_value=(REC, "app", "trainer", "reference")):
            self.assertEqual(self.choose(), ("app", "trainer", "reference"))

    def test_existing_selection_reuses_cache_and_never_fetches_main(self):
        update.commit_selection(self.marker, REC)
        with patch.object(update, "cached", return_value=("app", "trainer", "reference")), \
                patch.object(update, "install") as install:
            self.assertEqual(self.choose(), ("app", "trainer", "reference"))
            install.assert_not_called()

    def test_new_container_with_existing_selection_rebuilds_exact_pair_only(self):
        update.commit_selection(self.marker, REC)
        with patch.object(update, "cached", return_value=None), \
                patch.object(update, "install", return_value=(REC, "app", "trainer", "reference")) as install:
            self.assertEqual(tuple(self.choose()), ("app", "trainer", "reference"))
            install.assert_called_once_with(self.cache, self.workspace, self.bundle, self.trainer, REC)

    def test_failed_reprovision_does_not_switch_the_persisted_pair_or_write_rows(self):
        update.commit_selection(self.marker, REC)
        self.db.write_bytes(b"persistent fixture")
        with patch.object(update, "cached", return_value=None), \
                patch.object(update, "install", side_effect=update.InstallError("network unavailable")):
            with self.assertRaisesRegex(update.InstallError, "network unavailable"):
                self.choose()
        self.assertEqual(json.loads(self.marker.read_text()), REC)
        self.assertEqual(self.db.read_bytes(), b"persistent fixture")

    def test_legacy_db_and_output_only_workspace_never_fetch(self):
        self.db.write_bytes(b"older nonempty database")
        with patch.object(update, "install") as install:
            pair = self.choose()
            self.assertEqual(pair[:2], (self.bundle, self.trainer))
            self.assertEqual(self.db.read_bytes(), b"older nonempty database")
            self.db.unlink()
            (self.workspace / "output" / "checkpoint").mkdir()
            self.assertEqual(self.choose()[:2], pair[:2])
            install.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_symlinked_manifest_refused(self):
        target = self.workspace / "anything"
        target.write_text(json.dumps(REC))
        self.marker.symlink_to(target)
        with patch.object(update, "install") as install:
            with self.assertRaises(update.InstallError):
                self.choose()
            install.assert_not_called()

    def test_build_environment_is_an_allowlist(self):
        with patch.dict(os.environ, {"THM_UI_PASSWORD": "password", "RUNPOD_API_KEY": "secret",
                                     "GITHUB_TOKEN": "token", "GIT_SSH_COMMAND": "injected"}):
            env = update.clean_env(self.cache)
        for key in ("THM_UI_PASSWORD", "RUNPOD_API_KEY", "GITHUB_TOKEN", "GIT_SSH_COMMAND"):
            self.assertNotIn(key, env)
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")

    def test_checkout_uses_exact_requested_revision_and_rejects_mismatch(self):
        repo = self.cache / "repo"
        with patch.object(update, "command", side_effect=["", "", "c" * 40]) as command:
            with self.assertRaisesRegex(update.InstallError, "unexpected revision"):
                update.checkout(update.TRAINER_REPO, REC["trainer"], repo, {})
        self.assertEqual(command.call_args_list[1].args[0][-2:], [update.TRAINER_REPO, REC["trainer"]])
        self.assertEqual(len(command.call_args_list), 3)


class Database(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.reference, self.db = root / "schema.db", root / "persisted.db"
        with closing(sqlite3.connect(self.reference)) as conn:
            conn.executescript("CREATE TABLE Job (id TEXT PRIMARY KEY, status TEXT); "
                               "CREATE TABLE Queue (id INTEGER PRIMARY KEY); "
                               "CREATE TABLE Settings (id INTEGER PRIMARY KEY);")

    def test_new_database_is_copied_from_reference(self):
        schema.check(self.reference, self.db)
        self.assertEqual(self.db.read_bytes(), self.reference.read_bytes())

    def test_compatible_schema_is_read_only(self):
        schema.check(self.reference, self.db)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("INSERT INTO Job VALUES ('x', 'running')")
        before = self.db.read_bytes()
        schema.check(self.reference, self.db)
        self.assertEqual(self.db.read_bytes(), before)

    def test_incompatible_legacy_database_is_not_touched(self):
        with closing(sqlite3.connect(self.db)) as conn:
            conn.executescript("CREATE TABLE Job (id TEXT, status TEXT); INSERT INTO Job VALUES ('x', 'running');")
        before = self.db.read_bytes()
        with self.assertRaisesRegex(ValueError, "schema differs"):
            schema.check(self.reference, self.db)
        self.assertEqual(self.db.read_bytes(), before)

    def test_sqlite_sidecar_without_database_is_not_replaced(self):
        sidecar = Path(str(self.db) + "-wal")
        sidecar.write_text("fixture")
        with self.assertRaisesRegex(ValueError, "sidecar present"):
            schema.check(self.reference, self.db)
        self.assertFalse(self.db.exists())
        self.assertEqual(sidecar.read_text(), "fixture")


if __name__ == "__main__":
    unittest.main()
