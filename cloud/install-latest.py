"""Select a Toolkit snapshot once per fresh workspace, under the volume lock."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

APP_REPO = "https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit.git"
TRAINER_REPO = "https://github.com/TripleHeadedMonkey/KohakuMossTrainer.git"
MAIN = "refs/heads/main"
SHA = re.compile(r"[a-f0-9]{40}\Z")
MANIFEST = ".toolkit-install-v1.json"
TORCH = ("torch==2.14.1+cu130", "torchvision==0.29.1+cu130")


class InstallError(RuntimeError):
    pass


def metadata(path: Path) -> dict:
    entry = path.lstat()
    if not stat.S_ISREG(entry.st_mode) or entry.st_size > 16384:
        raise InstallError("Invalid Toolkit install metadata")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise InstallError("Invalid Toolkit install metadata")
    return value


def trainer_pin(app: Path) -> str:
    value = metadata(app / "trainer-lock.json")
    commit = value.get("commit")
    if value.get("repository") != TRAINER_REPO or not isinstance(commit, str) or not SHA.fullmatch(commit):
        raise InstallError("Toolkit declares an invalid trainer pin")
    return commit


def command(args, at: Path, env: dict, phase: str, timeout: int, capture=False) -> str:
    try:
        result = subprocess.run(args, cwd=at, env=env, check=True, timeout=timeout, text=True,
                                stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        # Do not emit arbitrary npm, Git or subprocess output into provider logs.
        raise InstallError(f"Toolkit install failed in {phase}; retry or use the bundled image on a fresh volume") from None
    return result.stdout.strip() if capture else ""


def checkout(repo: str, revision: str, at: Path, env: dict) -> str:
    at.mkdir()
    command(["git", "init", "-q", "--template="], at, env, "git-init", 15)
    command(["git", "-c", "protocol.file.allow=never", "fetch", "--no-tags", "--depth=1", repo, revision],
            at, env, "git-fetch", 90)
    actual = command(["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"], at, env, "git-revision", 15, True)
    if not SHA.fullmatch(actual) or (revision != MAIN and revision != actual):
        raise InstallError("GitHub returned an unexpected revision")
    command(["git", "checkout", "-q", "--detach", actual], at, env, "git-checkout", 30)
    return actual


def clean_env(stage: Path) -> dict:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(stage / "build-home"),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "NEXT_TELEMETRY_DISABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_NO_INPUT": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "CI": "true",
    }


def install(cache: Path, workspace: Path, baked_app: Path, baked_trainer: Path,
            expected: dict | None) -> tuple[dict, Path, Path, Path]:
    if shutil.disk_usage(cache).free < 12 * 2**30:
        raise InstallError("Fresh Toolkit install needs 12 GiB free on the container disk")
    stage = Path(tempfile.mkdtemp(prefix="snapshot-", dir=cache))
    try:
        env = clean_env(stage)
        Path(env["HOME"]).mkdir()
        app, trainer = stage / "app", baked_trainer
        app_rev = checkout(APP_REPO, expected["toolkit"] if expected else MAIN, app, env)
        pin = trainer_pin(app)
        if expected and pin != expected["trainer"]:
            raise InstallError("Pinned Toolkit trainer no longer matches the workspace record")
        if pin != trainer_pin(baked_app):
            trainer = stage / "trainer"
            checkout(TRAINER_REPO, pin, trainer, env)
            command(["python3", "-m", "venv", ".venv"], trainer, env, "trainer-venv", 120)
            py = str(trainer / ".venv/bin/python")
            command([py, "-m", "pip", "install", "--no-cache-dir", "--index-url",
                     "https://download.pytorch.org/whl/cu130", *TORCH], trainer, env, "cuda-dependencies", 900)
            constraint = stage / "torch-constraints.txt"
            constraint.write_text("\n".join(TORCH) + "\n", encoding="utf-8")
            command([py, "-m", "pip", "install", "--no-cache-dir", "--constraint", str(constraint),
                     "-e", str(trainer) + "[cuda]"], trainer, env, "trainer-dependencies", 600)
            command([py, "-m", "pip", "check"], trainer, env, "trainer-check", 60)
        py = str(trainer / ".venv/bin/python")
        # Execute the trusted Toolkit snapshot as the unprivileged service user.
        # No DB path, Pod secret, API key or arbitrary host environment is inherited.
        command(["python3", "-B", str(baked_app / "cloud/prepare-container.py")], app, env, "cloud-compatibility", 30)
        command([py, "-B", "backend/run_public_cpu_tests.py"], app, env, "cpu-tests", 420)
        ui = app / "ui"
        reference = stage / "schema.db"
        env["THM_PRISMA_DB_URL"] = "file:" + str(reference)
        env["KOHAKU_TOOLKIT_DB_PATH"] = str(reference)
        command(["npm", "ci", "--no-audit", "--no-fund"], ui, env, "ui-dependencies", 600)
        command(["npm", "exec", "--", "prisma", "generate"], ui, env, "prisma-generate", 100)
        command(["npm", "exec", "--", "prisma", "db", "push", "--skip-generate"], ui, env, "schema-reference", 100)
        command(["npm", "run", "build"], ui, env, "ui-build", 480)
        for name in ("datasets", "output", "data"):
            link = app / name
            if link.exists() or link.is_symlink():
                raise InstallError("Toolkit source contains a reserved workspace path")
            link.symlink_to(workspace / name, target_is_directory=True)
        if not reference.is_file() or not (ui / ".next/BUILD_ID").is_file() or not (ui / "dist/cron/worker.js").is_file():
            raise InstallError("Toolkit snapshot build output is incomplete")
        record = {"version": 1, "toolkit": app_rev, "trainer": pin}
        # Absolute venv paths point into the staging root. Keep that root in place
        # and publish a separate small pointer rather than moving the venv.
        shutil.rmtree(stage / "build-home")
        (stage / "ready.json").write_text(json.dumps(record), encoding="utf-8")
        return record, app, trainer, reference
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def validate_record(record: dict) -> None:
    if record.get("version") != 1 or any(
        not isinstance(record.get(k), str) or not SHA.fullmatch(record[k])
        for k in ("toolkit", "trainer")
    ):
        raise InstallError("Invalid pinned Toolkit install record")


def cached(cache: Path, workspace: Path, baked_app: Path, baked_trainer: Path, record: dict):
    for stage in sorted(cache.glob("snapshot-*")):
        if stage.is_symlink() or not stage.is_dir():
            continue
        try:
            if metadata(stage / "ready.json") != record:
                continue
            app, reference = stage / "app", stage / "schema.db"
            trainer = stage / "trainer" if (stage / "trainer").exists() else baked_trainer
            if (app / ".git/HEAD").read_text(encoding="ascii").strip() != record["toolkit"]:
                continue
            if trainer_pin(app) != record["trainer"]:
                continue
            trainer_rev = trainer_pin(baked_app) if trainer == baked_trainer else (
                trainer / ".git/HEAD").read_text(encoding="ascii").strip()
            if trainer_rev != record["trainer"]:
                continue
            if not all((app / name).resolve() == workspace / name for name in ("datasets", "output", "data")):
                continue
            if all(p.is_file() for p in (reference, app / "ui/.next/BUILD_ID",
                                        app / "ui/dist/cron/worker.js", trainer / ".venv/bin/python")):
                return app, trainer, reference
        except (OSError, ValueError, InstallError):
            continue
    return None


def commit_selection(path: Path, record: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=".install-v1-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def choose(workspace: Path, cache: Path, baked_app: Path, baked_trainer: Path, mode: str):
    db, marker = workspace / "aitk_db.db", workspace / MANIFEST
    if db.is_symlink() or (db.exists() and not db.is_file()):
        raise InstallError("Invalid persistent database")
    if marker.exists() or marker.is_symlink():
        record = metadata(marker)
        validate_record(record)
        result = cached(cache, workspace, baked_app, baked_trainer, record)
        if result is None:
            _, *result = install(cache, workspace, baked_app, baked_trainer, record)
        print(f"THM install: reused Toolkit {record['toolkit']} / trainer {record['trainer']}", file=sys.stderr)
        return result
    legacy = ((db.is_file() and db.stat().st_size)
              or any((workspace / "output").iterdir())
              or any((workspace / name).exists() for name in ("aitk_db.db-wal", "aitk_db.db-shm", "aitk_db.db-journal")))
    if mode == "baked" or legacy:
        # Never fetch main or create a selection for a legacy install.
        print("THM install: using image-bundled Toolkit", file=sys.stderr)
        return baked_app, baked_trainer, baked_app / "cloud/schema.db"
    record, app, trainer, reference = install(cache, workspace, baked_app, baked_trainer, None)
    validate_record(record)
    commit_selection(marker, record)
    print(f"THM install: Toolkit {record['toolkit']} / trainer {record['trainer']}", file=sys.stderr)
    return app, trainer, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baked", "fresh"), default="baked")
    args = parser.parse_args()
    try:
        paths = choose(Path("/workspace/thm-kohaku"), Path("/var/lib/thm-toolkit"),
                       Path("/opt/thm"), Path("/opt/kohaku"), args.mode)
    except (InstallError, OSError, ValueError) as err:
        detail = str(err) if isinstance(err, InstallError) else type(err).__name__
        print(f"THM install refused: {detail}", file=sys.stderr)
        raise SystemExit(2) from None
    print("\t".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
