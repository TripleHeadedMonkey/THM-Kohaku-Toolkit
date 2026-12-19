#!/usr/bin/env bash
set -euo pipefail
umask 027
# The immutable entrypoint already holds the volume lock. Do not fetch,
# build, initialize the database or start a worker before that lock is held.
selection=$(env -u THM_UI_PASSWORD -u THM_PUBLIC_ORIGIN python3 -B /opt/thm/cloud/install-latest.py   --mode "${THM_TOOLKIT_UPDATE:-baked}")
IFS=$'	' read -r app trainer reference <<< "$selection"
test -n "$app" && test -n "$trainer" && test -n "$reference"
export KOHAKU_MOSS_HOME="$trainer" KOHAKU_MOSS_PYTHON="$trainer/.venv/bin/python"
export KOHAKU_MOSS_ACCELERATOR=cuda KOHAKU_TOOLKIT_DB_PATH="$THM_DB_PATH"
export THM_PRISMA_DB_URL="file:$THM_DB_PATH"
cd "$app/ui"
# Schema compatibility must be established read-only before parking jobs.
python3 -B /opt/thm/cloud/check-schema.py "$reference"
"$KOHAKU_MOSS_PYTHON" -B /opt/thm/cloud/init-state.py
env -u THM_UI_PASSWORD -u THM_PUBLIC_ORIGIN node node_modules/next/dist/bin/next start --hostname 127.0.0.1 --port 8675 &
ui_pid=$!
env -u THM_UI_PASSWORD -u THM_PUBLIC_ORIGIN node dist/cron/worker.js &
worker_pid=$!
node /opt/thm/cloud/gateway.mjs &
gateway_pid=$!
cleanup() {
  kill "$ui_pid" "$worker_pid" "$gateway_pid" 2>/dev/null || true
  wait "$ui_pid" "$worker_pid" "$gateway_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM INT
set +e
wait -n -p exited "$ui_pid" "$worker_pid" "$gateway_pid"
status=$?
case "${exited-}" in
  "$ui_pid") service=ui ;;
  "$worker_pid") service=worker ;;
  "$gateway_pid") service=gateway ;;
  *) service=unknown ;;
esac
printf 'THM service exited: %s status=%s\n' "$service" "$status" >&2
exit "$status"
