#!/usr/bin/env bash
set -euo pipefail
umask 027
cd /opt/thm/ui
# Initialize an empty DB only. An incompatible existing schema requires migration
# and is not altered automatically; do not add --accept-data-loss to this command.
if [[ ! -s "$THM_DB_PATH" ]]; then
  npm exec -- prisma db push --skip-generate
fi
/opt/kohaku/.venv/bin/python -B /opt/thm/cloud/init-state.py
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
