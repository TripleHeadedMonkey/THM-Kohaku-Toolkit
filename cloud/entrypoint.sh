#!/usr/bin/env bash
set -euo pipefail
umask 027
# Only log phase names and exit codes. Do not echo input, paths supplied by
# users, or any environment variables; provider logs may outlive an instance.
phase=validate
trap 'status=$?; if (( status != 0 )); then printf "THM initialization failed: phase=%s status=%s\n" "$phase" "$status" >&2; fi' EXIT
printf 'THM startup: entered application initialization\n' >&2
: "${THM_UI_PASSWORD:?Set the THM_UI_PASSWORD secret before exposing the template}"
if [[ ${#THM_UI_PASSWORD} -lt 24 || "$THM_UI_PASSWORD" =~ [[:cntrl:]] ]]; then
  echo "THM UI password must be at least 24 characters, without control characters." >&2
  exit 2
fi
phase=workspace
root=/workspace/thm-kohaku
# Only initialize this application's own named folders. Never traverse or chown
# someone else's persisted datasets, caches or checkpoints.
for dir in "$root" "$root/datasets" "$root/output" "$root/models" "$root/cache" "$root/data"; do
  if [[ -L "$dir" ]]; then
    echo "Refusing symbolic link in persistent location: $dir" >&2
    exit 2
  fi
  if [[ ! -d "$dir" ]]; then
    # Runpod's FUSE volume can allow application writes while refusing chown
    # and chmod. Create the directory as the service UID on that filesystem;
    # the write check below still applies. Keep owner/mode setup elsewhere.
    if [[ "$(findmnt -n -o FSTYPE --target /workspace)" == fuse* ]]; then
      gosu thm mkdir -p -- "$dir"
    else
      install -d -o thm -g thm -m 0750 "$dir"
    fi
  fi
  gosu thm test -w "$dir" || { printf 'Mount must allow uid 10001 to write: %s\n' "$dir" >&2; exit 2; }
done
phase=paths
for pair in datasets output data; do
  link="/opt/thm/$pair"
  if [[ ! -e "$link" && ! -L "$link" ]]; then ln -s "$root/$pair" "$link"; fi
  [[ "$(readlink "$link")" == "$root/$pair" ]] || { echo "Unexpected application data path" >&2; exit 2; }
done
if [[ -L "$root/aitk_db.db" ]]; then echo "Refusing a symbolic-link database" >&2; exit 2; fi
if [[ -d "$root/models" ]]; then export KOHAKU_COMFY_MODELS="$root/models"; fi
# A dedicated volume is for one running Pod. Acquire before schema or queue writes.
phase=services
printf 'THM startup: validated workspace, starting services\n' >&2
exec gosu thm /bin/bash -c '
  set -eu
  if ! { exec 9>"$1/.instance.lock"; }; then
    printf "THM startup failed: cannot open workspace lock\n" >&2
    exit 73
  fi
  if ! flock -n 9; then
    printf "THM startup refused: workspace is already locked\n" >&2
    exit 75
  fi
  exec /bin/bash /opt/thm/cloud/start-services.sh
' thm-lock "$root"
