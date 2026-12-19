#!/usr/bin/env bash
# Run a real fresh install and restart of one candidate OCI image without a GPU.
set -euo pipefail
image=${1:?Pass an already built candidate image}
export THM_UI_PASSWORD="$(python3 -c 'import secrets;print(secrets.token_urlsafe(32))')"
if [[ ${GITHUB_ACTIONS:-} == true ]]; then echo "::add-mask::$THM_UI_PASSWORD"; fi
volume="$(mktemp -d)"
chmod 0755 "$volume"
name=thm-kohaku-fresh-ci-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" -p 127.0.0.1:18080:8080 \
  -e THM_UI_PASSWORD -e THM_TOOLKIT_UPDATE=fresh \
  --mount "type=bind,source=$volume,target=/workspace" "$image"
await_ui() {
  for i in {1..240}; do
    if curl -fsS --max-time 3 --user "thm:$THM_UI_PASSWORD" \
      -H 'Sec-Fetch-Site: same-origin' http://127.0.0.1:18080/api/jobs 2>/dev/null |
      python3 -c 'import json,sys; assert json.load(sys.stdin)=={"jobs":[]}' 2>/dev/null; then
      return 0
    fi
    if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then break; fi
    sleep 5
  done
  docker logs "$name"
  return 1
}
await_ui
test "$(curl -sS --max-time 3 -o /dev/null -w "%{http_code}" \
  http://127.0.0.1:18080/api/settings)" = 401
record="$volume/thm-kohaku/.toolkit-install-v1.json"
before="$(sudo cat "$record")"
python3 -c 'import json,re,sys; r=json.loads(sys.argv[1]); assert set(r)=={"version","toolkit","trainer"} and r["version"]==1 and all(re.fullmatch("[0-9a-f]{40}",r[x]) for x in ("toolkit","trainer"))' "$before"
docker restart "$name" >/dev/null
await_ui
test "$(sudo cat "$record")" = "$before"
docker logs "$name" 2>&1 | grep -F 'THM install: reused Toolkit'
