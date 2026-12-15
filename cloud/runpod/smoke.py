"""One bounded Runpod startup smoke test. No weights or user data are uploaded."""
import argparse
import base64
import datetime as dt
import getpass
import json
import re
import secrets
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
IMAGE_RE = r"ghcr\.io/tripleheadedmonkey/thm-kohaku-toolkit@sha256:[a-f0-9]{64}"

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template-id", required=True)
    p.add_argument("--gpu", choices=["NVIDIA A40", "NVIDIA L4", "NVIDIA GeForce RTX 4090"], default="NVIDIA A40")
    p.add_argument("--image", help="Exact published THM image reference by digest; required for --run")
    p.add_argument("--run", action="store_true", help="Actually rent one pod; default makes no account changes")
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9]+", args.template_id):
        raise SystemExit("Invalid template ID.")
    if not args.run:
        print("Dry run: one GPU, disposable 10 GB host-local volume, 12-minute automatic stop, and termination after checks.")
        return
    if not re.fullmatch(IMAGE_RE, args.image or ""):
        raise SystemExit("Choose an exact THM registry image digest with --image before renting a pod.")
    key = getpass.getpass("Temporary Runpod key (not displayed): ").strip()
    if not key:
        raise SystemExit("No Runpod key supplied.")
    http = urllib.request.build_opener(NoRedirect())
    password = secrets.token_urlsafe(32)
    name = "thm-smoke-" + secrets.token_hex(5)
    deadline = time.monotonic() + 520
    end = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=12)).isoformat(timespec="seconds")
    def api(method, path, payload=None):
        req = urllib.request.Request(API + path, method=method, headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json"
        }, data=None if payload is None else json.dumps(payload).encode())
        with http.open(req, timeout=27) as res:
            data = res.read()
            return json.loads(data) if data else None
    def check_http(url, auth=None):
        headers = {"Authorization": auth} if auth else {}
        try:
            with http.open(urllib.request.Request(url, headers=headers), timeout=7) as res:
                return res.status
        except urllib.error.HTTPError as exc:
            return exc.code
        except (OSError, TimeoutError):
            return 0
    def wait_ready(url, auth):
        while time.monotonic() < deadline:
            if check_http(url) == 401 and check_http(url, auth) == 200:
                return
            time.sleep(6)
        raise RuntimeError("Gateway never confirmed both anonymous rejection and authenticated startup.")
    api("GET", "/pods")
    pid = None
    tried = False
    try:
        tried = True
        pod = api("POST", "/pods", {
            "name": name, "templateId": args.template_id, "image": args.image, "cloud": "SECURE",
            "gpu": {"id": args.gpu, "count": 1, "allowedCudaVersions": ["13.0"]},
            "disk": 30, "mounts": {"persistent": {"size": 10, "path": "/workspace"}},
            "ports": ["8080/http"], "env": {"THM_UI_PASSWORD": password},
            "stopAt": end, "restarts": {"policy": "ON_FAILURE", "max": 1, "terminateOnExit": True},
        })
        pid = pod.get("id")
        if not pid or not re.fullmatch(r"[a-zA-Z0-9_-]+", pid):
            raise RuntimeError("No valid pod ID returned.")
        print("Created", pid, "| cost USD/hour", pod.get("cost"), flush=True)
        if not pod.get("stopAt") or pod.get("image") != args.image:
            raise RuntimeError("Runpod did not confirm the requested image and stop timer.")
        url = "https://" + pid + "-8080.proxy.runpod.net/"
        auth = "Basic " + base64.b64encode(("thm:" + password).encode()).decode()
        wait_ready(url, auth)
        print("HTTPS startup and login passed", flush=True)
        path = "/pods/" + pid
        def run_cmd(command):
            result = api("POST", path + "/exec", {"command": command, "timeoutSeconds": 15})
            if result.get("exitCode") != 0 or result.get("timedOut"):
                raise RuntimeError("A provider-side smoke check failed.")
            return result.get("stdout", "")
        run_cmd(["nvidia-smi", "-L"])
        marker = "/workspace/thm-kohaku/.thm-smoke-" + name
        run_cmd(["touch", marker])
        api("POST", path + "/action", {"action": "restart"})
        time.sleep(15)
        while time.monotonic() < deadline:
            wait_ready(url, auth)
            try:
                run_cmd(["test", "-f", marker])
                break
            except (urllib.error.HTTPError, RuntimeError):
                time.sleep(5)
        else:
            raise RuntimeError("Unable to verify the attached disk after restart.")
        print("GPU visible; disposable host-local disk survived restart. No training or network-volume portability was tested.")
    except urllib.error.HTTPError as exc:
        print("Runpod returned HTTP", exc.code, "during the smoke test. No response body printed.")
        raise SystemExit(1) from None
    finally:
        if tried and not pid:
            try:
                listing = api("GET", "/pods")
                items = listing if isinstance(listing, list) else listing.get("data", listing.get("items", listing.get("pods", [])))
                ids = [x["id"] for x in items if x.get("name") == name and re.fullmatch(r"[a-zA-Z0-9_-]+", x.get("id",""))]
                if len(ids) == 1:
                    pid = ids[0]
            except Exception:
                print("Could not reconcile the launch outcome in the API. Inspect Runpod Pods for", name)
        if pid:
            for attempt in range(3):
                try:
                    api("DELETE", "/pods/" + pid)
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        time.sleep(2)
                        continue
                except (OSError, TimeoutError):
                    time.sleep(2)
                    continue
                try:
                    api("GET", "/pods/" + pid)
                except urllib.error.HTTPError as exc:
                    if exc.code == 404:
                        print("Verified termination: Runpod no longer returns", pid)
                        break
                except (OSError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                raise SystemExit("Cleanup not verified: terminate " + pid + " manually in Runpod Pods. The stop timer only ends compute billing.")
        print("Revoke the temporary key in Runpod Credentials.")

if __name__ == "__main__":
    main()
