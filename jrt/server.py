"""HTTP server for JRT.

Design notes:
- Loopback only by default.
- Optional bearer token (`JRT_TOKEN`) protects every API route.
- Cross-origin writes are rejected, so a browser tab on another site cannot start
  a robot run.
- The Python code runner is disabled unless `JRT_ALLOW_SCRIPTS=1` is set.
"""

from __future__ import annotations

import hmac
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import core, robot
from .config import get_settings
from .logging_setup import configure, log

SETTINGS = get_settings()
STATIC = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

MANAGER = core.RunManager()
STARTED = time.time()


class Handler(BaseHTTPRequestHandler):
    server_version = f"JRT/{core.VERSION}"
    protocol_version = "HTTP/1.1"
    _status = 0

    # -- helpers ---------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload, status: int = 200) -> None:
        self._send(status, json.dumps(payload, default=str).encode("utf-8"), CONTENT_TYPES[".json"])

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"ok": False, "error": message}, status)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 2_000_000:
            raise ValueError("Request body is too large.")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Bad JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object.")
        return payload

    def _token_ok(self) -> bool:
        expected = SETTINGS.token
        if not expected:
            return True
        header = self.headers.get("Authorization") or ""
        supplied = ""
        if header.lower().startswith("bearer "):
            supplied = header[7:].strip()
        supplied = supplied or (self.headers.get("X-JRT-Token") or "").strip()
        if not supplied:
            supplied = (parse_qs(urlparse(self.path).query).get("token") or [""])[0]
        return hmac.compare_digest(supplied, expected)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        host = self.headers.get("Host") or ""
        return origin.endswith(f"//{host}")

    def _require_api(self) -> bool:
        if self._token_ok():
            return True
        self._error("Missing or wrong token. Set JRT_TOKEN and send it as a bearer token.", 401)
        return False

    def log_message(self, fmt, *args):
        pass

    def _log_request(self, started: float) -> None:
        log.info(
            "%s %s -> %s %.0fms",
            self.command,
            urlparse(self.path).path,
            self._status,
            (time.perf_counter() - started) * 1000,
        )

    # -- routes ----------------------------------------------------------
    def do_GET(self) -> None:
        started = time.perf_counter()
        self._status = 200
        path = urlparse(self.path).path
        try:
            if path in {"/", "/index.html"}:
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/") :])
            if path == "/api/health":
                return self._json(
                    {
                        "ok": True,
                        "status": "ok",
                        "version": core.VERSION,
                        "uptime_s": round(time.time() - STARTED, 1),
                        "device": core.env_status().get("device"),
                        "active_run": (MANAGER.active().id if MANAGER.active() else None),
                        "features": {"scripts": SETTINGS.allow_scripts, "auth": SETTINGS.token_required},
                    }
                )
            if not self._require_api():
                return
            if path == "/api/state":
                return self._json(self._state())
            if path == "/api/policies":
                return self._json({"ok": True, "policies": core.policy_catalog()})
            if path == "/api/datasets":
                return self._json({"ok": True, "datasets": core.list_datasets()})
            if path == "/api/runs":
                return self._json({"ok": True, "runs": MANAGER.list()})
            if path == "/api/robots":
                return self._json({"ok": True, **robot.robot_catalog()})
            if path == "/api/envs":
                return self._json({"ok": True, "environments": core.environments()})
            if path == "/api/scripts":
                return self._json({"ok": True, "scripts": core.list_scripts()})
            if path == "/api/skills":
                return self._json({"ok": True, "skills": robot.list_skills()})
            if path == "/api/code":
                query = parse_qs(urlparse(self.path).query)
                skill_id = (query.get("skill") or [""])[0]
                dataset_root = (query.get("root") or [""])[0] or None
                skill = robot.get_skill(skill_id) if skill_id else None
                return self._json({"ok": True, "code": robot.code_snippet(skill, dataset_root)})
            if path.startswith("/api/runs/"):
                run_id = path.split("/")[3]
                run = MANAGER.get(run_id)
                if not run:
                    return self._error("Run not found.", 404)
                return self._json({"ok": True, "run": run.snapshot()})
            return self._error("Not found.", 404)
        except Exception as exc:
            traceback.print_exc()
            return self._error(str(exc), 500)
        finally:
            self._log_request(started)

    def do_POST(self) -> None:
        started = time.perf_counter()
        self._status = 200
        path = urlparse(self.path).path
        try:
            if not self._origin_ok():
                return self._error("Cross-origin request blocked.", 403)
            if not self._require_api():
                return
            body = self._read_json()
            if path == "/api/train":
                return self._json(self._start_train(body))
            if path == "/api/datasets/demo":
                run = MANAGER.create_demo(
                    str(body.get("name") or "demo_reach"),
                    int(body.get("episodes") or 8),
                    int(body.get("frames") or 40),
                )
                return self._json({"ok": True, "run": run.snapshot()})
            if path == "/api/datasets/inspect":
                run = MANAGER.inspect_dataset(str(body.get("repo_id") or ""))
                return self._json({"ok": True, "run": run.snapshot()})
            if path.startswith("/api/runs/") and path.endswith("/stop"):
                run_id = path.split("/")[3]
                if not MANAGER.get(run_id):
                    return self._error("Run not found.", 404)
                return self._json({"ok": True, "stopped": MANAGER.stop(run_id)})
            if path in {
                "/api/robot/calibrate",
                "/api/robot/record",
                "/api/robot/run",
                "/api/robot/teleoperate",
                "/api/eval",
                "/api/scripts/run",
            }:
                if path == "/api/scripts/run" and not SETTINGS.allow_scripts:
                    return self._error(
                        "The code runner is disabled. Start JRT with JRT_ALLOW_SCRIPTS=1 to enable it.",
                        403,
                    )
                if MANAGER.active() is not None:
                    return self._error("Another run is active. Stop it first.", 409)
                if path.endswith("calibrate"):
                    run = MANAGER.start_calibrate(body)
                elif path.endswith("record"):
                    run = MANAGER.start_record(body)
                elif path.endswith("teleoperate"):
                    run = MANAGER.start_teleoperate(body)
                elif path == "/api/eval":
                    run = MANAGER.start_eval(body)
                elif path == "/api/scripts/run":
                    run = MANAGER.start_script(str(body.get("name") or "script"), str(body.get("code") or ""))
                else:
                    run = MANAGER.start_rollout(body)
                return self._json({"ok": True, "run": run.snapshot()})
            if path == "/api/skills/rename":
                skill = robot.rename_skill(str(body.get("id") or ""), str(body.get("name") or ""))
                return self._json({"ok": True, "skill": skill})
            if path == "/api/skills/delete":
                robot.delete_skill(str(body.get("id") or ""))
                return self._json({"ok": True})
            return self._error("Not found.", 404)
        except Exception as exc:
            log.warning("POST %s failed: %s", path, exc)
            return self._error(str(exc), 400)
        finally:
            self._log_request(started)

    def _static(self, name: str) -> None:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            return self._error("Bad path.", 400)
        target = (STATIC / rel).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
            return self._error("Not found.", 404)
        self._send(200, target.read_bytes(), CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream"))

    # -- payloads --------------------------------------------------------
    def _state(self) -> dict:
        active = MANAGER.active()
        return {
            "ok": True,
            "version": core.VERSION,
            "env": core.env_status(),
            "datasets": core.list_datasets(),
            "skills": robot.list_skills(),
            "scripts": core.list_scripts(),
            "runs": MANAGER.list(),
            "active": active.snapshot() if active else None,
            "datasets_dir": str(core.DATASETS_DIR),
            "runs_dir": str(core.RUNS_DIR),
            "features": {"scripts": SETTINGS.allow_scripts, "auth": SETTINGS.token_required},
        }

    def _start_train(self, body: dict) -> dict:
        env = core.env_status()
        if not env.get("training_ready"):
            raise ValueError("Training packages are missing. Run: pip install -e '.[training]' inside the library folder.")
        if MANAGER.active() is not None:
            raise ValueError("Another run is active. Stop it first.")
        return {"ok": True, "run": MANAGER.start_training(body).snapshot()}


def main() -> None:
    configure(SETTINGS.log_level)
    server = ThreadingHTTPServer((SETTINGS.host, SETTINGS.port), Handler)
    server.daemon_threads = True
    log.info("JRT %s listening on http://%s:%s", core.VERSION, SETTINGS.host, SETTINGS.port)
    log.info("library: %s", core.LIBRARY_DIR)
    log.info("auth: %s  code runner: %s", "token" if SETTINGS.token_required else "off", SETTINGS.allow_scripts)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
