"""HTTP server for JRT (stdlib only)."""

from __future__ import annotations

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import core, robot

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


class Handler(BaseHTTPRequestHandler):
    server_version = "JRT/0.2"
    protocol_version = "HTTP/1.1"

    # -- helpers ---------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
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
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Bad JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object.")
        return payload

    def log_message(self, fmt, *args):  # keep the console readable
        if self.path.startswith("/api/"):
            sys.stderr.write(f"{self.address_string()} - {fmt % args}\n")

    # -- routes ----------------------------------------------------------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in {"/", "/index.html"}:
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/") :])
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

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/train":
                body = self._read_json()
                return self._json(self._start_train(body))
            if path == "/api/datasets/demo":
                body = self._read_json()
                run = MANAGER.create_demo(
                    str(body.get("name") or "demo_reach"),
                    int(body.get("episodes") or 8),
                    int(body.get("frames") or 40),
                )
                return self._json({"ok": True, "run": run.snapshot()})
            if path == "/api/datasets/inspect":
                body = self._read_json()
                run = MANAGER.inspect_dataset(str(body.get("repo_id") or ""))
                return self._json({"ok": True, "run": run.snapshot()})
            if path.startswith("/api/runs/") and path.endswith("/stop"):
                run_id = path.split("/")[3]
                if not MANAGER.get(run_id):
                    return self._error("Run not found.", 404)
                stopped = MANAGER.stop(run_id)
                return self._json({"ok": True, "stopped": stopped})
            if path in {"/api/robot/calibrate", "/api/robot/record", "/api/robot/run", "/api/robot/teleoperate", "/api/eval", "/api/scripts/run"}:
                body = self._read_json()
                if MANAGER.active() is not None:
                    raise ValueError("Another run is active. Stop it first.")
                if path.endswith("calibrate"):
                    run = MANAGER.start_calibrate(body)
                elif path.endswith("record"):
                    run = MANAGER.start_record(body)
                elif path.endswith("teleoperate"):
                    run = MANAGER.start_teleoperate(body)
                elif path.endswith("/run") and "scripts" in path:
                    run = MANAGER.start_script(str(body.get("name") or "script"), str(body.get("code") or ""))
                elif path == "/api/eval":
                    run = MANAGER.start_eval(body)
                else:
                    run = MANAGER.start_rollout(body)
                return self._json({"ok": True, "run": run.snapshot()})
            if path == "/api/skills/rename":
                body = self._read_json()
                skill = robot.rename_skill(str(body.get("id") or ""), str(body.get("name") or ""))
                return self._json({"ok": True, "skill": skill})
            if path == "/api/skills/delete":
                body = self._read_json()
                robot.delete_skill(str(body.get("id") or ""))
                return self._json({"ok": True})
            return self._error("Not found.", 404)
        except Exception as exc:
            traceback.print_exc()
            return self._error(str(exc), 400)

    def _static(self, name: str) -> None:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            return self._error("Bad path.", 400)
        target = (STATIC / rel).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
            return self._error("Not found.", 404)
        data = target.read_bytes()
        self._send(200, data, CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream"))

    # -- payloads --------------------------------------------------------
    def _state(self) -> dict:
        active = MANAGER.active()
        local = core.list_datasets()
        return {
            "ok": True,
            "env": core.env_status(),
            "datasets": local,
            "skills": robot.list_skills(),
            "scripts": core.list_scripts(),
            "runs": MANAGER.list(),
            "active": active.snapshot() if active else None,
            "datasets_dir": str(core.DATASETS_DIR),
            "runs_dir": str(core.RUNS_DIR),
        }

    def _start_train(self, body: dict) -> dict:
        env = core.env_status()
        if not env.get("training_ready"):
            raise ValueError("Training packages are missing. Run: pip install -e \".[training]\" inside the library folder.")
        if MANAGER.active() is not None:
            raise ValueError("Another run is active. Stop it first.")
        run = MANAGER.start_training(body)
        return {"ok": True, "run": run.snapshot()}


def main() -> None:
    host = os.environ.get("JRT_HOST", "127.0.0.1")
    port = int(os.environ.get("JRT_PORT", "7860"))
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"JRT running at http://{host}:{port}")
    print(f"library folder: {core.LIBRARY_DIR}")
    print(f"datasets: {core.DATASETS_DIR}   runs: {core.RUNS_DIR}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
