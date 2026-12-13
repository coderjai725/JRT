"""Core logic for JRT.

JRT does not re-implement robot learning. It calls the robot learning library
in the local library folder:

* creates real dataset folders,
* runs training with the library trainer,
* reads dataset metadata and training logs.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from .config import get_settings
from .logging_setup import log
from .robot import add_skill

SETTINGS = get_settings()
ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = SETTINGS.library_dir
DATASETS_DIR = SETTINGS.datasets_dir
RUNS_DIR = SETTINGS.runs_dir
SCRIPTS_DIR = SETTINGS.scripts_dir
PYTHON = sys.executable
IS_WINDOWS = os.name == "nt"
VERSION = "0.3.0"


@lru_cache(maxsize=1)
def git_commit() -> str:
    """Short commit of the JRT checkout, so a run records what produced it."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"

# ---------------------------------------------------------------------------
# Policy catalogue
# ---------------------------------------------------------------------------

# Extra notes for policies that people actually train first. All other policy
# types come from the library registry at runtime.
POLICY_NOTES: dict[str, dict[str, str]] = {
    "act": {
        "label": "ACT",
        "family": "Imitation learning",
        "note": "Good first choice. Small and works on CPU with a small dataset.",
        "cpu": "good",
    },
    "diffusion": {
        "label": "Diffusion Policy",
        "family": "Imitation learning",
        "note": "Smooth actions. Slower than ACT on CPU.",
        "cpu": "ok",
    },
    "vqbet": {
        "label": "VQ-BeT",
        "family": "Imitation learning",
        "note": "Fast. Good for short tasks.",
        "cpu": "ok",
    },
    "tdmpc": {
        "label": "TDMPC",
        "family": "Reinforcement learning",
        "note": "Needs a simulation environment.",
        "cpu": "ok",
    },
    "smolvla": {
        "label": "SmolVLA",
        "family": "Vision-language-action",
        "note": "Small VLA model. Use a GPU for fine-tuning.",
        "cpu": "slow",
    },
    "pi0": {
        "label": "Pi0",
        "family": "Vision-language-action",
        "note": "Large VLA model. GPU strongly recommended.",
        "cpu": "slow",
    },
    "pi0_fast": {
        "label": "Pi0 Fast",
        "family": "Vision-language-action",
        "note": "Large VLA model. GPU strongly recommended.",
        "cpu": "slow",
    },
    "groot": {
        "label": "GR00T N1.7",
        "family": "Vision-language-action",
        "note": "Large VLA model. GPU strongly recommended.",
        "cpu": "slow",
    },
    "multi_task_dit": {
        "label": "Multitask DiT",
        "family": "Imitation learning",
        "note": "Multi-task transformer policy.",
        "cpu": "slow",
    },
}

FALLBACK_POLICIES = ["act", "diffusion", "vqbet", "smolvla", "pi0", "pi0_fast", "groot"]

_policy_cache: dict[str, list[str]] = {}


def known_policies() -> list[str]:
    """Policy types registered by the installed library build."""
    if "types" in _policy_cache:
        return _policy_cache["types"]
    types: list[str] = []
    try:
        import lerobot.policies  # noqa: F401  (registers every policy type)
        from lerobot.configs.policies import PreTrainedConfig

        types = sorted(PreTrainedConfig.get_known_choices().keys())
    except Exception:
        types = []
    _policy_cache["types"] = types or FALLBACK_POLICIES
    return _policy_cache["types"]


def policy_catalog() -> list[dict]:
    items = []
    for name in known_policies():
        info = POLICY_NOTES.get(name, {})
        items.append(
            {
                "type": name,
                "label": info.get("label", name.replace("_", " ").upper()),
                "family": info.get("family", "Other"),
                "note": info.get("note", ""),
                "cpu": info.get("cpu", "unknown"),
            }
        )
    order = {"good": 0, "ok": 1, "slow": 2, "unknown": 3}
    items.sort(key=lambda item: (order.get(item["cpu"], 3), item["family"], item["type"]))
    return items


# ---------------------------------------------------------------------------
# Environment status
# ---------------------------------------------------------------------------

_status_cache: dict | None = None


def _module_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def env_status(force: bool = False) -> dict:
    global _status_cache
    if _status_cache is not None and not force:
        return _status_cache

    info: dict = {
        "python": sys.version.split()[0],
        "executable": PYTHON,
        "library_dir": str(LIBRARY_DIR),
        "library_installed": LIBRARY_DIR.is_dir(),
        "packages": {
            "engine": _module_version("lerobot"),
            "torch": _module_version("torch"),
            "accelerate": _module_version("accelerate"),
            "datasets": _module_version("datasets"),
            "trackio": _module_version("trackio"),
        },
        "device": "cpu",
        "cuda": False,
        "gpu": None,
    }
    try:
        import torch

        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["device"] = "cuda"
            info["gpu"] = torch.cuda.get_device_name(0)
        else:
            info["device"] = "cpu"
    except Exception as exc:  # pragma: no cover - torch is required for training
        info["torch_error"] = str(exc)

    info["training_ready"] = bool(info["packages"]["engine"] and info["packages"]["accelerate"])
    _status_cache = info
    return info


# ---------------------------------------------------------------------------
# Simulation environments and scripts
# ---------------------------------------------------------------------------

ENVIRONMENTS = [
    {"type": "pusht", "label": "Push-T", "note": "Small 2D pushing task. Fast to test on CPU."},
    {"type": "aloha", "label": "ALOHA", "note": "Two-arm table task. Needs the aloha extra."},
    {"type": "libero", "label": "LIBERO", "note": "Language-conditioned manipulation benchmark."},
    {"type": "metaworld", "label": "MetaWorld", "note": "Many short manipulation tasks."},
    {"type": "gym_manipulator", "label": "Gym Manipulator", "note": "Simple arm tasks built into gymnasium."},
    {"type": "robocerebra", "label": "RoboCerebra", "note": "Long-horizon manipulation benchmark."},
    {"type": "libero_plus", "label": "LIBERO Plus", "note": "Harder LIBERO variant."},
    {"type": "robocasa", "label": "RoboCasa", "note": "Kitchen scenes. Heavy install."},
    {"type": "robotwin", "label": "RoboTwin", "note": "Bimanual simulated tasks."},
    {"type": "robolab", "label": "RoboLab", "note": "RoboLab benchmark."},
    {"type": "robomme", "label": "RoboMME", "note": "Memory benchmark for manipulation."},
    {"type": "vlabench", "label": "VLABench", "note": "Vision-language-action benchmark."},
    {"type": "unitree_g1_mujoco", "label": "Unitree G1 (MuJoCo)", "note": "Humanoid in MuJoCo."},
    {"type": "isaaclab_arena", "label": "IsaacLab Arena", "note": "Needs an NVIDIA GPU."},
    {"type": "envhub", "label": "EnvHub", "note": "Load an environment from the Hugging Face Hub."},
]


def environments() -> list[dict]:
    return list(ENVIRONMENTS)


def list_scripts() -> list[dict]:
    items = []
    if SCRIPTS_DIR.is_dir():
        for path in sorted(SCRIPTS_DIR.glob("*.py")):
            items.append(
                {
                    "name": path.stem,
                    "path": str(path),
                    "size": path.stat().st_size,
                    "modified": path.stat().st_mtime,
                }
            )
    return items


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def cache_home() -> Path:
    env = os.environ.get("HF_LEROBOT_HOME")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "huggingface" / "lerobot"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _dataset_info(path: Path) -> dict | None:
    meta = path / "meta" / "info.json"
    if not meta.is_file():
        return None
    info = _read_json(meta)
    features = info.get("features", {}) or {}
    cameras = [k for k in features if k.startswith("observation.images.")]
    return {
        "repo_id": info.get("repo_id", path.name),
        "root": str(path),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "episodes": info.get("total_episodes", 0),
        "frames": info.get("total_frames", 0),
        "tasks": info.get("total_tasks", 0),
        "cameras": cameras,
        "features": sorted(features.keys()),
        "size_mb": round(_dir_size(path) / 1e6, 2),
        "local": True,
    }


def _dir_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def list_datasets() -> list[dict]:
    found: list[dict] = []
    seen: set[str] = set()

    def add(path: Path):
        info = _dataset_info(path)
        if not info:
            return
        key = str(path.resolve())
        if key in seen:
            return
        seen.add(key)
        found.append(info)

    if DATASETS_DIR.is_dir():
        for child in sorted(DATASETS_DIR.iterdir()):
            if child.is_dir():
                add(child)

    home = cache_home()
    if home.is_dir():
        for info_file in sorted(home.glob("*/meta/info.json")):
            add(info_file.parent.parent)
        for info_file in sorted(home.glob("*/*/meta/info.json")):
            add(info_file.parent.parent)

    found.sort(key=lambda item: item["repo_id"])
    return found


DEMO_FEATURES = {
    "observation.state": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
    "action": {"dtype": "float32", "shape": [2], "names": ["dx", "dy"]},
}


def _render_frame(x: float, y: float, tx: float, ty: float, size: int):
    """Draw a 96x96 RGB frame: red dot = arm, green ring = target."""
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), (14, 18, 28))
    draw = ImageDraw.Draw(img)
    for i in range(1, 4):
        v = int(14 + i * 4)
        draw.line([(0, i * size / 4), (size, i * size / 4)], fill=(v, v + 2, v + 6), width=1)
        draw.line([(i * size / 4, 0), (i * size / 4, size)], fill=(v, v + 2, v + 6), width=1)
    r = size * 0.07
    draw.ellipse(
        [tx * size - r, ty * size - r, tx * size + r, ty * size + r],
        outline=(80, 230, 160),
        width=2,
    )
    r = size * 0.05
    draw.ellipse(
        [x * size - r, y * size - r, x * size + r, y * size + r],
        fill=(255, 96, 96),
    )
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))  # CHW


def create_demo_dataset(
    name: str = "demo_reach",
    episodes: int = 8,
    frames: int = 40,
    size: int = 96,
    fps: int = 10,
    log=None,
) -> dict:
    """Write a real dataset with random target-reaching episodes.

    This gives every user a trainable dataset even when no robot is attached.
    """
    import numpy as np

    log = log or print
    name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name or "demo_reach").strip("_") or "demo_reach"
    root = DATASETS_DIR / name
    if (root / "meta").exists():
        raise ValueError(f"dataset already exists: {root}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = dict(DEMO_FEATURES)
    features["observation.images.top"] = {
        "dtype": "image",
        "shape": [3, size, size],
        "names": ["channels", "height", "width"],
    }

    rng = np.random.default_rng(0)
    episode_len = max(4, frames)
    log(f"Creating dataset '{name}' at {root}")
    log(f"episodes={episodes} frames/episode={episode_len} image={size}x{size} fps={fps}")

    ds = LeRobotDataset.create(
        repo_id=f"local/{name}",
        fps=fps,
        features=features,
        root=root,
        robot_type="sim_2d_reach",
        use_videos=False,
        image_writer_threads=4,
    )
    try:
        for ep in range(episodes):
            x, y = rng.uniform(0.15, 0.85, size=2)
            tx, ty = rng.uniform(0.15, 0.85, size=2)
            task = "move the red dot onto the green target"
            for _ in range(episode_len):
                frame = _render_frame(x, y, tx, ty, size)
                action = np.clip((np.array([tx, ty]) - np.array([x, y])) * 0.35, -0.2, 0.2)
                action = (action + rng.normal(0, 0.005, size=2)).astype(np.float32)
                ds.add_frame(
                    {
                        "observation.state": np.array([x, y], dtype=np.float32),
                        "action": action,
                        "observation.images.top": frame,
                        "task": task,
                    }
                )
                x = float(np.clip(x + action[0], 0.0, 1.0))
                y = float(np.clip(y + action[1], 0.0, 1.0))
            ds.save_episode()
            log(f"saved episode {ep + 1}/{episodes}")
    finally:
        ds.finalize()

    info = _dataset_info(root) or {}
    log(f"dataset ready: {info.get('episodes', 0)} episodes, {info.get('frames', 0)} frames")
    return info


def inspect_hf_dataset(repo_id: str, log=None) -> dict:
    """Download a dataset from the Hugging Face Hub and report it."""
    log = log or print
    repo_id = repo_id.strip()
    if not re.match(r"^[\w.\-]+/[\w.\-]+$", repo_id):
        raise ValueError("Use the form owner/dataset-name, for example your-name/my-task")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    log(f"Loading {repo_id} from the Hugging Face Hub...")
    ds = LeRobotDataset(repo_id)
    meta = ds.meta
    info = {
        "repo_id": repo_id,
        "episodes": getattr(meta, "total_episodes", None),
        "frames": getattr(meta, "total_frames", None),
        "fps": getattr(meta, "fps", None),
        "features": sorted(meta.features.keys()) if hasattr(meta, "features") else [],
        "root": str(getattr(meta, "root", "")),
    }
    log(f"episodes={info['episodes']} frames={info['frames']} fps={info['fps']}")
    log(f"features: {', '.join(info['features'])}")
    return info


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

_STEP_RE = re.compile(r"step[:=]\s*(\d[\d.,]*(?:[kKmMgG])?)(?:\s*/\s*(\d[\d.,]*(?:[kKmMgG])?))?")
_LOSS_RE = re.compile(r"loss[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_LR_RE = re.compile(r"lr[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def _num(text: str) -> float | None:
    if not text:
        return None
    mult = 1.0
    if text[-1].lower() == "k":
        mult, text = 1_000.0, text[:-1]
    elif text[-1].lower() == "m":
        mult, text = 1_000_000.0, text[:-1]
    elif text[-1].lower() == "g":
        mult, text = 1_000_000_000.0, text[:-1]
    try:
        return float(text.replace(",", "")) * mult
    except ValueError:
        return None


class Run:
    def __init__(self, run_id: str, kind: str, title: str, meta: dict | None = None):
        self.id = run_id
        self.kind = kind
        self.title = title
        self.meta = meta or {}
        self.dir = RUNS_DIR / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "train.log"
        self.status = "starting"
        self.step = 0
        self.total_steps = None
        self.loss: float | None = None
        self.lr: float | None = None
        self.metrics: list[dict] = []
        self.tail: deque[str] = deque(maxlen=1200)
        self.started = time.time()
        self.finished: float | None = None
        self.returncode: int | None = None
        self.result: dict | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self._fh = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self._proc: subprocess.Popen | None = None
        self._cancel = threading.Event()
        self.output_dir: str | None = self.meta.get("output_dir")

    # -- logging ---------------------------------------------------------
    def write(self, text: str) -> None:
        for raw in re.split(r"[\r\n]+", text):
            line = raw.rstrip()
            if not line.strip():
                continue
            with self._lock:
                self.tail.append(line)
                try:
                    if not self._fh.closed:
                        self._fh.write(line + "\n")
                        self._fh.flush()
                except ValueError:
                    pass
                self._parse(line)

    def _parse(self, line: str) -> None:
        step_match = _STEP_RE.search(line)
        if step_match:
            value = _num(step_match.group(1))
            if value is not None:
                self.step = int(value)
            total = _num(step_match.group(2)) if step_match.group(2) else None
            if total:
                self.total_steps = int(total)
        loss_match = _LOSS_RE.search(line)
        lr_match = _LR_RE.search(line)
        new_loss = _num(loss_match.group(1)) if loss_match else None
        new_lr = _num(lr_match.group(1)) if lr_match else None
        if new_loss is not None:
            self.loss = new_loss
        if new_lr is not None:
            self.lr = new_lr
        if new_loss is not None and step_match:
            point = {"step": self.step, "loss": new_loss, "t": round(time.time() - self.started, 1)}
            if new_lr is not None:
                point["lr"] = new_lr
            self.metrics.append(point)
            if len(self.metrics) > 5000:
                del self.metrics[: len(self.metrics) - 5000]

    # -- lifecycle -------------------------------------------------------
    def finish(self, status: str, returncode: int | None = None) -> None:
        with self._lock:
            if self.finished is None:
                self.finished = time.time()
            self.status = status
            if returncode is not None:
                self.returncode = returncode
            try:
                self._fh.close()
            except Exception:
                pass
            self._save_meta()
            self._write_metrics()

    def _write_manifest(self, cmd: list[str]) -> None:
        payload = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "command": cmd,
            "cwd": str(ROOT),
            "python": sys.version.split()[0],
            "executable": PYTHON,
            "platform": platform.platform(),
            "jrt_version": VERSION,
            "git_commit": git_commit(),
            "created": datetime.now(UTC).isoformat(),
            "meta": self.meta,
        }
        try:
            (self.dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("could not write manifest: %s", exc)

    def _write_metrics(self) -> None:
        payload = {
            "id": self.id,
            "status": self.status,
            "step": self.step,
            "total_steps": self.total_steps,
            "loss": self.loss,
            "lr": self.lr,
            "started": self.started,
            "finished": self.finished,
            "returncode": self.returncode,
            "metrics": self.metrics,
        }
        try:
            (self.dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _save_meta(self) -> None:
        payload = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "meta": self.meta,
            "status": self.status,
            "started": self.started,
            "finished": self.finished,
            "returncode": self.returncode,
            "output_dir": self.output_dir,
            "step": self.step,
            "total_steps": self.total_steps,
            "loss": self.loss,
            "result": self.result,
            "error": self.error,
        }
        try:
            (self.dir / "run.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def stop(self) -> bool:
        self._cancel.set()
        proc = self._proc
        if not proc or proc.poll() is not None:
            return False
        self.write("Stop requested by user.")
        try:
            if IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            else:
                proc.terminate()
        except Exception as exc:
            self.write(f"Could not stop process: {exc}")
        return True

    # -- snapshot --------------------------------------------------------
    def snapshot(self, log_lines: int = 250) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "title": self.title,
                "status": self.status,
                "step": self.step,
                "total_steps": self.total_steps,
                "loss": self.loss,
                "lr": self.lr,
                "metrics": self.metrics[-600:],
                "log": "\n".join(list(self.tail)[-log_lines:]),
                "started": self.started,
                "finished": self.finished,
                "duration": round((self.finished or time.time()) - self.started, 1),
                "returncode": self.returncode,
                "meta": self.meta,
                "output_dir": self.output_dir,
                "result": self.result,
                "error": self.error,
            }


class RunManager:
    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self.order: list[str] = []
        self._lock = threading.Lock()
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        self._load_history()

    # -- persistence -----------------------------------------------------
    def _load_history(self) -> None:
        for path in sorted(RUNS_DIR.glob("*/run.json")):
            data = _read_json(path)
            if not data.get("id"):
                continue
            run = Run.__new__(Run)
            run.id = data["id"]
            run.kind = data.get("kind", "train")
            run.title = data.get("title", data["id"])
            run.meta = data.get("meta", {})
            run.dir = path.parent
            run.log_path = path.parent / "train.log"
            run.status = data.get("status", "stopped")
            if run.status in {"running", "starting"}:
                run.status = "stopped"
            run.step = data.get("step") or 0
            run.total_steps = data.get("total_steps")
            run.loss = data.get("loss")
            run.lr = None
            run.metrics = []
            run.tail = deque(maxlen=1200)
            run.started = data.get("started") or time.time()
            run.finished = data.get("finished")
            run.returncode = data.get("returncode")
            run.result = data.get("result")
            run.error = data.get("error")
            run.output_dir = data.get("output_dir")
            run._lock = threading.Lock()
            run._fh = open(run.log_path, "a", encoding="utf-8", errors="replace")
            run._proc = None
            run._cancel = threading.Event()
            self.runs[run.id] = run
            self.order.append(run.id)

    def _new_id(self, tag: str) -> str:
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", tag.lower()).strip("-")[:30] or "run"
        run_id = f"{base}-{slug}"
        n = 2
        while run_id in self.runs:
            run_id = f"{base}-{slug}-{n}"
            n += 1
        return run_id

    def _register(self, run: Run) -> None:
        with self._lock:
            self.runs[run.id] = run
            self.order.append(run.id)

    # -- thread jobs -----------------------------------------------------
    def start_job(self, kind: str, title: str, fn, meta: dict | None = None) -> Run:
        run = Run(self._new_id(title), kind, title, meta)
        self._register(run)
        run.write(f"[jrt] {title}")
        run.status = "running"
        run._save_meta()

        def target():
            try:
                result = fn(run.write, run._cancel)
                run.result = result or {}
                run.write("[jrt] finished")
                run.finish("done")
            except Exception as exc:
                run.error = str(exc)
                run.write(f"[jrt] error: {exc}")
                run.write(traceback.format_exc())
                run.finish("failed")

        threading.Thread(target=target, name=f"job-{run.id}", daemon=True).start()
        return run

    def create_demo(self, name: str, episodes: int, frames: int) -> Run:
        def job(log, cancel):
            return create_demo_dataset(name=name, episodes=episodes, frames=frames, log=log)

        return self.start_job("dataset", f"demo dataset {name}", job, {"name": name})

    def inspect_dataset(self, repo_id: str) -> Run:
        def job(log, cancel):
            return inspect_hf_dataset(repo_id, log=log)

        return self.start_job("dataset", f"download {repo_id}", job, {"repo_id": repo_id})

    # -- training --------------------------------------------------------
    def start_training(self, config: dict) -> Run:
        policy = str(config.get("policy") or "act")
        dataset = config.get("dataset") or {}
        repo_id = str(dataset.get("repo_id") or "").strip()
        root = dataset.get("root")
        if not repo_id:
            raise ValueError("Pick a dataset first.")

        steps = max(1, int(config.get("steps") or 100))
        batch_size = max(1, int(config.get("batch_size") or 2))
        save_freq = max(1, int(config.get("save_freq") or steps))
        log_freq = max(1, int(config.get("log_freq") or 1))
        device = str(config.get("device") or "cpu")
        name = re.sub(r"[^a-zA-Z0-9_\-]", "-", str(config.get("name") or f"{policy}-{repo_id.split('/')[-1]}"))
        run_id = self._new_id(name)
        # The trainer refuses an existing output dir, so only the parent is created.
        out_dir = RUNS_DIR / run_id / "output"

        cmd = [
            PYTHON,
            "-u",
            "-m",
            "jrt.train_main",
            f"--dataset.repo_id={repo_id.rstrip('/')}",
            f"--policy.type={policy}",
            f"--policy.device={device}",
            "--policy.push_to_hub=false",
            f"--output_dir={out_dir}",
            f"--steps={steps}",
            f"--batch_size={batch_size}",
            "--num_workers=0",
            f"--save_freq={save_freq}",
            f"--log_freq={log_freq}",
            "--save_checkpoint=true",
            "--trackio.enable=false",
            "--job_name=jrt",
        ]
        if root:
            cmd.append(f"--dataset.root={root}")

        run = Run(run_id, "train", f"train {policy} on {repo_id}", {
            "policy": policy,
            "repo_id": repo_id,
            "root": root,
            "steps": steps,
            "batch_size": batch_size,
            "device": device,
            "command": cmd,
            "output_dir": str(out_dir),
        })
        if run.meta.get("root") and not Path(str(run.meta["root"])).is_dir():
            raise ValueError(f"Dataset folder not found: {run.meta['root']}")
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd, on_done=self._register_skill)

    # -- process jobs ----------------------------------------------------
    def _spawn(self, run: Run, cmd: list[str], on_done=None) -> Run:
        self._register(run)
        run.meta["cmd"] = cmd
        run._write_manifest(cmd)
        log.info("run start id=%s kind=%s", run.id, run.kind)
        run.write("[jrt] starting")
        run.write("$ " + subprocess.list2cmdline(cmd))
        run.write("")

        kwargs: dict = {
            "cwd": str(ROOT),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        }
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except Exception as exc:
            run.write(f"[jrt] could not start the process: {exc}")
            run.finish("failed")
            raise

        run._proc = proc
        run.status = "running"
        run._save_meta()

        def reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                run.write(line)
            code = proc.wait()
            run.write(f"[jrt] process exited with code {code}")
            if run.status == "stopped" or run._cancel.is_set():
                run.finish("stopped", code)
            elif code == 0:
                run.finish("done", code)
                if on_done:
                    try:
                        on_done(run)
                    except Exception as exc:
                        run.write(f"[jrt] post step failed: {exc}")
            else:
                run.finish("failed", code)

        threading.Thread(target=reader, name=f"reader-{run.id}", daemon=True).start()
        return run

    # -- robot commands --------------------------------------------------
    def start_teleoperate(self, cfg: dict) -> Run:
        robot_args = self._robot_args(cfg)
        teleop_type = str(cfg.get("teleop_type") or "").strip()
        teleop_port = str(cfg.get("teleop_port") or "").strip()
        if not teleop_type or not teleop_port:
            raise ValueError("Set the leader arm type and port.")
        fps = int(cfg.get("fps") or 60)
        cmd = [
            PYTHON,
            "-u",
            "-m",
            "lerobot.scripts.lerobot_teleoperate",
            *robot_args,
            f"--teleop.type={teleop_type}",
            f"--teleop.port={teleop_port}",
            f"--teleop.id={str(cfg.get('teleop_id') or 'jrt_leader')}",
            f"--fps={fps}",
        ]
        run = Run(self._new_id("teleoperate"), "robot", f"move {cfg.get('robot_type')} by hand", {
            "command": cmd,
            "robot_type": cfg.get("robot_type"),
            "port": cfg.get("port"),
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    def start_eval(self, cfg: dict) -> Run:
        policy_path = str(cfg.get("policy_path") or "").strip()
        env_type = str(cfg.get("env_type") or "").strip()
        if not policy_path:
            raise ValueError("Pick a trained skill first.")
        if not Path(policy_path).exists():
            raise ValueError(f"Policy folder not found: {policy_path}")
        if not env_type:
            raise ValueError("Pick a simulation environment.")
        episodes = max(1, int(cfg.get("eval_episodes") or cfg.get("episodes") or 1))
        task = str(cfg.get("task") or "").strip()
        cmd = [
            PYTHON,
            "-u",
            "-m",
            "lerobot.scripts.lerobot_eval",
            f"--policy.path={policy_path}",
            f"--policy.device={str(cfg.get('device') or 'cpu')}",
            f"--env.type={env_type}",
            f"--eval.n_episodes={episodes}",
        ]
        if task:
            cmd.append(f"--env.task={task}")
        run = Run(self._new_id(f"eval-{env_type}"), "env", f"test skill in {env_type}", {
            "command": cmd,
            "policy_path": policy_path,
            "env_type": env_type,
            "episodes": episodes,
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    # -- python scripts ---------------------------------------------------
    def start_script(self, name: str, code: str) -> Run:
        name = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(name or "script")).strip("_") or "script"
        if not code.strip():
            raise ValueError("Write some Python code first.")
        SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        path = SCRIPTS_DIR / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        cmd = [PYTHON, "-u", str(path)]
        run = Run(self._new_id(f"script-{name}"), "script", f"script {name}.py", {
            "command": cmd,
            "path": str(path),
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    # -- robot commands --------------------------------------------------
    def _robot_args(self, cfg: dict) -> list[str]:
        robot_type = str(cfg.get("robot_type") or "").strip()
        port = str(cfg.get("port") or "").strip()
        if not robot_type:
            raise ValueError("Pick a robot type.")
        if not port:
            raise ValueError("Set the serial port of the robot, for example COM5.")
        args = [f"--robot.type={robot_type}", f"--robot.port={port}"]
        robot_id = str(cfg.get("robot_id") or "jrt_arm").strip()
        args.append(f"--robot.id={robot_id}")
        cameras = cfg.get("cameras")
        if cameras:
            if isinstance(cameras, str):
                cameras = cameras.strip()
            else:
                cameras = json.dumps(cameras)
            if cameras:
                json.loads(cameras)  # fail early on bad JSON
                args.append(f"--robot.cameras={cameras}")
        return args

    def start_calibrate(self, cfg: dict) -> Run:
        robot_args = self._robot_args(cfg)
        cmd = [PYTHON, "-u", "-m", "lerobot.scripts.lerobot_calibrate", *robot_args]
        run = Run(self._new_id("calibrate"), "robot", f"calibrate {cfg.get('robot_type')}", {
            "command": cmd,
            "robot_type": cfg.get("robot_type"),
            "port": cfg.get("port"),
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    def start_record(self, cfg: dict) -> Run:
        robot_args = self._robot_args(cfg)
        repo_id = str(cfg.get("repo_id") or "").strip()
        task = str(cfg.get("task") or "").strip()
        if not repo_id or "/" not in repo_id:
            raise ValueError("Dataset name must look like your-name/my-task.")
        if not task:
            raise ValueError("Describe the task, for example: pick the cup and put it in the box.")

        name = repo_id.split("/")[-1]
        root = DATASETS_DIR / name
        if root.exists():
            raise ValueError(f"Dataset folder already exists: {root}")

        teleop_type = str(cfg.get("teleop_type") or "").strip()
        teleop_port = str(cfg.get("teleop_port") or "").strip()
        if not teleop_type or not teleop_port:
            raise ValueError("Set the leader arm type and port. Recording needs a leader arm.")

        episodes = max(1, int(cfg.get("record_episodes") or cfg.get("episodes") or 5))
        episode_time = float(cfg.get("episode_time_s") or 30)
        reset_time = float(cfg.get("reset_time_s") or 15)
        fps = int(cfg.get("fps") or 30)

        cmd = [
            PYTHON,
            "-u",
            "-m",
            "lerobot.scripts.lerobot_record",
            *robot_args,
            f"--teleop.type={teleop_type}",
            f"--teleop.port={teleop_port}",
            f"--teleop.id={str(cfg.get('teleop_id') or 'jrt_leader')}",
            f"--dataset.repo_id={repo_id}",
            f"--dataset.single_task={task}",
            f"--dataset.root={root}",
            "--dataset.no_stamp=true",
            f"--dataset.num_episodes={episodes}",
            f"--dataset.episode_time_s={episode_time}",
            f"--dataset.reset_time_s={reset_time}",
            f"--dataset.fps={fps}",
            "--dataset.push_to_hub=false",
            "--dataset.video=true",
        ]
        run = Run(self._new_id(f"record-{name}"), "robot", f"record {repo_id}", {
            "command": cmd,
            "repo_id": repo_id,
            "root": str(root),
            "episodes": episodes,
            "task": task,
            "robot_type": cfg.get("robot_type"),
            "port": cfg.get("port"),
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    def start_rollout(self, cfg: dict) -> Run:
        policy_path = str(cfg.get("policy_path") or "").strip()
        if not policy_path:
            raise ValueError("Pick a trained skill first.")
        if not Path(policy_path).exists():
            raise ValueError(f"Policy folder not found: {policy_path}")
        robot_args = self._robot_args(cfg)
        duration = float(cfg.get("duration") or 60)
        fps = int(cfg.get("fps") or 30)
        device = str(cfg.get("device") or "cpu")

        cmd = [
            PYTHON,
            "-u",
            "-m",
            "lerobot.scripts.lerobot_rollout",
            f"--policy.path={policy_path}",
            f"--policy.device={device}",
            *robot_args,
            f"--duration={duration}",
            f"--fps={fps}",
            "--display_data=false",
        ]
        task = str(cfg.get("task") or "").strip()
        if task:
            cmd.append(f"--task={task}")

        run = Run(self._new_id("run-skill"), "robot", f"run skill on {cfg.get('robot_type')}", {
            "command": cmd,
            "policy_path": policy_path,
            "duration": duration,
            "robot_type": cfg.get("robot_type"),
            "port": cfg.get("port"),
        })
        run.meta["cmd"] = cmd
        return self._spawn(run, cmd)

    def _register_skill(self, run: Run) -> None:
        """Store a finished training run as a skill in the local skill library."""
        out = run.output_dir
        if not out:
            return
        checkpoints = Path(out) / "checkpoints"
        if not checkpoints.is_dir():
            return
        steps = [p for p in checkpoints.iterdir() if p.is_dir() and p.name.isdigit()]
        if not steps:
            return
        latest = max(steps, key=lambda p: int(p.name))
        policy_dir = latest / "pretrained_model"
        path = policy_dir if policy_dir.is_dir() else latest
        add_skill(
            {
                "name": str(run.meta.get("policy") or "skill").upper() + " · " + Path(str(run.meta.get("repo_id"))).name,
                "path": str(path),
                "policy": run.meta.get("policy"),
                "repo_id": run.meta.get("repo_id"),
                "steps": run.meta.get("steps"),
                "loss": run.loss,
                "run_id": run.id,
            }
        )
        run.write(f"[jrt] skill saved: {path}")

    def stop(self, run_id: str) -> bool:
        run = self.runs.get(run_id)
        if not run:
            return False
        stopped = run.stop()
        if not stopped and run.status in {"running", "starting"}:
            if run._proc is None:
                run.write("[jrt] job has no process to stop")
        return stopped

    def get(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    def list(self, limit: int = 20) -> list[dict]:
        items = []
        for run_id in reversed(self.order[-limit:]):
            run = self.runs.get(run_id)
            if not run:
                continue
            items.append(
                {
                    "id": run.id,
                    "kind": run.kind,
                    "title": run.title,
                    "status": run.status,
                    "step": run.step,
                    "total_steps": run.total_steps,
                    "loss": run.loss,
                    "started": run.started,
                    "duration": round((run.finished or time.time()) - run.started, 1),
                    "output_dir": run.output_dir,
                }
            )
        return items

    def active(self) -> Run | None:
        for run_id in reversed(self.order):
            run = self.runs.get(run_id)
            if run and run.status in {"starting", "running"}:
                return run
        return None
