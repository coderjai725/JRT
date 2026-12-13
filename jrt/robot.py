"""Robot discovery and the local skill library.

The skill library is JRT's memory: every finished training run that saved a
checkpoint becomes a named skill with its policy folder, so the robot can load
it again later without training.
"""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_FILE = ROOT / "skills.json"

ROBOT_NOTES = {
    "so101_follower": {"label": "SO-101 follower", "teleop": "so101_leader", "level": "easy"},
    "so100_follower": {"label": "SO-100 follower", "teleop": "so100_leader", "level": "easy"},
    "koch_follower": {"label": "Koch follower", "teleop": "koch_leader", "level": "medium"},
    "omx_follower": {"label": "OMX follower", "teleop": "omx_leader", "level": "medium"},
    "bi_so_follower": {"label": "Bi SO follower", "teleop": "bi_so_leader", "level": "medium"},
    "lekiwi": {"label": "LeKiwi mobile base", "teleop": "keyboard", "level": "medium"},
    "hope_jr_arm": {"label": "HopeJR arm", "teleop": "homunculus_arm", "level": "hard"},
    "yam_follower": {"label": "YAM follower", "teleop": "yam_leader", "level": "hard"},
    "unitree_g1": {"label": "Unitree G1 humanoid", "teleop": "unitree_g1", "level": "hard"},
    "sim": {"label": "Simulation (no hardware)", "teleop": "", "level": "easy"},
}

FALLBACK_ROBOTS = [
    "so101_follower",
    "so100_follower",
    "koch_follower",
    "omx_follower",
    "bi_so_follower",
    "lekiwi",
    "hope_jr_arm",
    "yam_follower",
    "unitree_g1",
]
FALLBACK_TELEOPS = [
    "so101_leader",
    "so100_leader",
    "koch_leader",
    "omx_leader",
    "bi_so_leader",
    "keyboard",
    "gamepad",
]

_robot_cache: dict[str, list[str]] = {}
_teleop_cache: dict[str, list[str]] = {}
_import_errors: list[str] = []


def _import_configs(package: str) -> None:
    module = importlib.import_module(f"lerobot.{package}")
    for found in pkgutil.iter_modules(module.__path__):
        name = found.name
        if name in {"config", "robot", "utils", "teleoperator", "__init__"}:
            continue
        for candidate in (
            f"lerobot.{package}.{name}.config_{name}",
            f"lerobot.{package}.{name}",
            f"lerobot.{package}.{name}.config",
        ):
            try:
                importlib.import_module(candidate)
                break
            except ModuleNotFoundError:
                continue
            except Exception as exc:
                message = f"{name}: {type(exc).__name__}: {exc}"
                if message not in _import_errors:
                    _import_errors.append(message)
                break


def driver_errors() -> list[str]:
    known_robots()
    known_teleoperators()
    return list(_import_errors)


def known_robots() -> list[str]:
    if not _robot_cache.get("v"):
        try:
            _import_configs("robots")
            from lerobot.robots.config import RobotConfig

            _robot_cache["v"] = sorted(RobotConfig.get_known_choices()) or FALLBACK_ROBOTS
        except Exception as exc:
            _import_errors.append(f"robots: {type(exc).__name__}: {exc}")
            _robot_cache["v"] = FALLBACK_ROBOTS
    return _robot_cache["v"]


def known_teleoperators() -> list[str]:
    if not _teleop_cache.get("v"):
        try:
            _import_configs("teleoperators")
            from lerobot.teleoperators.config import TeleoperatorConfig

            _teleop_cache["v"] = sorted(TeleoperatorConfig.get_known_choices()) or FALLBACK_TELEOPS
        except Exception as exc:
            _import_errors.append(f"teleoperators: {type(exc).__name__}: {exc}")
            _teleop_cache["v"] = FALLBACK_TELEOPS
    return _teleop_cache["v"]


def serial_ports() -> list[dict]:
    ports: list[dict] = []
    try:
        from serial.tools import list_ports as serial_list

        for port in serial_list.comports():
            ports.append({"device": port.device, "description": port.description or ""})
    except Exception:
        pass
    return ports


def robot_catalog() -> dict:
    robots = []
    for name in known_robots():
        info = ROBOT_NOTES.get(name, {})
        robots.append(
            {
                "type": name,
                "label": info.get("label", name.replace("_", " ")),
                "teleop": info.get("teleop", ""),
                "level": info.get("level", "unknown"),
            }
        )
    order = {"easy": 0, "medium": 1, "hard": 2, "unknown": 3}
    ranks = {name: index for index, name in enumerate(ROBOT_NOTES)}
    robots.sort(key=lambda item: (order.get(item["level"], 3), ranks.get(item["type"], 99), item["label"]))
    return {
        "robots": robots,
        "teleoperators": known_teleoperators(),
        "ports": serial_ports(),
        "errors": driver_errors(),
    }


# ---------------------------------------------------------------------------
# Skill library (JRT memory)
# ---------------------------------------------------------------------------


def _read() -> list[dict]:
    if not SKILLS_FILE.is_file():
        return []
    try:
        data = json.loads(SKILLS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []
    return data if isinstance(data, list) else []


def _write(skills: list[dict]) -> None:
    SKILLS_FILE.write_text(json.dumps(skills, indent=2), encoding="utf-8")


def list_skills() -> list[dict]:
    skills = _read()
    for skill in skills:
        skill["exists"] = Path(str(skill.get("path", ""))).exists()
    skills.sort(key=lambda item: item.get("created", 0), reverse=True)
    return skills


def add_skill(payload: dict) -> dict:
    skills = _read()
    path = str(payload.get("path") or "")
    for skill in skills:
        if skill.get("path") == path:
            return skill
    skill = {
        "id": f"skill-{int(time.time() * 1000)}",
        "name": payload.get("name") or "skill",
        "path": path,
        "policy": payload.get("policy"),
        "repo_id": payload.get("repo_id"),
        "steps": payload.get("steps"),
        "loss": payload.get("loss"),
        "run_id": payload.get("run_id"),
        "created": time.time(),
    }
    skills.append(skill)
    _write(skills)
    return skill


def rename_skill(skill_id: str, name: str) -> dict:
    skills = _read()
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        raise ValueError("Skill name cannot be empty.")
    for skill in skills:
        if skill.get("id") == skill_id:
            skill["name"] = name
            _write(skills)
            return skill
    raise ValueError("Skill not found.")


def delete_skill(skill_id: str) -> None:
    skills = [s for s in _read() if s.get("id") != skill_id]
    _write(skills)


def get_skill(skill_id: str) -> dict | None:
    for skill in _read():
        if skill.get("id") == skill_id:
            return skill
    return None


def code_snippet(skill: dict | None, dataset_root: str | None = None) -> dict:
    """Return real code a user can copy: load the policy, inspect the dataset."""
    policy_path = (skill or {}).get("path") or "runs/<run-id>/output/checkpoints/000200/pretrained_model"
    policy_type = (skill or {}).get("policy") or "act"
    root = dataset_root or "datasets/<name>"
    # Python code and CLI flags both read better with forward slashes on Windows.
    policy_path = str(policy_path).replace("\\", "/")
    root = str(root).replace("\\", "/")

    deploy = "\n".join(
        [
            "# Run this skill on the robot (real hardware)",
            "lerobot-rollout \\",
            f"  --policy.path={policy_path} \\",
            "  --policy.device=cpu \\",
            "  --robot.type=so101_follower \\",
            "  --robot.port=COM5 \\",
            "  --robot.id=jrt_arm \\",
            "  --duration=60",
        ]
    )
    repo_id = (skill or {}).get("repo_id") or "your-name/my-task"
    load = "\n".join(
        [
            "import torch",
            "import lerobot.policies  # noqa: F401  registers policy types",
            "from lerobot.configs.policies import PreTrainedConfig",
            "from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata",
            "from lerobot.policies.factory import make_policy, make_pre_post_processors",
            "",
            f'path = "{policy_path}"',
            f'meta = LeRobotDatasetMetadata("{repo_id}", root="{root}")',
            "cfg = PreTrainedConfig.from_pretrained(path)",
            'cfg.device = "cpu"',
            "policy = make_policy(cfg, ds_meta=meta)",
            "policy.eval()",
            "pre, post = make_pre_post_processors(cfg, pretrained_path=cfg.pretrained_path)",
            "",
            "# one observation in the same shape as the recording",
            'obs = {k: torch.zeros(f["shape"]) for k, f in meta.features.items() if k.startswith("observation.")}',
            "with torch.no_grad():",
            "    action = post(policy.select_action(pre(obs)))",
            "print(action)",
        ]
    )
    data = "\n".join(
        [
            "from lerobot.datasets.lerobot_dataset import LeRobotDataset",
            "",
            f'ds = LeRobotDataset("{(skill or {}).get("repo_id") or "your-name/my-task"}")',
            'frame = ds[0]  # decodes video and state for one timestep',
            'print(frame["observation.state"].shape, frame["action"].shape)',
            f"# local copy: {root}",
        ]
    )
    return {"deploy": deploy, "load": load, "data": data, "policy_type": policy_type}
