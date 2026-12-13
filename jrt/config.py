"""Runtime settings for JRT.

Settings come from environment variables, so the same code runs on a laptop and
on a lab workstation without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    token: str | None
    allow_scripts: bool
    library_dir: Path
    datasets_dir: Path
    runs_dir: Path
    scripts_dir: Path
    skills_file: Path
    log_level: str

    @property
    def token_required(self) -> bool:
        return bool(self.token)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    root = ROOT
    return Settings(
        host=os.environ.get("JRT_HOST", "127.0.0.1"),
        port=int(os.environ.get("JRT_PORT", "7860")),
        token=(os.environ.get("JRT_TOKEN") or "").strip() or None,
        allow_scripts=_flag("JRT_ALLOW_SCRIPTS", False),
        library_dir=Path(os.environ.get("JRT_LIBRARY") or root / "lerobot"),
        datasets_dir=root / "datasets",
        runs_dir=root / "runs",
        scripts_dir=root / "scripts",
        skills_file=root / "skills.json",
        log_level=os.environ.get("JRT_LOG_LEVEL", "INFO").upper(),
    )
