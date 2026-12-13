"""Training entry point.

The trainer points `checkpoints/last` at the newest checkpoint with a symlink.
On Windows a symlink needs the "Developer Mode" privilege or an admin shell, so
a finished run dies at the very last step with WinError 1314. This wrapper keeps
the real trainer and replaces only that link step:

* it tries the normal symlink first,
* it falls back to a directory junction (`mklink /J`), which needs no privilege.

Every command line flag is passed to the trainer unchanged.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _remove_link(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.exists() and os.name == "nt" and os.path.isjunction(path):
        os.rmdir(path)
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def safe_update_last_checkpoint(checkpoint_dir) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    last = checkpoint_dir.parent / "last"
    _remove_link(last)
    target = checkpoint_dir.relative_to(checkpoint_dir.parent)
    try:
        last.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        pass
    if os.name != "nt":
        raise
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(last), str(checkpoint_dir)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.stderr.write(
            "Could not create the 'last' checkpoint link: "
            f"{result.stdout.strip()} {result.stderr.strip()}\n"
        )
        raise OSError("checkpoint link failed")


def main() -> None:
    import lerobot.common.train_utils as train_utils

    train_utils.update_last_checkpoint = safe_update_last_checkpoint

    import lerobot.scripts.lerobot_train as trainer

    trainer.update_last_checkpoint = safe_update_last_checkpoint
    trainer.main()


if __name__ == "__main__":
    main()
