"""Start JRT:  python run.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from jrt.server import main  # noqa: E402

if __name__ == "__main__":
    os.chdir(ROOT)
    main()
