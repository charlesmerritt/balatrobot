"""Training dashboard: a local web page tracking PPO runs while they train headless.

`scripts/dashboard.py` serves it with its control panel; `scripts/train.py --dashboard PORT` also serves it
read-only from a trainer (off by default).
"""

from .data import RunStore
from .server import make_server, serve_in_thread

__all__ = ["RunStore", "make_server", "serve_in_thread"]
