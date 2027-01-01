"""Keeping processes apart: which one a number belongs to, and one at a time where two would clash."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO


def hold(path: Path) -> IO | None:
    """Take a lock file until it is closed or the process ends, however it ends. None if it is taken."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def process_born(pid: int) -> int | None:
    """When a process started, in clock ticks since the computer did; None where /proc doesn't say."""
    try:
        after_name = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return int(after_name[19])
    except (OSError, IndexError, ValueError):
        return None
