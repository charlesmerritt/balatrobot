"""Telling one process from another that got its number later."""

from __future__ import annotations

from pathlib import Path


def process_born(pid: int) -> int | None:
    """When a process started, in clock ticks since the computer did; None where /proc doesn't say."""
    try:
        after_name = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        return int(after_name[19])
    except (OSError, IndexError, ValueError):
        return None
