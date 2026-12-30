"""Launch and supervise native (Linux LOVE + liblovely) Balatro instances.

Each instance gets its own port and its own XDG_DATA_HOME, so save files and
profiles never collide, and killing one process never touches the others
(unlike Proton, where wineserver -k takes down every instance in a prefix).

Runtime layout (built once, see bot/README.md):

    ~/.local/share/balatrobot-native/
        game/      extracted Balatro.exe archive (main.lua, ...)
        love/      extracted LOVE 11.5 AppImage (bin/love, lib/)
        lovely/    liblovely.so (lovely-injector v0.9.0)
        mods/      smods/, balatrobot -> repo, bb_unlock_all/
        profile/   template save dir (settings.jkr, 1/)
        inst/<n>/  per-instance data + logs (created here)
"""

import itertools
import os
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from balatro_rl.client import Client

RUNTIME = Path.home() / ".local/share/balatrobot-native"

# The game's server closes every connection itself, leaving its port full of
# TIME_WAIT sockets that make a restart on the same port fail to bind for ~60s.
# So every (re)start takes a fresh port from a rotating range.
_PORT_RANGE = range(14000, 16000)
_port_cycle = itertools.cycle(_PORT_RANGE)
_port_lock = threading.Lock()


def _port_is_clean(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def set_port_range(lo: int, hi: int) -> None:
    """Use ports [lo, hi) in this process. Separate *processes* must use
    disjoint ranges: each has its own cycle, so they would otherwise race for
    the same free port."""
    global _PORT_RANGE, _port_cycle
    with _port_lock:
        _PORT_RANGE = range(lo, hi)
        _port_cycle = itertools.cycle(_PORT_RANGE)


def allocate_port() -> int:
    with _port_lock:
        for _ in range(len(_PORT_RANGE)):
            port = next(_port_cycle)
            if _port_is_clean(port):
                return port
    raise RuntimeError("no free port in range")


def inst_name(prefix: str, run: str, k: int, width: int = 8) -> str:
    """Instance directory name for worker k of a run: a readable prefix of the
    run name plus a hash of all of it, so two runs whose names share a
    prefix never share a profile directory or a game log."""
    import hashlib

    return f"{prefix}{run[:width]}{hashlib.sha1(run.encode()).hexdigest()[:4]}{k}"


@dataclass
class NativeInstance:
    name: str
    runtime: Path = RUNTIME
    fast: bool = True
    headless: bool = True
    # src/lua/utils/runtime.lua (HANDOFF gotcha 17): drop the per-frame LONG DT print and
    # block in socket.select while idle instead of spinning at 100% CPU.
    # Off by default so older experiments stay comparable; --speed turns on.
    quiet_dt: bool = False
    idle_sleep: float = 0.0
    # Headless instances never draw, but the mod's minimize / 1x1 / off-screen
    # calls are ignored on Wayland, so each one still mapped an empty floating
    # window (and a restarted one popped up on the current workspace). SDL's
    # offscreen video driver creates no window at all and needs no display.
    offscreen: bool = True
    port: int = 0
    proc: subprocess.Popen | None = field(default=None, repr=False)

    @property
    def inst_dir(self) -> Path:
        return self.runtime / "inst" / self.name

    @property
    def log_path(self) -> Path:
        return self.inst_dir / "game.log"

    def _prepare_dirs(self) -> None:
        save_dir = self.inst_dir / "data/love/game"
        if not (save_dir / "settings.jkr").exists():
            save_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.runtime / "profile", save_dir, dirs_exist_ok=True)

    def env(self) -> dict[str, str]:
        """Environment of the game process (for `self.port`)."""
        env = os.environ.copy()
        env.update(
            {
                "LD_LIBRARY_PATH": str(self.runtime / "love/lib"),
                "LD_PRELOAD": str(self.runtime / "lovely/liblovely.so"),
                "XDG_DATA_HOME": str(self.inst_dir / "data"),
                "BALATROBOT_PORT": str(self.port),
                "BALATROBOT_HEADLESS": "1" if self.headless else "0",
                "BALATROBOT_FAST": "1" if self.fast else "0",
                "SDL_AUDIODRIVER": "dummy",
                # Window class for the desktop's window rules: a game that does
                # open a window (watch.py, --watch) lands on a hidden
                # workspace instead of the one in use. Bundled SDL2 runs on
                # XWayland and reads only the X11 variable.
                "SDL_VIDEO_X11_WMCLASS": "balatrobot",
            }
        )
        if self.quiet_dt:
            env["BALATROBOT_QUIET_DT"] = "1"
        if self.idle_sleep > 0:
            env["BALATROBOT_IDLE_SLEEP"] = str(self.idle_sleep)
        if self.headless and self.offscreen:
            env["SDL_VIDEODRIVER"] = "offscreen"
        return env

    def start(self, health_timeout: float = 60.0) -> None:
        if self.alive():
            raise RuntimeError(f"instance {self.name} already running")
        self._prepare_dirs()
        self.port = allocate_port()
        env = self.env()
        self._rotate_logs()
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(
                [
                    str(self.runtime / "love/bin/love"),
                    str(self.runtime / "game"),
                    "--mod-dir",
                    str(self.runtime / "mods"),
                ],
                cwd=self.runtime / "game",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        client = Client(self.port, timeout=2.0)
        deadline = time.monotonic() + health_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"instance {self.name} exited early; see {self.log_path}"
                )
            if client.healthy():
                client.close()
                # health answers before the main menu is fully built; a
                # `start` sent in that window fails (see Client.new_run).
                time.sleep(1.5)
                return
            time.sleep(0.25)
        self.stop()
        raise RuntimeError(f"instance {self.name} not healthy; see {self.log_path}")

    def _rotate_logs(self, keep: int = 3) -> None:
        """Keep the last `keep` logs as game.log.1 (newest) .. game.log.<keep>: a
        restart after an infra failure would otherwise overwrite the only trace of it."""
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            return
        for i in range(keep - 1, 0, -1):
            older = self.log_path.with_name(f"game.log.{i}")
            if older.exists():
                older.replace(self.log_path.with_name(f"game.log.{i + 1}"))
        self.log_path.replace(self.log_path.with_name("game.log.1"))

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def restart(self) -> None:
        self.stop()
        self.start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


def make_pool(n: int, prefix: str = "w") -> list[NativeInstance]:
    return [NativeInstance(name=f"{prefix}{i}") for i in range(n)]
