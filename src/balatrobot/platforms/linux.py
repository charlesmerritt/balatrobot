"""Linux platform launcher (Steam/Proton)."""

import asyncio
import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

from balatrobot.config import Config
from balatrobot.platforms.base import BaseLauncher

BALATRO_APP_ID = "2379780"


def _detect_steam_root() -> Path | None:
    """Detect the Steam installation directory."""
    home = Path.home()
    candidates = [
        home / ".local/share/Steam",
        home / ".steam/steam",
    ]
    for p in candidates:
        if (p / "steamapps").is_dir():
            return p
    return None


def _detect_proton_path(steam_root: Path) -> Path | None:
    """Find the first available Proton executable."""
    common = steam_root / "steamapps/common"
    if not common.is_dir():
        return None
    for d in sorted(common.iterdir()):
        proton = d / "proton"
        if proton.is_file() and "proton" in d.name.lower():
            return proton
    return None


def _detect_compat_data_path(steam_root: Path) -> Path | None:
    """Detect the Steam compatibility data directory for Balatro."""
    p = steam_root / f"steamapps/compatdata/{BALATRO_APP_ID}"
    return p if p.is_dir() else None


class LinuxLauncher(BaseLauncher):
    """Linux-specific Balatro launcher via Steam/Proton."""

    def validate_paths(self, config: Config) -> None:
        """Validate paths, auto-detect Steam/Proton/Balatro paths."""
        # Proton needs a display server to render the game window
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            raise RuntimeError(
                "No display server found. "
                "Set DISPLAY or WAYLAND_DISPLAY in your environment."
            )

        steam_root = _detect_steam_root()
        if not steam_root:
            raise RuntimeError(
                "Steam installation not found. "
                "Searched: ~/.local/share/Steam, ~/.steam/steam"
            )

        # Balatro game directory
        if config.balatro_path is None:
            candidate = steam_root / "steamapps/common/Balatro"
            if candidate.is_dir():
                config.balatro_path = str(candidate)

        if config.balatro_path is None:
            raise RuntimeError(
                "Balatro game directory not found under Steam root. "
                "Set --balatro-path or BALATROBOT_BALATRO_PATH."
            )

        balatro = Path(config.balatro_path)
        if not balatro.is_dir() or not (balatro / "Balatro.exe").is_file():
            raise RuntimeError(f"Balatro game directory not found: {balatro}")

        # Lovely (version.dll)
        if config.lovely_path is None:
            candidate = balatro / "version.dll"
            if candidate.is_file():
                config.lovely_path = str(candidate)

        if config.lovely_path is None:
            raise RuntimeError(
                "lovely-injector version.dll not found. "
                "Set --lovely-path or BALATROBOT_LOVELY_PATH."
            )

        # Proton executable
        if config.love_path is None:
            detected = _detect_proton_path(steam_root)
            if detected:
                config.love_path = str(detected)

        if config.love_path is None:
            raise RuntimeError(
                "Proton executable not found. Set --love-path or BALATROBOT_LOVE_PATH."
            )

    def build_env(self, config: Config) -> dict[str, str]:
        """Build environment with Proton-required variables."""
        env = os.environ.copy()
        env["WINEDLLOVERRIDES"] = "version=n,b"
        # Wine names the window class steam_app_<SteamAppId> (steam_proton
        # when unset, shared with any Proton game run outside Steam). A fixed
        # non-numeric id gives game windows their own class for window rules
        # and keeps them clear of rules for real Steam games (steam_app_<digits>).
        env.setdefault("SteamAppId", "balatrobot")

        # Don't override user-set env vars (e.g. custom Wine prefix, Proton version)
        steam_root = _detect_steam_root()
        if steam_root and "STEAM_COMPAT_CLIENT_INSTALL_PATH" not in env:
            env["STEAM_COMPAT_CLIENT_INSTALL_PATH"] = str(steam_root)
        if "STEAM_COMPAT_DATA_PATH" not in env:
            compat_data = _detect_compat_data_path(steam_root) if steam_root else None
            if compat_data:
                env["STEAM_COMPAT_DATA_PATH"] = str(compat_data)

        env.update(config.to_env())
        return env

    def build_cmd(self, config: Config) -> list[str]:
        """Build Linux launch command via Proton."""
        assert config.love_path is not None
        assert config.balatro_path is not None
        balatro_exe = str(Path(config.balatro_path) / "Balatro.exe")
        # lovely opens a Windows console window per instance unless told not
        # to; its log still goes to the Mods/lovely/log directory.
        return [config.love_path, "run", balatro_exe, "--disable-console"]

    async def start(self, config: Config, session_dir: Path) -> subprocess.Popen:
        """Launch one at a time per prefix, each once the last has booted.

        Instances in one prefix share lovely's files, and two booting at once
        break each other (parallel test workers hit both at random): lovely
        names its log by the second it starts and cannot initialise when that
        file already exists, and at boot it deletes the shared game-dump
        directory, panicking if another instance is still writing into it. A
        lock file in the prefix, held across processes, keeps the next launch
        waiting until this instance's mod has loaded and its server is
        listening (lovely's patching and dumps are done by then) and the clock is into the next second.
        """
        compat_data = _compat_data_path()
        if compat_data is None or not compat_data.is_dir():
            return await super().start(config, session_dir)
        lock = await asyncio.to_thread(
            _acquire, compat_data / ".balatrobot-launch.lock"
        )
        try:
            log_dir = compat_data / LOVELY_LOG_DIR
            before = _names(log_dir)
            process = await super().start(config, session_dir)
            deadline = time.monotonic() + LAUNCH_BOOT_TIMEOUT
            while time.monotonic() < deadline and process.poll() is None:
                if any(_listening(log_dir / n) for n in _names(log_dir) - before):
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(1.05 - time.time() % 1.0)  # into the next second
            return process
        finally:
            os.close(lock)

    def cleanup(self, config: Config) -> None:
        """Stop this instance's Wine processes; shut the prefix down after the last.

        Proton/Wine double-forks its children away from the original process
        group, so process.terminate() alone leaves orphans. Every instance in
        the prefix shares one wineserver, though, so `wineserver -k` would stop
        all of them (parallel test workers lost their instance whenever another
        worker stopped one). An instance's own processes are those with
        Balatro.exe on the command line and its BALATROBOT_PORT in their
        environment; the prefix's shared services carry the port of whichever
        instance started them, so the port alone is not enough. Once no
        instance is left, `wineserver -k` closes the rest (and its windows).

        Both act on the prefix this process launched into (its
        STEAM_COMPAT_DATA_PATH, as build_env passes it on), so a run with its
        own prefix never reaches the shared one.
        """
        if config.love_path is None:
            return
        compat_data = _compat_data_path()
        _stop_pids(_instance_pids(config.port, compat_data))
        if compat_data is not None and not _instance_pids(None, compat_data):
            _shutdown_prefix(config, compat_data)


# lovely's log directory inside a Proton compat data dir
LOVELY_LOG_DIR = Path(
    "pfx/drive_c/users/steamuser/AppData/Roaming/Balatro/Mods/lovely/log"
)
# how long a launch may hold the next one back waiting for it to boot
LAUNCH_BOOT_TIMEOUT = 30.0


def _acquire(path: Path) -> int:
    """Open path and take an exclusive flock on it (blocks); returns the fd."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _names(directory: Path) -> set[str]:
    try:
        return set(os.listdir(directory))
    except OSError:
        return set()


def _listening(lovely_log: Path) -> bool:
    """Whether this lovely log shows balatrobot loaded (its server listening)."""
    try:
        return b"BalatroBot loaded" in lovely_log.read_bytes()
    except OSError:
        return False


def _compat_data_path() -> Path | None:
    """The Proton compat data dir instances launch into: STEAM_COMPAT_DATA_PATH
    if set (build_env keeps it), else the detected one."""
    if "STEAM_COMPAT_DATA_PATH" in os.environ:
        return Path(os.environ["STEAM_COMPAT_DATA_PATH"])
    steam_root = _detect_steam_root()
    return _detect_compat_data_path(steam_root) if steam_root else None


def _instance_pids(
    port: int | None, compat_data: Path | None, proc: Path = Path("/proc")
) -> list[int]:
    """Pids of balatrobot's Balatro.exe processes (steam.exe wrapper included)
    in the prefix of compat_data (any prefix when None).

    port: only those of the instance on this port; None: any instance.
    """
    want = b"BALATROBOT_PORT=" + (str(port).encode() if port is not None else b"")
    prefix = (
        b"STEAM_COMPAT_DATA_PATH=" + str(compat_data).encode()
        if compat_data is not None
        else None
    )
    pids = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes()
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue
        if b"Balatro.exe" not in cmdline:
            continue
        entries = environ.split(b"\0")
        if port is None:
            ok = any(e.startswith(want) for e in entries)
        else:
            ok = want in entries
        if ok and (prefix is None or prefix in entries):
            pids.append(int(entry.name))
    return pids


def _stop_pids(pids: list[int], timeout: float = 5.0) -> None:
    """SIGTERM the pids, then SIGKILL any still alive after timeout seconds."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    alive = list(pids)
    while alive and time.monotonic() < deadline:
        time.sleep(0.1)
        alive = [pid for pid in alive if _alive(pid)]
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _shutdown_prefix(config: Config, compat_data: Path) -> None:
    """`wineserver -k` on the Wine prefix in compat_data: stops every Wine process in it."""
    if config.love_path is None:
        return

    # wineserver lives next to the proton script
    proton_dir = Path(config.love_path).parent
    wineserver = proton_dir / "files" / "bin" / "wineserver"
    if not wineserver.is_file():
        return

    # WINEPREFIX is inside the Steam compat data directory
    wineprefix = compat_data / "pfx"
    if not wineprefix.is_dir():
        return

    subprocess.run(
        [str(wineserver), "-k"],
        env={"WINEPREFIX": str(wineprefix)},
        capture_output=True,
        timeout=10,
    )
