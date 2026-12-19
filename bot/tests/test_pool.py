"""Game-process environment of native instances."""

from balatro_rl.pool import NativeInstance


def test_headless_instances_open_no_window(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "wayland")  # a desktop session's choice
    env = NativeInstance(name="t").env()
    assert env["BALATROBOT_HEADLESS"] == "1" and env["SDL_VIDEODRIVER"] == "offscreen"
    # a visible instance (scripts/watch.py, train.py --watch) keeps the session's driver
    assert (
        NativeInstance(name="t", headless=False, fast=False).env()["SDL_VIDEODRIVER"]
        == "wayland"
    )
    assert (
        NativeInstance(name="t", offscreen=False).env()["SDL_VIDEODRIVER"] == "wayland"
    )
