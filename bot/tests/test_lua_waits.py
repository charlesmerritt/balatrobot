"""The mod's waits, run by a plain Lua outside Balatro: see waits.lua.

They check the logic of a wait, not that Balatro behaves as the code expects."""

import ctypes
import ctypes.util
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def _result(script: str) -> str:
    found = ctypes.util.find_library("lua5.4")
    if not found:
        pytest.skip("needs the Lua 5.4 library")
    lua = ctypes.CDLL(found)
    lua.luaL_newstate.restype = ctypes.c_void_p
    lua.lua_tolstring.restype = ctypes.c_char_p
    state = ctypes.c_void_p(lua.luaL_newstate())
    lua.luaL_openlibs(state)
    failed = lua.luaL_loadstring(state, script.encode()) or lua.lua_pcallk(
        state, 0, 0, 0, ctypes.c_ssize_t(0), None
    )
    if not failed:
        lua.lua_getglobal(state, b"RESULT")
    said = lua.lua_tolstring(state, -1, None).decode()
    lua.lua_close(state)
    assert not failed, said
    return said


def test_pack_waits_and_late_answers():
    root = f"ROOT = [[{HERE.parents[1]}/]]\n"
    said = _result(root + (HERE / "waits.lua").read_text())
    assert dict(line.split(": ") for line in said.splitlines()) == {
        "open": "done",
        "boss reroll": "waits",
        "boss rerolled": "done",
        # never an error that clients answer by asking again: that would be for the next pack
        "closed": "BAD_REQUEST",
        "next pack": "BAD_REQUEST",
        "after a pause": "waits",
        "after 10 s": "NOT_ALLOWED",
        "answers to the first client": "1",
        "answers to the second client": "0",
    }
