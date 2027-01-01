"""This repository's BalatroBot API against the one jackdaw answers here.

jackdaw implements BalatroBot 1.5.2, and `engines.Session` adds what this repository's mod takes beyond it
(`engines.ADDED`). A bot trained there relies on the mod taking the same requests in the same states, so the
requests an endpoint takes are read out of its Lua source and compared with a saved copy of 1.5.2's
(`api_1_5_2.json`, made by `scripts/parity.py snapshot`) and those additions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from balatro_rl.engines import ADDED

ENDPOINTS = Path(__file__).resolve().parents[4] / "src/lua/endpoints"
OPENRPC = ENDPOINTS.parent / "utils/openrpc.json"

_NAME = re.compile(r"""^  name = ["'](\w+)["']""", re.M)
_STATES = re.compile(r"^  requires_state = (nil|\{.*?\})", re.M | re.S)
_SCHEMA = re.compile(r"^  schema = \{(.*?)^  \},", re.M | re.S)
_PARAM = re.compile(r"^    (\w+) = \{(.*?)^    \},", re.M | re.S)
_FIELD = re.compile(r"^      (type|items) = [\"'](\w+)[\"']", re.M)
_TEXT = re.compile(r'"(?:\\.|[^"\\\n])*"' "|" r"'(?:\\.|[^'\\\n])*'")
_WORDS = re.compile(_TEXT.pattern + r"|--[^\n]*")


@dataclass(frozen=True)
class Difference:
    endpoint: str
    what: str
    here: Any
    jackdaw: Any

    def __str__(self) -> str:
        return f"{self.endpoint}: {self.what} is {self.here} here, {self.jackdaw} in jackdaw"


def read_endpoint(lua: str) -> dict[str, Any]:
    """What an endpoint file declares: name, parameters, and the states it answers in."""
    # without comments; two dashes inside a text begin none
    code = _WORDS.sub(lambda m: "" if m[0].startswith("--") else m[0], lua)
    name = _NAME.search(code)
    states = _STATES.search(code)
    if name is None or states is None:
        raise ValueError("not an endpoint: no name or requires_state")
    schema = _SCHEMA.search(code)
    params = {}
    for param, body in _PARAM.findall(schema.group(1) if schema else ""):
        said = _TEXT.sub("", body)  # a description may speak of it
        required = bool(re.search(r"\brequired\s*=\s*true\b", said))
        params[param] = {**dict(_FIELD.findall(body)), "required": required}
    declared = re.search(r"\bschema\s*=\s*\{\s*(\}?)", code)
    # every parameter there is, however it is indented: what is left without the tables in it
    written, nested = schema.group(1) if schema else "", 1
    # a key can also be written ["name"], which nothing here reads
    bracketed = "[" in _TEXT.sub("", written)
    while nested:
        written, nested = re.subn(r"\{[^{}]*\}", "", written)
    unread = declared and not declared.group(1) and not params
    if unread or bracketed or len(re.findall(r"\w\s*=", written)) != len(params):
        raise ValueError(f"{name.group(1)}: a schema this reader doesn't understand")
    return {
        "name": name.group(1),
        "params": params,
        "states": sorted(re.findall(r"G\.STATES\.(\w+)", states.group(1))),
        # to see which endpoints behave differently; formatting and comments don't count
        "code": hashlib.sha256("".join(code.split()).encode()).hexdigest()[:16],
    }


def read_api(endpoints: Path = ENDPOINTS) -> dict[str, dict[str, Any]]:
    found = [read_endpoint(p.read_text()) for p in sorted(endpoints.glob("*.lua"))]
    return {e["name"]: e for e in found}


def upstream_api() -> dict[str, dict[str, Any]]:
    """What BalatroBot 1.5.2 takes."""
    text = resources.files("balatro_rl.parity").joinpath("api_1_5_2.json").read_text()
    return json.loads(text)


def jackdaw_api() -> dict[str, dict[str, Any]]:
    """What jackdaw takes here: 1.5.2's requests and our additions."""
    api = upstream_api()
    for name, more in ADDED.items():
        api[name]["params"] |= more.get("params", {})
        api[name]["states"] = sorted({*api[name]["states"], *more.get("states", [])})
    return api


def compare(
    here: dict[str, dict[str, Any]], jackdaw: dict[str, dict[str, Any]]
) -> list[Difference]:
    """Requests one side takes and the other doesn't. Empty when a trained bot carries over."""
    out = []
    for name in sorted({*here, *jackdaw}):
        a, b = here.get(name), jackdaw.get(name)
        if a is None or b is None:
            out.append(Difference(name, "endpoint", a is not None, b is not None))
            continue
        out += [
            Difference(name, what, a[what], b[what])
            for what in ("params", "states")
            if a[what] != b[what]
        ]
    return out


def rewritten(
    here: dict[str, dict[str, Any]], jackdaw: dict[str, dict[str, Any]]
) -> list[str]:
    """Endpoints whose code changed since 1.5.2: only a lockstep session in Balatro shows whether they still agree."""
    both = sorted({*here, *jackdaw} & {*here} & {*jackdaw})
    return [n for n in both if here[n]["code"] != jackdaw[n]["code"]]


def undocumented(here: dict[str, dict[str, Any]], openrpc: Path = OPENRPC) -> list[str]:
    """Endpoints that `rpc.discover` says nothing about."""
    listed = {m["name"] for m in json.loads(openrpc.read_text())["methods"]}
    return sorted(set(here) - listed)
