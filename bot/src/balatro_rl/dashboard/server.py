"""HTTP server for the training dashboard and its control panel (stdlib only).

    GET  /                               the page (index.html)
    GET  /api/runs                       [{name, deck, stake, state, touched}], newest first
    GET  /api/run?name=N&window=K        RunStore.snapshot(N, window=K) (+ control panel state)
    GET  /api/watch                      the example game (spectate.Spectator.status)
    GET  /api/advisor?name=N             reasoning rounds of run N (advisor.Advisor.status)
    GET  /api/advisor/prompt?name=N&id=R the prompt round R sent
    POST /api/watch {"run", "seed"?}     play an example game with N's newest policy in a visible window
    POST /api/watch/stop
    POST /api/train/start {"run", "instances"?}    resume run N's training (detached)
    POST /api/train/stop {"run"}                   graceful stop (checkpoint)
    POST /api/train/scale {"run", "instances"}     change the number of actors while it trains
    POST /api/seeds {"run", "seeds", "mode", "n"}        queue n games on each seed (probe: greedy, not trained on)
    POST /api/seeds/clear {"run"}                        drop the queued games not started yet
    POST /api/notes {"title", "detail", "kind", "run"?}  log a change to the procedure (chart badge)
    POST /api/advisor/round {"run"}                      queue an OpenRouter reasoning round
    POST /api/advisor/settings {"run", "auto"?, "every"?, "model"?}

The POSTs (the control panel) exist only when the server is bound to a loopback address: they start
processes and open windows on this machine. They require the `X-Dashboard: 1` header (another site's page
cannot send it without a CORS preflight this server never grants) and a loopback Host header (DNS rebinding).
"""

from __future__ import annotations

import json
import math
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .advisor import Advisor
from .control import Control, resume_args
from .data import RunStore
from .spectate import Spectator

PAGE = Path(__file__).with_name("index.html")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
POST_PATHS = (
    "/api/watch",
    "/api/watch/stop",
    "/api/train/start",
    "/api/train/stop",
    "/api/train/scale",
    "/api/seeds",
    "/api/seeds/clear",
    "/api/notes",
    "/api/advisor/round",
    "/api/advisor/settings",
)
MAX_BODY = 16_384


def _host_name(host: str) -> str:
    """'127.0.0.1:8765' -> '127.0.0.1', '[::1]:8765' -> '::1'."""
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def finite(obj):
    """NaN / inf -> None so the response is valid JSON (a diverging update can log NaN losses)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        store: RunStore,
        *,
        default_run: str | None,
        window: int,
        goal: float,
        baseline: float | None,
        spectator: Spectator | None,
        control: Control | None,
        advisor: Advisor | None,
    ):
        super().__init__(addr, _Handler)
        self.store = store
        self.default_run = default_run
        self.window = window
        self.goal = goal
        self.baseline = baseline
        self.spectator = spectator
        self.control = control
        self.advisor = advisor


def _routes(spectator: Spectator, control: Control, advisor: Advisor) -> dict:
    """POST routes of the control panel: path -> handler of the request body
    (the keys are POST_PATHS)."""
    return {
        "/api/watch": lambda b: spectator.start(b["run"], b.get("seed") or None),
        "/api/watch/stop": lambda b: spectator.stop(),
        "/api/train/start": lambda b: control.start(b["run"], _int(b.get("instances"))),
        "/api/train/stop": lambda b: control.stop(b["run"]),
        "/api/train/scale": lambda b: control.scale(
            b["run"], _int(b.get("instances"), 0)
        ),
        "/api/seeds": lambda b: control.request_seeds(
            b["run"], b.get("seeds"), b.get("mode", "probe"), _int(b.get("n"), 1)
        ),
        "/api/seeds/clear": lambda b: control.clear_seeds(b["run"]),
        "/api/notes": lambda b: control.add_note(
            b.get("title"),
            b.get("detail", ""),
            b.get("kind", "procedure"),
            b.get("run") or None,
        ),
        "/api/advisor/round": lambda b: advisor.request(b["run"]),
        "/api/advisor/settings": lambda b: advisor.save_settings(
            b["run"], b.get("auto"), _int(b.get("every")), b.get("model")
        ),
    }


def _int(v, default=None):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        q = parse_qs(url.query)

        def arg(k: str, d: str = "") -> str:
            return q.get(k, [d])[0]

        srv = self.server
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self._json(
                    200,
                    {
                        "runs": srv.store.runs(),
                        "default": srv.default_run,
                        "window": srv.window,
                        "watch": srv.spectator is not None,
                        "controls": srv.control is not None,
                    },
                )
            elif url.path == "/api/run":
                name = arg("name")
                try:
                    snap = srv.store.snapshot(
                        name,
                        window=_int(arg("window"), srv.window),
                        goal=srv.goal,
                        baseline=srv.baseline,
                    )
                except KeyError:
                    self._json(404, {"error": f"no run named {name!r}"})
                    return
                if srv.control is not None:
                    snap["controls"] = {
                        "launching": srv.control.launching(name),
                        "busy": srv.control.busy(),
                    }
                else:  # read-only page: show the command that resumes with the saved settings
                    snap["resume_args"] = resume_args(name, srv.store.config(name))
                self._json(200, snap)
            elif url.path == "/api/watch":
                self._json(
                    200, srv.spectator.status() if srv.spectator else {"state": "off"}
                )
            elif url.path == "/api/advisor":
                name = arg("name")
                if srv.advisor is None:
                    self._json(200, {"state": "off"})
                elif name not in srv.store.names():
                    self._json(404, {"error": f"no run named {name!r}"})
                else:
                    self._json(200, srv.advisor.status(name))
            elif url.path == "/api/advisor/prompt":
                name = arg("name")
                text = (
                    srv.advisor.prompt_of(name, arg("id"))
                    if srv.advisor and name in srv.store.names()
                    else None
                )
                self._json(
                    200 if text else 404,
                    {"prompt": text} if text else {"error": "no such round"},
                )
            else:
                self._json(404, {"error": "not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:  # noqa: BLE001 - a bad file must not take the server (or the trainer) down
            self._json(500, {"error": traceback.format_exc(limit=3)[-800:]})

    def do_POST(self) -> None:
        srv = self.server
        path = urlsplit(self.path).path
        try:
            if path not in POST_PATHS:
                self._json(404, {"error": "not found"})
                return
            # the three are on together (make_server), only on a loopback-bound dashboard
            if srv.control is None or srv.spectator is None or srv.advisor is None:
                self._json(
                    403,
                    {
                        "error": "the control panel is only available on a loopback-bound dashboard"
                    },
                )
                return
            if (
                self.headers.get("X-Dashboard") != "1"
                or _host_name(self.headers.get("Host", "")) not in LOOPBACK
            ):
                self._json(403, {"error": "forbidden"})
                return
            n = _int(self.headers.get("Content-Length"), 0)
            body = json.loads(self.rfile.read(n) or b"{}") if 0 < n <= MAX_BODY else {}
            if not isinstance(body, dict):
                body = {}
            run = body.get("run")
            if (
                path not in ("/api/watch/stop", "/api/notes")
                and run not in srv.store.names()
            ):
                self._json(404, {"error": f"no run named {run!r}"})
                return
            try:
                routes = _routes(srv.spectator, srv.control, srv.advisor)
                self._json(200, routes[path](body))
            except KeyError as e:
                self._json(404, {"error": f"no run named {e.args[0]!r}"})
            except (ValueError, RuntimeError) as e:
                self._json(409, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:  # noqa: BLE001
            self._json(500, {"error": traceback.format_exc(limit=3)[-800:]})

    def _json(self, code: int, obj) -> None:
        self._send(
            code,
            json.dumps(finite(obj), allow_nan=False, default=str).encode(),
            "application/json",
        )

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args) -> None:
        pass


def make_server(
    runs_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_run: str | None = None,
    window: int = 500,
    goal: float = 0.6,
    baseline: float | None = None,
    controls: bool | None = None,
    spectator: Spectator | None = None,
    control: Control | None = None,
    advisor: Advisor | None = None,
) -> DashboardServer:
    """Bind the dashboard (OSError if the port is taken). Call serve_forever(), or use serve_in_thread().

    The control panel (example games, trainer start / stop / scale, seeds, notes, reasoning rounds) is on when
    `host` is a loopback address, unless `controls` says otherwise; the other arguments replace its parts.
    """
    store = RunStore(runs_root)
    if controls is None:
        controls = host in LOOPBACK
    if controls:
        spectator = spectator or Spectator(runs_root)
        control = control or Control(store)
        advisor = advisor or Advisor(store)
    else:
        spectator = control = advisor = None
    return DashboardServer(
        (host, port),
        store,
        default_run=default_run,
        window=window,
        goal=goal,
        baseline=baseline,
        spectator=spectator,
        control=control,
        advisor=advisor,
    )


def serve_in_thread(runs_root: Path, **kw) -> DashboardServer:
    """Start the dashboard on a daemon thread (it dies with the process); returns the bound server."""
    srv = make_server(runs_root, **kw)
    threading.Thread(target=srv.serve_forever, name="dashboard", daemon=True).start()
    return srv
