"""Infra diagnostic: are unseeded runs really distinct?

    uv run scripts/check_seeds.py [INSTANCES] [RUNS_PER_INSTANCE]

Starts fresh instances, starts RUNS unseeded runs on each and counts distinct
`gamestate.seed` values. This script is the ONLY place that reads the seed;
it is never fed to a policy/expert or written to decision logs.
"""

import sys
import threading
from collections import Counter

from balatro_rl.client import Client
from balatro_rl.pool import NativeInstance, set_port_range

n_inst = int(sys.argv[1]) if len(sys.argv) > 1 else 4
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
set_port_range(17000, 17900)
seeds: list[str | None] = []
lock = threading.Lock()


def work(k: int) -> None:
    inst = NativeInstance(name=f"seedchk{k}")
    try:
        inst.start()
        c = Client(inst.port, timeout=30)
        for _ in range(runs):
            gs = c.new_run("RED", "WHITE")
            with lock:
                seeds.append(gs.get("seed"))
        log = inst.log_path.read_text(errors="ignore")
        print(f"inst {k}: patched={'patched with OS entropy' in log}", flush=True)
    finally:
        inst.stop()


ts = [threading.Thread(target=work, args=(k,)) for k in range(n_inst)]
for t in ts:
    t.start()
for t in ts:
    t.join()
cnt = Counter(seeds)
print(
    f"runs={len(seeds)} distinct={len(cnt)} repeated={[s for s, v in cnt.items() if v > 1]}"
)
