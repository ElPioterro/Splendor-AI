"""Laptop side of a cloud run: keep the laptop awake, copy results from the server every few
minutes, and once training is done fetch everything (with the replay buffer) and tell the server
it may delete itself.

    venv\\Scripts\\python scripts/cloud/sync.py SERVER_IP [--every 15] [--dest runs/az_cloud]

Results land in --dest; copy them into runs/az yourself after checking them. Closing the lid can
still put the laptop to sleep. Waits go by the wall clock, so after a wake-up the next copy happens
within a minute; a failed copy is retried every 2 minutes until --give-up hours have passed. If
the laptop sleeps through the server's grace period, the final iterations and the buffer are lost
(the server deletes itself anyway).
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
import time
from pathlib import Path

KEY = str(Path.home() / ".ssh" / "splendor_cloud")
SSH_OPTS = ["-i", KEY, "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]  # a dead link fails, not hangs
TIMEOUT = 600  # seconds for one copy (the buffer is ~10 MB gzipped)


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no settings are changed).
    The display must be kept on too: on Modern Standby laptops the screen timing out *is*
    the sleep ("Idle Timeout" in the event log), whatever ES_SYSTEM_REQUIRED says."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system, es_display = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system | es_display)


def _run(cmd: list[str]) -> bool:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=TIMEOUT).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def ssh(host: str, cmd: str) -> bool:
    return _run(["ssh", *SSH_OPTS, host, cmd])


def wait_until(t: float) -> None:
    """Sleep until wall-clock time t. time.sleep alone does not count time the laptop spent
    suspended, so a 15-minute sleep could stretch over hours after the lid was closed."""
    while time.time() < t:
        time.sleep(min(30.0, max(0.0, t - time.time())))


def fetch(host: str, remote: str, dest: Path) -> bool:
    ok = _run(["scp", *SSH_OPTS, "-q", f"{host}:{remote}", str(dest)])
    if not ok:
        print(f"  copy failed: {remote}", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ip")
    ap.add_argument("--every", type=float, default=15, help="minutes between copies")
    ap.add_argument("--dest", default="runs/az_cloud")
    ap.add_argument("--give-up", type=float, default=2, help="hours of failed copies before stopping")
    a = ap.parse_args()
    keep_awake()
    host, dest = f"root@{a.ip}", Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    small = ["log.csv", "best.npz", "latest.npz", "latest.pt"]
    failing_since = None
    while True:
        stamp = time.strftime("%H:%M")
        if all(fetch(host, f"splendor/runs/az/{f}", dest) for f in small):
            failing_since = None
            fetch(host, "splendor/runs/az/latest_opt.pt", dest)  # optional: absent before iteration 1
            last = (dest / "log.csv").read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[0]
            print(f"{stamp} synced, last iteration {last}", flush=True)
        else:
            failing_since = failing_since or time.time()
            if time.time() - failing_since > a.give_up * 3600:  # the server deleted itself long ago
                print(f"{stamp} server unreachable, giving up", flush=True)
                return
        if ssh(host, "test -e ~/DONE"):
            break
        wait_until(time.time() + (120 if failing_since else a.every * 60))
    fetch(host, "splendor/runs/train_stdout.txt", dest)
    gz = dest / "buffer.npz.gz"
    if fetch(host, "splendor/runs/az/buffer.npz.gz", gz):
        with gzip.open(gz, "rb") as src, open(dest / "buffer.npz", "wb") as out:
            shutil.copyfileobj(src, out)
        gz.unlink()
    for f in [*small, "latest_opt.pt"]:  # final nets, written after the last copy
        fetch(host, f"splendor/runs/az/{f}", dest)
    ssh(host, "touch ~/FETCHED")
    print(f"{time.strftime('%H:%M')} training done, results in {dest}; the server now deletes itself", flush=True)


if __name__ == "__main__":
    main()
