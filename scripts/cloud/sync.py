"""Laptop side of a cloud run: keep the laptop awake, copy results from the server every few
minutes, and once training is done fetch everything (with the replay buffer) and tell the server
it may delete itself.

    venv\\Scripts\\python scripts/cloud/sync.py SERVER_IP [--every 15] [--dest runs/az_cloud]

Results land in --dest; copy them into runs/az yourself after checking them. Closing the lid can
still put the laptop to sleep: the server then deletes itself after its grace period anyway.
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
SSH_OPTS = ["-i", KEY, "-o", "ConnectTimeout=20", "-o", "BatchMode=yes"]


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no settings are changed)."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def ssh(host: str, cmd: str) -> bool:
    return subprocess.run(["ssh", *SSH_OPTS, host, cmd], capture_output=True).returncode == 0


def fetch(host: str, remote: str, dest: Path) -> bool:
    ok = subprocess.run(["scp", *SSH_OPTS, "-q", f"{host}:{remote}", str(dest)], capture_output=True).returncode == 0
    if not ok:
        print(f"  copy failed: {remote}", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ip")
    ap.add_argument("--every", type=float, default=15, help="minutes between copies")
    ap.add_argument("--dest", default="runs/az_cloud")
    a = ap.parse_args()
    keep_awake()
    host, dest = f"root@{a.ip}", Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    small = ["log.csv", "best.npz", "latest.npz", "latest.pt"]
    failures = 0
    while True:
        stamp = time.strftime("%H:%M")
        if all(fetch(host, f"splendor/runs/az/{f}", dest) for f in small):
            failures = 0
            last = (dest / "log.csv").read_text(encoding="utf-8").strip().splitlines()[-1].split(",")[0]
            print(f"{stamp} synced, last iteration {last}", flush=True)
        else:
            failures += 1
            if failures >= 4:  # server gone (deleted by its backstop) or unreachable for an hour
                print(f"{stamp} server unreachable, giving up", flush=True)
                return
        if ssh(host, "test -e ~/DONE"):
            break
        time.sleep(a.every * 60)
    fetch(host, "splendor/runs/train_stdout.txt", dest)
    gz = dest / "buffer.npz.gz"
    if fetch(host, "splendor/runs/az/buffer.npz.gz", gz):
        with gzip.open(gz, "rb") as src, open(dest / "buffer.npz", "wb") as out:
            shutil.copyfileobj(src, out)
        gz.unlink()
    for f in small:  # final nets, written after the last copy
        fetch(host, f"splendor/runs/az/{f}", dest)
    ssh(host, "touch ~/FETCHED")
    print(f"{time.strftime('%H:%M')} training done, results in {dest}; the server now deletes itself", flush=True)


if __name__ == "__main__":
    main()
