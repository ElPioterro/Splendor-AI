"""Start a cloud training run on a fresh Hetzner server (Ubuntu 24.04, splendor-cloud SSH key):
upload the committed code, the training state (compressed) and the API token, install, start
training for HOURS, then start sync.py in the background on the laptop.

    venv\\Scripts\\python scripts/cloud/deploy.py SERVER_IP HOURS [--light] [extra train args]

--light uploads only the nets and the log, not the replay buffer (for quick tests).

The API token (Hetzner Console > Security > API tokens, read & write) goes in the file
~/.splendor_hcloud_token; the server uses it only to delete itself when the run is over.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = str(Path.home() / ".ssh" / "splendor_cloud")
TOKEN = Path.home() / ".splendor_hcloud_token"
STATE = ["best.npz", "latest.pt", "latest_opt.pt", "latest.npz", "buffer.npz", "log.csv"]


def run(*cmd: str, stdin=None) -> None:
    print("+", " ".join(cmd[:2]), "...", flush=True)
    subprocess.run(cmd, check=True, stdin=stdin)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ip, hours, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    light = "--light" in extra
    extra = [x for x in extra if x != "--light"]
    state = [f for f in STATE if not (light and f == "buffer.npz")]
    if not TOKEN.is_file() or not TOKEN.read_text().strip():
        sys.exit(f"Missing {TOKEN}: without it the server can't delete itself. Create a Hetzner API token first.")
    if subprocess.run(["git", "status", "--porcelain", "--", "splendor", "scripts"], cwd=ROOT,
                      capture_output=True, text=True).stdout.strip():
        print("warning: uncommitted changes in splendor/ or scripts/ are NOT uploaded", flush=True)
    host = f"root@{ip}"
    ssh = ["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10", host]
    subprocess.run(["ssh-keygen", "-R", ip], capture_output=True)  # IPs get reused by new servers
    for _ in range(30):
        if subprocess.run([*ssh, "true"], capture_output=True).returncode == 0:
            break
        time.sleep(10)
    else:
        sys.exit("server not reachable over SSH")

    tmp = Path(tempfile.mkdtemp())
    run("git", "-C", str(ROOT), "archive", "--format=tar", "-o", str(tmp / "code.tar"), "HEAD")
    with tarfile.open(tmp / "run.tar.gz", "w:gz", compresslevel=6) as t:  # ~9x smaller: uploads are slow
        for f in state:
            if (ROOT / "runs" / "az" / f).exists():  # latest_opt.pt is missing before the first run
                t.add(ROOT / "runs" / "az" / f, arcname=f"az/{f}")
    run("scp", "-i", KEY, "-q", str(tmp / "code.tar"), str(tmp / "run.tar.gz"), f"{host}:")
    with TOKEN.open("rb") as tok:
        run(*ssh, "umask 077 && cat > ~/.hcloud_token", stdin=tok)
    with (ROOT / "scripts/cloud/setup.sh").open("rb") as f:
        run(*ssh, "bash -s", stdin=f)
    run(*ssh, f"bash ~/splendor/scripts/cloud/start.sh {hours} {' '.join(extra)}")

    log = ROOT / "runs" / f"sync_{time.strftime('%m%d_%H%M')}.log"
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
    with log.open("w") as out:
        subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/cloud/sync.py"), ip], cwd=ROOT,
                         stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
    print(f"sync started in the background (log: {log}); results arrive in runs/az_cloud")


if __name__ == "__main__":
    main()
