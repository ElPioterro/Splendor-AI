#!/bin/bash
# Run on the laptop (Git Bash): copies training results from the server every few minutes
# while training runs, then once more with the replay buffer when it has stopped.
#   scripts/cloud/sync.sh SERVER_IP [minutes]      -> runs/az_cloud/
set -u
HOST=root@$1
EVERY=${2:-15}
KEY=~/.ssh/splendor_cloud
DEST=runs/az_cloud
mkdir -p "$DEST"
get() { for f in "$@"; do scp -i $KEY -q -o ConnectTimeout=20 "$HOST:splendor/runs/$f" "$DEST/" || echo "copy failed: $f"; done; }
while true; do
  get az/log.csv az/best.npz az/latest.npz az/latest.pt
  echo "$(date +%H:%M) synced, last iteration $(tail -1 $DEST/log.csv | cut -d, -f1)"
  ssh -i $KEY -o ConnectTimeout=20 "$HOST" 'tmux has-session -t train 2>/dev/null' || break
  sleep $((EVERY * 60))
done
get az/log.csv az/best.npz az/latest.npz az/latest.pt az/buffer.npz train_stdout.txt
echo "training finished; final copy (with buffer) in $DEST"
