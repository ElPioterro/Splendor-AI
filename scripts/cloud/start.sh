#!/bin/bash
# Usage (on the server): start.sh HOURS [extra train args]
# Trains for HOURS in tmux session "train" (keeps going after you log out). Then after.sh compresses
# the buffer, writes ~/DONE and waits for the laptop to fetch the results (sync.py creates
# ~/FETCHED); after that, or after a grace period, the server deletes itself (selfdelete.sh, needs
# ~/.hcloud_token) so it never bills while idle. A systemd timer deletes it HOURS + 1 h after the
# start even if training hangs or tmux dies.
set -eu
cd ~/splendor
MIN=$(awk "BEGIN { printf \"%d\", $1 * 60 }")  # HOURS may be fractional (0.1 = 6 min)
END=$(date -u -d "+$MIN minutes" +%H:%M)
D=~/splendor/scripts/cloud
rm -f ~/DONE ~/FETCHED
tmux new-session -d -s train \
  "TZ=UTC venv/bin/python -u -m splendor train --until $END ${*:2} 2>&1 | tee -a runs/train_stdout.txt; bash $D/after.sh"
BACKSTOP=$(( (MIN + 60) * 60 ))
systemd-run --unit=splendor-backstop --on-active=${BACKSTOP}s /bin/bash $D/selfdelete.sh >/dev/null 2>&1 \
  || echo "warning: could not schedule the backstop deletion"
echo "training until $END UTC in tmux session 'train' (attach: tmux attach -t train)"
[ -s ~/.hcloud_token ] && echo "the server deletes itself when done (backstop after $(( BACKSTOP / 60 )) min)" \
  || echo "WARNING: no ~/.hcloud_token, the server will NOT delete itself"
