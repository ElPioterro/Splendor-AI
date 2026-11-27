#!/bin/bash
# Runs on the server when training ends (started by start.sh). Compresses the buffer for a fast
# download, marks the run done, waits up to GRACE minutes (default 30) for the laptop to fetch the
# results, then deletes the server.
GRACE=${GRACE:-30}
cd ~/splendor/runs/az && gzip -1 -c buffer.npz > buffer.npz.gz.tmp && mv buffer.npz.gz.tmp buffer.npz.gz
touch ~/DONE
echo "$(date -u +%H:%M) training done; waiting up to $GRACE min for the laptop to fetch the results"
for _ in $(seq 1 $(( GRACE * 6 ))); do
  [ -e ~/FETCHED ] && { echo "results fetched"; break; }
  sleep 10
done
bash ~/splendor/scripts/cloud/selfdelete.sh
