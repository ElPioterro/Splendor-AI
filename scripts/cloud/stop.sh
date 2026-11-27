#!/bin/bash
# Usage (on the server, or: ssh root@IP bash splendor/scripts/cloud/stop.sh): end a run early.
# Waits until the trainer is in self-play (the buffer and nets of the last iteration are saved
# then), stops only the python trainer, and lets the tmux session carry on with after.sh, which
# packs the buffer, writes ~/DONE and deletes the server once the laptop has fetched everything.
# The pattern is anchored to the python command itself: the tmux shell's command line also
# contains "python -u -m splendor train", and killing that shell would skip after.sh.
PAT='^venv/bin/python -u -m splendor train'
pgrep -f "$PAT" >/dev/null || { echo "no training running"; exit 1; }
for _ in $(seq 1 360); do
  case "$(tail -c 300 ~/splendor/runs/train_stdout.txt | tr '\r' '\n' | tail -1)" in
    *self-play*) pkill -f "$PAT"; echo "trainer stopped; after.sh now packs the results"; exit 0 ;;
  esac
  sleep 5
done
echo "trainer never reached self-play within 30 min; not stopped"; exit 1
