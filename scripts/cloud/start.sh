#!/bin/bash
# Usage: start.sh HH:MM [extra train args]   (HH:MM is Polish time; the server runs on UTC)
# Training runs in tmux session "train" and keeps going after you log out.
cd ~/splendor
tmux new-session -d -s train "TZ=Europe/Warsaw venv/bin/python -u -m splendor train --until $1 ${*:2} 2>&1 | tee -a runs/train_stdout.txt"
echo "training started in tmux session 'train' (attach: tmux attach -t train)"
