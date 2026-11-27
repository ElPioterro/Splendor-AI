#!/bin/bash
# Run on a fresh Ubuntu 24.04 cloud server after copying code.tar and run.tar.gz to ~
# (deploy.py does all of this):
#   code.tar:    git archive --format=tar -o code.tar HEAD
#   run.tar.gz:  tar -czf run.tar.gz -C runs az/best.npz az/latest.pt az/latest.npz az/buffer.npz az/log.csv
# Installs Python deps and unpacks the code and training state into ~/splendor.
set -euo pipefail
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -q && $SUDO apt-get install -yq python3-venv tmux >/dev/null
mkdir -p ~/splendor/runs && cd ~/splendor
tar -xf ~/code.tar && tar -xzf ~/run.tar.gz -C runs
python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -q -r requirements-train.txt
venv/bin/python -c "import os, numpy, torch; print('ok: numpy', numpy.__version__, 'torch', torch.__version__, 'cpus', os.cpu_count())"
