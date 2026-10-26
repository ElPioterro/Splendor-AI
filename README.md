# Splendor AI — Project PROMETHEUS

A rules-exact implementation of the board game *Splendor* with AI opponents that learn to
play it, and a browser UI to play against them.

- **Engine** (`splendor/engine.py`) — official card data and the full base-game rules
  (token return above 10, nobles, end-of-round, ties, hidden cards), with tests for each rule.
- **Agents** (`splendor/agents.py`) — random, greedy (1-ply), and information-set **MCTS**
  guided by a hand-made evaluation whose weights are tuned by a **genetic algorithm**
  (`splendor/tune.py`).
- **AlphaZero** (`splendor/az/`) — a policy/value network trained by self-play that plugs into
  the same tree search. Bootstraps from the MCTS agent, then improves on its own games.
- **Arena** (`splendor/arena.py`) — parallel matches and an Elo ladder to measure progress.
- **Web UI** (`splendor/server.py`, `splendor/web/`) — play against any agent, with hints,
  undo, the AI's win estimate, and a training dashboard.

Agents never see hidden information: every decision is made on a *determinized* copy of the
game, where deck order and the opponent's blind reservations are re-dealt at random.

## Setup

```
python -m venv venv
venv\Scripts\activate            (Linux/macOS: source venv/bin/activate)
pip install -r requirements-dev.txt          # engine, agents, web UI, tests
pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu   # AlphaZero
```

## Usage

```
python -m splendor play                          # web UI at http://127.0.0.1:8000
python -m splendor match mcts:iters=800 greedy -n 100
python -m splendor ladder random greedy mcts:iters=400 mcts:iters=1600 -n 40
python -m splendor tune --generations 30         # GA tuning of the heuristic weights
python -m splendor train --iterations 40         # AlphaZero self-play (resumable)
pytest
```

Agent specs: `random`, `greedy`, `mcts:iters=N` or `mcts:time=SECONDS`,
`az:model=runs/az/best.npz,iters=N` (options: `c_puct`, ...).

Training output goes to `runs/` (ignored by git): `runs/az/best.npz` is the strongest network
and appears in the UI as the *Grandmaster* level; `runs/ladder.json`, `runs/tune_log.csv` and
`runs/az/log.csv` feed the dashboard (*Training* in the UI).

## Layout

```
splendor/
  engine.py      rules: state, 72-action space, legal moves, determinize()
  data/          cards.json (official list), heuristic_weights.json (GA-tuned)
  heuristic.py   position evaluation used by greedy and MCTS
  agents.py      Random / Greedy / MCTS agents, make_agent(spec)
  arena.py       matches, Elo ladder
  tune.py        genetic algorithm for the heuristic weights
  az/            encode.py (state -> vector), net.py (torch + numpy), agent.py, train.py
  server.py      FastAPI backend;  web/ = browser front-end (no build step)
tests/           rules, agents, server
docs/legacy/     design notes of the 2025 version;  docs/reference/ = rulebook and card list
```

## History

The 2025 version (genetic algorithm over a linear 1-ply agent, plus an experimental
neuroevolution branch) is kept in the tag `legacy-ga-v1` and the branch `nn-agent`. The 2026
revamp fixed its card data (61 of 90 cards were wrong) and several rule bugs, and replaced the
1-ply agent, which chose most non-buying moves at random, with tree search and self-play.

MIT licensed.
