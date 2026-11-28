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
  undo, the AI's win estimate, a training dashboard and a light/dark theme. Every game is
  recorded (replayable JSON plus a `results.csv` scoreboard in `runs/games/`).

Agents never see hidden information: every decision is made on a *determinized* copy of the
game, where deck order and the opponent's blind reservations are re-dealt at random.

## Results

Elo from round-robin matches (random = 0): greedy 639, MCTS with 400 simulations 852, MCTS
with 1600 simulations 937. The AlphaZero champion bundled with the repo
(`splendor/data/grandmaster.npz`, iteration 532, a 384x4 residual MLP) beats **MCTS-1600 in
81.5% of 100 games while searching 8x less** (200 simulations per move), about **1,190 Elo**
on that scale. It is the UI's *Grandmaster* level (3 s of search per move).

What made the difference in training, in order of impact:

1. **Learning from a strong teacher first** (`--teach`): 20 iterations on MCTS-1600 games
   took the net from 20% to 60% against MCTS-400.
2. **Lowering the learning rate** from 1e-3 to 1e-4 (and keeping the optimizer state between
   iterations): +65 Elo from retraining on the same data, then +85 Elo in 95 more iterations,
   after 70 iterations at 1e-3 had gained nothing measurable.
3. **Stronger self-play search** (800 instead of 320 simulations per recorded move):
   from ~63% to ~73% against MCTS-400.

Smaller pieces: playout cap randomisation (KataGo), value targets mixed with the search value,
and a 200-game promotion gate so a lucky run doesn't replace the champion.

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

Training output goes to `runs/` (ignored by git): `runs/az/best.npz` is your strongest network
and replaces the bundled one as the *Grandmaster* level; `runs/ladder.json`, `runs/tune_log.csv` and
`runs/az/log.csv` feed the dashboard (*Training* in the UI).

## Continuing the training

The full training state at iteration 534 (champion net, the net being trained with its
optimizer state, the 150,000-position replay buffer and the log of all 534 iterations) is
attached to the GitHub release
[`training-it534`](https://github.com/ElPioterro/Splendor-AI/releases/tag/training-it534)
(40 MB). Unpack it into `runs/` and the trainer resumes where it stopped:

```
gh release download training-it534 -R ElPioterro/Splendor-AI     # or download it from the page
mkdir runs
tar -xzf splendor-training-it534.tar.gz -C runs                  # creates runs/az/
python -m splendor train --until 07:00                           # resumes at iteration 535
```

The current defaults (800 simulations, learning rate 1e-4) are the recipe that produced the
champion. On a laptop an iteration takes about an hour; on a 48-core server about 2.4 minutes.

## Training in the cloud

Self-play is CPU-bound; a 48-core Hetzner CCX63 runs an iteration in ~2.4 minutes (a laptop:
over an hour). `scripts/cloud/` makes runs cheap and safe to leave alone:

```
venv\Scripts\python scripts/cloud/deploy.py SERVER_IP HOURS     # upload code + state, start, sync
ssh root@SERVER_IP bash splendor/scripts/cloud/stop.sh            # end a run early (optional)
```

`deploy.py` uploads the committed code and the compressed training state, trains for HOURS in
tmux, and starts `sync.py` on the laptop, which copies the nets every 15 minutes and keeps the
laptop awake. When training ends the laptop fetches everything and the server **deletes itself**
through the Hetzner API (token in `~/.splendor_hcloud_token`), with a timer that deletes it an
hour after the planned end in any case, so an idle server never keeps billing.

## Layout

```
splendor/
  engine.py      rules: state, 72-action space, legal moves, determinize()
  data/          cards.json (official list), heuristic_weights.json (GA-tuned),
                 grandmaster.npz (bundled AlphaZero champion)
  heuristic.py   position evaluation used by greedy and MCTS
  agents.py      Random / Greedy / MCTS agents, make_agent(spec)
  arena.py       matches, Elo ladder
  tune.py        genetic algorithm for the heuristic weights
  az/            encode.py (state -> vector), net.py (torch + numpy), agent.py, train.py
  server.py      FastAPI backend;  web/ = browser front-end (no build step)
tests/           rules, agents, server
scripts/cloud/   deploy / sync / stop / self-delete for cloud training runs
docs/legacy/     design notes of the 2025 version;  docs/reference/ = rulebook and card list
```

## History

The 2025 version (genetic algorithm over a linear 1-ply agent, plus an experimental
neuroevolution branch) is kept in the tag `legacy-ga-v1` and the branch `nn-agent`. The 2026
revamp fixed its card data (61 of 90 cards were wrong) and several rule bugs, and replaced the
1-ply agent, which chose most non-buying moves at random, with tree search and self-play.

MIT licensed.
