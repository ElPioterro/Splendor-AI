"""AlphaZero self-play training loop (CPU friendly).

Each iteration:
  1. self-play: worker processes play games and record (state, search visit distribution,
     final result, search value). Only a random `--record` fraction of moves get a full
     search and are recorded; the rest are played with a quick search (playout cap
     randomisation, as in KataGo). Each game then adds only ~15 positions that all share
     its result, so the buffer covers many more games and the net can't just learn which
     game a position came from. The first `--bootstrap` iterations use the heuristic MCTS agent as the
     player ("expert iteration"), so the network doesn't start from random play; `--teach N`
     does the same for the next N iterations of a resumed run, with a strong teacher
     (`--teacher-sims`), so the net can learn from a better player than itself;
  2. train the network on the replay buffer (policy cross-entropy + value MSE). The value
     target mixes the final result with the search's own estimate at that move (`--q-mix`):
     a game's result is shared by all ~60 of its positions, so on its own it is noisy and
     easy to memorise;
  3. gate: the new network plays the current best and becomes best only if it wins clearly
     (its score minus `--gate-z` standard errors is above 50%), not on a lucky run;
  4. every `--baseline-every` iterations, best plays a fixed MCTS baseline (dashboard curve).

Everything lives in --out (default runs/az): latest.pt/.npz, best.npz, buffer.npz, log.csv.
Re-running the command resumes where it stopped.

    python -m splendor train --iterations 40
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..agents import MCTSAgent
from ..arena import MAX_TURNS, full_speed, match
from ..engine import N_ACTIONS, apply_action, determinize, new_game
from .agent import AlphaZeroAgent
from .encode import STATE_DIM, encode

LOG_FIELDS = ["iteration", "time", "player", "games", "positions", "buffer", "policy_loss", "value_loss",
              "fresh_value_loss", "score_vs_best", "promoted", "score_vs_baseline", "minutes"]


# ---------------------------------------------------------------- self-play

def selfplay_game(args) -> tuple[list, list, list, list]:
    """Play one game; return (states, policies, results, search values), the last two in
    [-1, 1] from the point of view of the player to move."""
    kind, model, sims, seed, temp_moves, record, fast_sims = args
    rng = random.Random(seed)
    s = new_game(2, rng=rng)
    if kind == "mcts":
        agents = [MCTSAgent(iters=sims, seed=seed + i) for i in range(2)]
    else:
        agents = [AlphaZeroAgent(model, iters=sims, noise_frac=0.25, seed=seed + i) for i in range(2)]
    xs, pis, qs, players = [], [], [], []
    moves = 0
    while not s.done and s.turn < MAX_TURNS * 2:
        ag = agents[s.current]
        explore = moves < temp_moves
        full = rng.random() < record
        ag.iters = sims if full else fast_sims
        if kind != "mcts":
            ag.temperature = 1.0 if explore else 0.0
            ag.noise_frac = 0.25 if full else 0.0
        view = determinize(s, s.current, rng)
        a = ag.act(view)
        info = ag.info()
        if kind == "mcts":
            visits = info.get("visits") or {a: 1}  # forced move: no search was run
            pi = np.zeros(N_ACTIONS, dtype=np.float32)
            for k, n in visits.items():
                pi[k] = n
            pi /= pi.sum()
            if explore and len(visits) > 1:  # sample proportionally to visits for variety
                a = int(np.random.default_rng(seed + moves).choice(N_ACTIONS, p=pi))
        else:
            pi = info["policy"]
        if full and info.get("simulations", 0) > 0:  # skip quick searches and forced moves
            xs.append(encode(s))
            pis.append(pi)
            qs.append(2.0 * info["win_estimate"] - 1.0)
            players.append(s.current)
        apply_action(s, a)
        moves += 1
    if s.done:
        winners = s.winners
    else:
        key = [(s.points[p], -len(s.bought[p])) for p in range(2)]
        winners = tuple(p for p in range(2) if key[p] == max(key))
    zs = [0.0 if len(winners) > 1 else (1.0 if p in winners else -1.0) for p in players]
    return xs, pis, zs, qs


# ---------------------------------------------------------------- training

def train_net(out: Path, X, P, Z, steps: int, batch: int, lr: float, weight_decay: float,
              fresh: tuple[np.ndarray, np.ndarray], new_net_steps: int = 0) -> tuple[float, float, float]:
    """Train `steps` minibatches sampled uniformly from the buffer (Z: value targets).
    Returns (policy loss, value loss, value loss on `fresh` positions measured *before*
    training). The fresh loss is not inflated by memorisation, so a gap between it and the
    training value loss means the net is overfitting the buffer.
    If latest.pt is missing or has a different size than net.HIDDEN x net.BLOCKS, a new net
    is started and gets `new_net_steps` extra minibatches to learn the whole buffer first.
    The optimizer state is kept in latest_opt.pt between iterations: a fresh AdamW every
    iteration (only ~60-120 minibatches) never gets good moment estimates."""
    import torch
    from .net import build_torch_net, export_numpy

    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    net = build_torch_net()
    latest, opt_path = out / "latest.pt", out / "latest_opt.pt"
    new_net = False
    try:
        net.load_state_dict(torch.load(latest))
    except (FileNotFoundError, RuntimeError):  # RuntimeError: saved net has another size
        print(f"  starting a new network, {new_net_steps} extra minibatches on the buffer")
        steps += new_net_steps
        new_net = True
    net.eval()
    with torch.no_grad():
        _, v = net(torch.from_numpy(fresh[0]))
        fresh_vl = float(((v - torch.from_numpy(fresh[1])) ** 2).mean())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    if not new_net and opt_path.exists():
        try:
            opt.load_state_dict(torch.load(opt_path))
        except (RuntimeError, ValueError, KeyError):
            print("  optimizer state does not fit the network; starting a new one")
        for g in opt.param_groups:  # the saved state carries the old lr: use the current one
            g["lr"], g["weight_decay"] = lr, weight_decay
    Xt, Pt, Zt = torch.from_numpy(X), torch.from_numpy(P), torch.from_numpy(Z)
    n = len(Xt)
    pl_sum = vl_sum = 0.0
    net.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,))
        logits, v = net(Xt[idx])
        pl = -(Pt[idx] * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
        vl = ((v - Zt[idx]) ** 2).mean()
        loss = pl + vl
        opt.zero_grad()
        loss.backward()
        opt.step()
        pl_sum += pl.item()
        vl_sum += vl.item()
    torch.save(net.state_dict(), latest)
    torch.save(opt.state_dict(), opt_path)
    export_numpy(net, out / "latest.npz")
    return pl_sum / max(1, steps), vl_sum / max(1, steps), fresh_vl


# ---------------------------------------------------------------- main loop

def gate_passed(score: float, games: int, z: float) -> bool:
    """True if `score` over `games` beats 50% by more than z standard errors (taken at
    p = 0.5, i.e. assuming the two nets are equally strong)."""
    return score - z * 0.5 / math.sqrt(games) > 0.5


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no power settings are changed;
    the request ends with the process; it keeps the screen on). Closing the lid or pressing power still sleeps."""
    if sys.platform != "win32":
        print("--keep-awake only works on Windows; ignoring.")
        return
    import ctypes

    # ES_DISPLAY_REQUIRED too: on Modern Standby laptops a display timeout puts the system to sleep
    es_continuous, es_system_required, es_display_required = 0x80000000, 0x00000001, 0x00000002
    if ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required | es_display_required):
        print("Keeping the computer awake while training.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m splendor train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=None,
                    help="maximum iterations to run (default: 40, or no limit when --until is given)")
    ap.add_argument("--until", default=None, metavar="HH:MM",
                    help="don't start an iteration that would end after this local time")
    ap.add_argument("--games", type=int, default=360, help="self-play games per iteration")
    ap.add_argument("--sims", type=int, default=800,
                    help="simulations per recorded move in self-play (more search = better targets)")
    ap.add_argument("--record", type=float, default=0.25, help="fraction of moves searched fully and recorded")
    ap.add_argument("--fast-sims", type=int, default=64, help="simulations for the other (unrecorded) moves")
    ap.add_argument("--bootstrap", type=int, default=3, help="initial iterations played by heuristic MCTS")
    ap.add_argument("--bootstrap-sims", type=int, default=300)
    ap.add_argument("--teach", type=int, default=0,
                    help="the next N iterations learn from heuristic MCTS games instead of self-play")
    ap.add_argument("--teacher-sims", type=int, default=1600, help="simulations per recorded move of the teacher")
    ap.add_argument("--temp-moves", type=int, default=16, help="exploratory (sampled) moves per game")
    ap.add_argument("--buffer", type=int, default=150_000, help="replay buffer size (positions)")
    ap.add_argument("--reuse", type=float, default=3.0,
                    help="training samples per new position (minibatches = reuse * new / batch)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="AdamW learning rate (1e-3 until iteration 436; dropping to 1e-4 gave +65 Elo)")
    ap.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay (regularisation)")
    ap.add_argument("--q-mix", type=float, default=0.75,
                    help="value target = (1 - q) * game result + q * search value at that move")
    ap.add_argument("--gate-games", type=int, default=200, help="games between the new net and the best")
    ap.add_argument("--gate-z", type=float, default=1.65,
                    help="promote only if score - z * standard error > 50%% (1.65: 95%% one-sided)")
    ap.add_argument("--new-net-steps", type=int, default=3000,
                    help="extra minibatches when a new (e.g. resized) network is started")
    ap.add_argument("--eval-sims", type=int, default=200)
    ap.add_argument("--baseline", default="mcts:iters=400")
    ap.add_argument("--baseline-games", type=int, default=100)
    ap.add_argument("--baseline-every", type=int, default=4)
    ap.add_argument("-j", "--workers", type=int, default=None)
    ap.add_argument("--out", default="runs/az")
    ap.add_argument("--keep-awake", action="store_true", help="prevent idle sleep while training (Windows)")
    a = ap.parse_args(argv)
    if a.iterations is None:  # a deadline alone must not be cut short by the default cap
        a.iterations = 10**6 if a.until else 40
    full_speed()  # the torch training step runs in this process
    if a.keep_awake:
        keep_awake()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    log_path = out / "log.csv"
    done_iters = 0
    if log_path.exists():
        with log_path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_rows = list(reader)
            old_fields = reader.fieldnames
        done_iters = len(old_rows)
        if old_fields != LOG_FIELDS:  # log written by an older version: rewrite with new columns
            with log_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                w.writeheader()
                for r in old_rows:
                    w.writerow({k: r.get(k, "") for k in LOG_FIELDS})
    teach_until = done_iters + a.teach
    deadline = None
    if a.until:
        hh, mm = map(int, a.until.split(":"))
        now = dt.datetime.now()
        deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if deadline <= now:
            deadline += dt.timedelta(days=1)
        print(f"Training until {deadline:%Y-%m-%d %H:%M}")
    last_minutes = 0.0
    buf_path = out / "buffer.npz"
    if buf_path.exists():
        b = np.load(buf_path)
        X, P, Z = b["X"], b["P"], b["Z"]
        Q = b["Q"] if "Q" in b else Z.copy()  # older buffers have no search values
    else:
        X = np.zeros((0, STATE_DIM), np.float32)
        P = np.zeros((0, N_ACTIONS), np.float32)
        Z = np.zeros((0,), np.float32)
        Q = np.zeros((0,), np.float32)
    print(f"AlphaZero training in {out}, resuming after {done_iters} iterations, buffer {len(X)} positions, "
          f"{workers} workers")

    for it in range(done_iters + 1, done_iters + a.iterations + 1):
        if deadline and dt.datetime.now() + dt.timedelta(minutes=last_minutes) > deadline:
            print(f"Stopping: the next iteration would end after {deadline:%H:%M}.")
            break
        t0 = time.perf_counter()
        teaching = it <= teach_until
        use_net = it > a.bootstrap and not teaching and (out / "best.npz").exists()
        kind = "az" if use_net else "mcts"
        model = str(out / "best.npz")
        if use_net:
            sims, record, fast_sims = a.sims, a.record, min(a.fast_sims, a.sims)
        elif teaching:
            sims, record, fast_sims = a.teacher_sims, a.record, min(a.fast_sims, a.teacher_sims)
        else:
            sims, record, fast_sims = a.bootstrap_sims, 1.0, a.bootstrap_sims
        jobs = [(kind, model, sims, it * 100_000 + g, a.temp_moves, record, fast_sims) for g in range(a.games)]
        xs, ps, zs, qs = [], [], [], []
        with ProcessPoolExecutor(workers, initializer=full_speed) as ex:
            for k, (gx, gp, gz, gq) in enumerate(ex.map(selfplay_game, jobs), 1):
                xs += gx
                ps += gp
                zs += gz
                qs += gq
                print(f"\r  it {it}: self-play ({kind}, {sims} sims) {k}/{a.games} games, {len(xs)} positions",
                      end="", flush=True)
        print()
        X = np.concatenate([X, np.stack(xs)])[-a.buffer:]
        P = np.concatenate([P, np.stack(ps)])[-a.buffer:]
        Z = np.concatenate([Z, np.asarray(zs, np.float32)])[-a.buffer:]
        Q = np.concatenate([Q, np.asarray(qs, np.float32)])[-a.buffer:]
        np.savez(buf_path, X=X, P=P, Z=Z, Q=Q)

        steps = max(1, math.ceil(a.reuse * len(xs) / a.batch))
        fresh = (np.stack(xs), np.asarray(zs, np.float32))
        target = ((1 - a.q_mix) * Z + a.q_mix * Q).astype(np.float32)
        pl, vl, fvl = train_net(out, X, P, target, steps, a.batch, a.lr, a.weight_decay, fresh,
                                a.new_net_steps)
        print(f"  it {it}: {steps} minibatches from {len(X)} positions, policy loss {pl:.3f}, "
              f"value loss {vl:.3f} (fresh games {fvl:.3f})")

        latest_spec = f"az:model={(out / 'latest.npz').as_posix()},iters={a.eval_sims}"
        best_spec = f"az:model={(out / 'best.npz').as_posix()},iters={a.eval_sims}"
        score_vs_best = ""
        promoted = 0
        if not (out / "best.npz").exists():
            shutil.copy(out / "latest.npz", out / "best.npz")
            promoted = 1
        elif it > a.bootstrap:
            r = match(latest_spec, best_spec, a.gate_games, seed=it * 1000, workers=workers)
            score_vs_best = f"{r['win_rate_a']:.3f}"
            if gate_passed(r["win_rate_a"], r["games"], a.gate_z):
                shutil.copy(out / "latest.npz", out / "best.npz")
                promoted = 1
        else:  # during bootstrap the newest net is always the best guess
            shutil.copy(out / "latest.npz", out / "best.npz")
            promoted = 1

        score_vs_baseline = ""
        if it % a.baseline_every == 0 or it == done_iters + a.iterations:
            r = match(best_spec, a.baseline, a.baseline_games, seed=99_000 + it, workers=workers)
            score_vs_baseline = f"{r['win_rate_a']:.3f}"

        minutes = last_minutes = (time.perf_counter() - t0) / 60
        row = dict(iteration=it, time=time.strftime("%Y-%m-%d %H:%M"), player=kind, games=a.games,
                   positions=len(xs), buffer=len(X), policy_loss=f"{pl:.4f}", value_loss=f"{vl:.4f}",
                   fresh_value_loss=f"{fvl:.4f}",
                   score_vs_best=score_vs_best, promoted=promoted, score_vs_baseline=score_vs_baseline,
                   minutes=f"{minutes:.1f}")
        new = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  it {it} done in {minutes:.1f} min, vs best {score_vs_best or '-'}"
              f"{' (promoted)' if promoted else ''}, vs baseline {score_vs_baseline or '-'}")
