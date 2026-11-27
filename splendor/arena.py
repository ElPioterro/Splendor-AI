"""Play agents against each other: single games, head-to-head matches and an Elo ladder.

Games run in parallel worker processes. Agents are passed as spec strings (see
agents.make_agent) so they can be rebuilt inside each worker.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .agents import make_agent
from .engine import State, apply_action, determinize, legal_actions, new_game

MAX_TURNS = 400  # safety cap (in player turns); real games last ~50-70


@dataclass
class GameResult:
    seed: int
    specs: list[str]
    winners: list[int]
    points: list[int]
    turns: int
    capped: bool = False
    actions: list[int] = field(default_factory=list)


def play_game(specs: list[str], seed: int, record: bool = False) -> GameResult:
    rng = random.Random(seed)
    s = new_game(len(specs), rng=rng)
    agents = [make_agent(sp, seed=seed * 31 + i) for i, sp in enumerate(specs)]
    actions = []
    while not s.done and s.turn < MAX_TURNS * len(specs):
        view = determinize(s, s.current, rng)
        a = agents[s.current].act(view)
        apply_action(s, a)
        if record:
            actions.append(a)
    capped = not s.done
    if capped:  # treat as finished: best score (then fewest cards) wins
        key = [(s.points[p], -len(s.bought[p])) for p in range(s.n_players)]
        winners = [p for p in range(s.n_players) if key[p] == max(key)]
    else:
        winners = list(s.winners)
    return GameResult(seed, specs, winners, s.points[:], s.turn, capped, actions)


def _play_pair(args) -> list[tuple[GameResult, int]]:
    a, b, seed = args
    # Same deal, both seat orders: removes first-player advantage and deal luck.
    # Returns (result, seat of agent a).
    return [(play_game([a, b], seed), 0), (play_game([b, a], seed), 1)]


def match(a: str, b: str, games: int = 100, seed: int = 0, workers: int | None = None,
          progress: bool = True) -> dict:
    """Head-to-head between two agent specs. `games` is rounded up to an even number."""
    pairs = [(a, b, seed + i) for i in range((games + 1) // 2)]
    score_a = 0.0
    results: list[GameResult] = []
    t0 = time.perf_counter()
    for res in _map(_play_pair, pairs, workers):
        for r, ia in res:
            results.append(r)
            if ia in r.winners:
                score_a += 1.0 / len(r.winners)
        if progress:
            n = len(results)
            print(f"\r  {a} vs {b}: {score_a:.1f}/{n} ({score_a / n:.0%})", end="", flush=True)
    if progress:
        print(f"  [{time.perf_counter() - t0:.0f}s]")
    n = len(results)
    p = score_a / n
    return {
        "a": a, "b": b, "games": n, "score_a": score_a, "win_rate_a": p,
        "elo_diff": _elo_from_p(p), "ci95": 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n),
        "avg_turns": sum(r.turns for r in results) / n / 2,
        "capped": sum(r.capped for r in results),
    }


def ladder(specs: list[str], games_per_pair: int = 40, seed: int = 0, workers: int | None = None,
           anchor: str | None = None, out: str | Path | None = None) -> dict[str, float]:
    """Round robin between all specs, then fit Elo ratings. The anchor (default: the first
    spec, usually 'random') is pinned at 0 Elo so ratings are comparable across runs."""
    anchor = anchor or specs[0]
    tally: dict[tuple[str, str], list[float]] = {}
    for a, b in itertools.combinations(specs, 2):
        r = match(a, b, games_per_pair, seed, workers)
        tally[(a, b)] = [r["score_a"], r["games"]]
    ratings = fit_elo(specs, tally, anchor)
    print(f"\nElo ladder ({anchor} = 0):")
    for sp, e in sorted(ratings.items(), key=lambda kv: -kv[1]):
        print(f"  {e:7.0f}  {sp}")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({
            "time": time.strftime("%Y-%m-%d %H:%M"), "ratings": ratings,
            "pairs": {f"{a} | {b}": v for (a, b), v in tally.items()},
        }, indent=2), encoding="utf-8")
    return ratings


def fit_elo(specs, tally, anchor, prior_games: float = 1.0, iters: int = 500) -> dict[str, float]:
    """Bradley-Terry fit by the MM algorithm. Each pair gets `prior_games` virtual drawn
    games so a 100% score gives a large but finite rating gap."""
    wins = {s: 0.0 for s in specs}
    games: dict[tuple[str, str], float] = {}
    for (a, b), (sa, n) in tally.items():
        wins[a] += sa + prior_games / 2
        wins[b] += n - sa + prior_games / 2
        games[(a, b)] = n + prior_games
    g = {s: 1.0 for s in specs}
    for _ in range(iters):
        new = {}
        for s in specs:
            denom = sum(n / (g[a] + g[b]) for (a, b), n in games.items() if s in (a, b))
            new[s] = wins[s] / denom if denom else g[s]
        g = new
    base = math.log10(g[anchor])
    return {s: 400 * (math.log10(g[s]) - base) for s in specs}


def _elo_from_p(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / p - 1)


def full_speed() -> None:
    """Opt this process out of Windows power throttling (EcoQoS). Windows 11 runs background
    processes without a visible window (training started hidden, pool workers) at low clock
    speed on the efficiency cores; this asks for normal speed for this process only (no
    system setting changes). Used as the initializer of every worker pool. No-op elsewhere."""
    if sys.platform != "win32":
        return
    import ctypes

    class State(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    st = State(1, 0x1, 0x0)  # control EXECUTION_SPEED, state off = never throttle
    k32 = ctypes.windll.kernel32
    k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))  # 4: ProcessPowerThrottling


def _map(fn, items, workers):
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers <= 1 or len(items) <= 1:
        for it in items:
            yield fn(it)
        return
    with ProcessPoolExecutor(workers, initializer=full_speed) as ex:
        yield from ex.map(fn, items)
