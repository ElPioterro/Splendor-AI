"""Genetic algorithm that tunes the heuristic weights (the agent's "DNA").

Each generation every candidate plays paired games (same deal, both seats) against the
current champion weights. The best candidates survive (elitism), parents are picked by
tournament, children are blended and mutated multiplicatively with an annealed sigma.
A candidate only replaces the champion after a larger confirmation match, so noise can't
crown a lucky candidate. The champion is written to splendor/data/heuristic_weights.json.

Evaluation games use a cheap agent (default: greedy) so many games fit in a generation;
pass --opponent "mcts:iters=60" to tune for the search agent directly (slower).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .arena import play_game
from .heuristic import DEFAULT_WEIGHTS, WEIGHTS_FILE, load_weights

TUNED_KEYS = [k for k in DEFAULT_WEIGHTS if k != "win"]
SEARCH_ONLY_KEYS = {"value_scale"}  # only affects MCTS; meaningless when evaluating with greedy
LOG_FILE = Path("runs/tune_log.csv")


def _pair(args) -> float:
    """Score of the candidate over one deal played from both seats."""
    kind, cand, champ, seed = args
    score = 0.0
    for seat in (0, 1):
        specs = [(kind, {"weights": champ})] * 2
        specs[seat] = (kind, {"weights": cand})
        r = play_game(specs, seed)
        if seat in r.winners:
            score += 1.0 / len(r.winners)
    return score


def _evaluate(pool, kind, cands, champ, games, seed) -> list[float]:
    pairs = max(1, games // 2)
    jobs = [(kind, c, champ, seed + j) for c in cands for j in range(pairs)]
    scores = list(pool.map(_pair, jobs, chunksize=max(1, len(jobs) // (4 * (os.cpu_count() or 2)))))
    return [sum(scores[i * pairs:(i + 1) * pairs]) / (2 * pairs) for i in range(len(cands))]


def _mutate(w: dict, sigma: float, rng: random.Random, keys: list[str]) -> dict:
    out = dict(w)
    for k in keys:
        if rng.random() < 0.5:
            v = out[k] * math.exp(rng.gauss(0, sigma))
            if rng.random() < 0.05:  # occasionally flip sign so a feature can turn into a penalty
                v = -v
            out[k] = v
    out["points"] = 1.0  # points are the unit of the scale
    return out


def _crossover(a: dict, b: dict, rng: random.Random) -> dict:
    t = rng.random()
    return {k: (a[k] * t + b[k] * (1 - t)) if k in TUNED_KEYS else a[k] for k in a}


def run(generations: int = 30, population: int = 24, games: int = 40, kind: str = "greedy",
        workers: int | None = None, seed: int = 1, confirm_games: int = 400) -> dict:
    rng = random.Random(seed)
    champ = load_weights()
    keys = [k for k in TUNED_KEYS if kind != "greedy" or k not in SEARCH_ONLY_KEYS]
    pop = [champ] + [_mutate(champ, 0.4, rng, keys) for _ in range(population - 1)]
    elite = max(2, population // 6)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_log = not LOG_FILE.exists()
    log = LOG_FILE.open("a", encoding="utf-8")
    if new_log:
        log.write("time,generation,best,mean,sigma,promoted\n")

    with ProcessPoolExecutor(workers) as pool:
        for gen in range(generations):
            t0 = time.perf_counter()
            sigma = 0.35 * (1 - gen / max(1, generations)) + 0.08
            fit = _evaluate(pool, kind, pop, champ, games, seed=10_000 * (gen + 1))
            order = sorted(range(len(pop)), key=lambda i: -fit[i])
            best_i = order[0]
            promoted = False
            if fit[best_i] > 0.55 and pop[best_i] is not champ:
                conf = _evaluate(pool, kind, [pop[best_i]], champ, confirm_games, seed=7_000_000 + gen)[0]
                if conf > 0.5 + 1.0 / math.sqrt(confirm_games):  # ~2 sigma
                    champ = pop[best_i]
                    promoted = True
                    _save(champ)
            print(f"gen {gen + 1:3d}/{generations}  best {fit[best_i]:.3f}  mean {sum(fit) / len(fit):.3f}"
                  f"  sigma {sigma:.2f}  {'NEW CHAMPION' if promoted else ''}  [{time.perf_counter() - t0:.0f}s]")
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{gen + 1},{fit[best_i]:.4f},"
                      f"{sum(fit) / len(fit):.4f},{sigma:.3f},{int(promoted)}\n")
            log.flush()

            survivors = [pop[i] for i in order[:elite]]
            nxt = [champ] + [w for w in survivors if w is not champ][: elite - 1]
            while len(nxt) < population:
                a = max(rng.sample(range(len(pop)), 3), key=lambda i: fit[i])
                b = max(rng.sample(range(len(pop)), 3), key=lambda i: fit[i])
                nxt.append(_mutate(_crossover(pop[a], pop[b], rng), sigma, rng, keys))
            pop = nxt
    log.close()
    print("champion weights:", json.dumps({k: round(v, 3) for k, v in champ.items()}))
    return champ


def _save(w: dict) -> None:
    WEIGHTS_FILE.write_text(json.dumps({k: round(v, 4) for k, v in w.items()}, indent=2) + "\n", encoding="utf-8")
