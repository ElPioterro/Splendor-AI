"""Hand-made position evaluation, used by the greedy agent and as the prior/value of MCTS.

The weights are the "DNA" that the genetic algorithm in splendor/tune.py optimises — the
same idea as the original PROMETHEUS agent, but now steering a search instead of choosing
moves on its own.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .engine import CARDS, GOLD, NOBLES, TARGET_POINTS, State

WEIGHTS_FILE = Path(__file__).parent / "data" / "heuristic_weights.json"

DEFAULT_WEIGHTS = {
    "points": 1.0,          # prestige points already scored
    "bonus": 0.6,           # each permanent bonus (first 4 of a colour)
    "bonus_extra": 0.15,    # each bonus beyond 4 of the same colour
    "token": 0.05,          # each coloured token held (mostly valued through "reach")
    "gold": 0.12,           # each gold token held
    "noble": 1.0,           # noble progress (scaled by closeness, max 3 per noble)
    "reach": 0.5,           # how soon the best cards on offer can be bought
    "reach_bonus": 0.5,     # value of a card's bonus when judging reachable cards
    "reserved": -0.3,       # each reserved card (they clog the 3 slots)
    "win": 6.0,             # bonus for having reached the target
    "value_scale": 2.5,     # score difference that maps to ~73% win chance
}


def load_weights(path: Path = WEIGHTS_FILE) -> dict:
    w = dict(DEFAULT_WEIGHTS)
    if Path(path).exists():
        w.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return w


def score(s: State, p: int, w: dict) -> float:
    """Absolute score of player p's position (higher is better)."""
    bon = s.bonuses[p]
    tok = s.tokens[p]
    gold = tok[GOLD]

    val = w["points"] * s.points[p]
    for c in range(5):
        b = bon[c]
        val += w["bonus"] * (b if b < 4 else 4) + w["bonus_extra"] * (b - 4 if b > 4 else 0)
    val += w["token"] * (tok[0] + tok[1] + tok[2] + tok[3] + tok[4]) + w["gold"] * gold

    # Nobles still on the table: worth more the closer the player is.
    noble_val = 0.0
    for nid in s.nobles:
        req = NOBLES[nid].requirement
        need = total = 0
        for c in range(5):
            if req[c]:
                total += req[c]
                if req[c] > bon[c]:
                    need += req[c] - bon[c]
        closeness = 1.0 - need / total
        noble_val += 3.0 * closeness * closeness
    val += w["noble"] * noble_val / max(1, len(s.nobles)) * 2.0

    # Reachability: value of the best 3 cards (face-up or own reserves) discounted by the
    # number of turns still needed to buy them (token-taking turns + the buying turn).
    best = [0.0, 0.0, 0.0]
    rb = w["reach_bonus"]
    for row in s.board:
        for cid in row:
            if cid >= 0:
                v = _reach_value(CARDS[cid], bon, tok, gold, rb)
                if v > best[0]:
                    best[0] = v
                    best.sort()
    for cid in s.reserved[p]:
        v = _reach_value(CARDS[cid], bon, tok, gold, rb)
        if v > best[0]:
            best[0] = v
            best.sort()
    val += w["reach"] * (best[0] + best[1] + best[2])
    val += w["reserved"] * len(s.reserved[p])
    if s.points[p] >= TARGET_POINTS:
        val += w["win"]
    return val


def _reach_value(card, bon, tok, gold, bonus_weight) -> float:
    short = 0
    for c in range(5):
        need = card.cost[c] - bon[c] - tok[c]
        if need > 0:
            short += need
    short -= gold
    turns = (short + 2) // 3 if short > 0 else 0
    return (card.points + bonus_weight) / (2.0 + turns)


def values(s: State, w: dict) -> list[float]:
    """Estimated win probability for every player (sums to 1)."""
    if s.done:
        return [1.0 / len(s.winners) if p in s.winners else 0.0 for p in range(s.n_players)]
    scores = [score(s, p, w) for p in range(s.n_players)]
    k = 1.0 / w["value_scale"]
    m = max(scores)
    exps = [math.exp((x - m) * k) for x in scores]
    tot = sum(exps)
    return [e / tot for e in exps]
