"""Turn a game state into the network's input vector (2-player games).

Everything is from the point of view of the player to move ("me" first, then the opponent),
so the network learns one policy for both seats. Hidden information is never encoded:
the opponent's blind reserves contribute only their tier.
"""

from __future__ import annotations

import numpy as np

from ..engine import CARDS, GOLD, NOBLES, State

CARD_DIM = 20
RESERVED_DIM = CARD_DIM + 3  # + hidden-tier one-hot
NOBLE_DIM = 8
PLAYER_DIM = 14
GLOBAL_DIM = 6 + 3 + 3 + 3
STATE_DIM = 12 * CARD_DIM + 6 * RESERVED_DIM + 5 * NOBLE_DIM + 2 * PLAYER_DIM + GLOBAL_DIM


def _card(out: list, cid: int, me_bon, me_tok, op_bon, op_tok) -> None:
    c = CARDS[cid]
    out.append(1.0)
    col = [0.0] * 5
    col[c.color] = 1.0
    out += col
    out.append(c.points / 5.0)
    short_me = 0
    for k in range(5):
        out.append(c.cost[k] / 7.0)
    for k in range(5):
        miss = c.cost[k] - me_bon[k] - me_tok[k]
        miss = miss if miss > 0 else 0
        short_me += miss
        out.append(miss / 7.0)
    short_op = 0
    for k in range(5):
        miss = c.cost[k] - op_bon[k] - op_tok[k]
        if miss > 0:
            short_op += miss
    short_me -= me_tok[GOLD]
    short_op -= op_tok[GOLD]
    out.append(max(short_me, 0) / 10.0)
    out.append(1.0 if short_me <= 0 else 0.0)
    out.append(1.0 if short_op <= 0 else 0.0)


def encode(s: State) -> np.ndarray:
    me = s.current
    op = 1 - me
    me_bon, me_tok = s.bonuses[me], s.tokens[me]
    op_bon, op_tok = s.bonuses[op], s.tokens[op]
    out: list[float] = []

    for t in range(3):
        for cid in s.board[t]:
            if cid >= 0:
                _card(out, cid, me_bon, me_tok, op_bon, op_tok)
            else:
                out += [0.0] * CARD_DIM

    for p, see_hidden in ((me, True), (op, False)):
        res = s.reserved[p]
        for i in range(3):
            if i < len(res):
                if see_hidden or not s.reserved_hidden[p][i]:
                    # "missing tokens" features are from the owner's point of view
                    if p == me:
                        _card(out, res[i], me_bon, me_tok, op_bon, op_tok)
                    else:
                        _card(out, res[i], op_bon, op_tok, me_bon, me_tok)
                    out += [0.0, 0.0, 0.0]
                else:
                    out += [0.0] * CARD_DIM
                    tier = [0.0, 0.0, 0.0]
                    tier[CARDS[res[i]].tier - 1] = 1.0
                    out += tier
            else:
                out += [0.0] * RESERVED_DIM

    for i in range(5):
        if i < len(s.nobles):
            req = NOBLES[s.nobles[i]].requirement
            out.append(1.0)
            out += [r / 4.0 for r in req]
            out.append(sum(max(0, req[k] - me_bon[k]) for k in range(5)) / 8.0)
            out.append(sum(max(0, req[k] - op_bon[k]) for k in range(5)) / 8.0)
        else:
            out += [0.0] * NOBLE_DIM

    for p in (me, op):
        out += [t / 7.0 for t in s.tokens[p]]
        out += [b / 7.0 for b in s.bonuses[p]]
        out.append(s.points[p] / 15.0)
        out.append(len(s.reserved[p]) / 3.0)
        out.append(len(s.player_nobles[p]) / 3.0)

    out += [b / 7.0 for b in s.bank]
    out += [len(d) / 40.0 for d in s.decks]
    phase = [0.0, 0.0, 0.0]
    phase[s.phase] = 1.0
    out += phase
    out.append(min(s.turn, 120) / 120.0)
    out.append(1.0 if s.end_triggered else 0.0)
    out.append(1.0 if me == 0 else 0.0)
    return np.asarray(out, dtype=np.float32)
