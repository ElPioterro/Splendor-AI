"""Splendor rules engine — the single source of truth for the game.

The state is kept in flat lists of ints so that copying it and generating moves is cheap;
tree search and self-play do both millions of times.

Rules implemented (base game, 2-4 players):
  * Take 3 tokens of different colours. If fewer than 3 colours are left in the bank,
    take one of each remaining colour instead.
  * Take 2 tokens of one colour, only if that pile holds at least 4 tokens.
  * Reserve a face-up card or the top card of a deck (max 3 reserved); take a gold token
    if any is left. Cards reserved from a deck stay hidden from the other players.
  * Buy a face-up or reserved card. Bonuses discount the cost; gold is a wildcard.
  * A player may end a turn with at most 10 tokens; above that they return tokens of
    their choice (one RETURN action per token).
  * At the end of a turn a player who meets a noble's requirement must take one noble
    (and chooses if several qualify). Nobles cannot be refused.
  * When a player reaches 15 points the current round is finished, so everybody has had
    the same number of turns. Most points wins; ties go to the fewest purchased cards;
    a remaining tie is shared.
  * A player with no legal action passes.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "cards.json"

COLORS = ("white", "blue", "green", "red", "black")
GOLD = 5  # index of gold in token arrays (colours are 0..4)
TOKEN_NAMES = COLORS + ("gold",)
TARGET_POINTS = 15
MAX_TOKENS = 10
MAX_RESERVED = 3
TOKENS_PER_COLOR = {2: 4, 3: 5, 4: 7}
GOLD_TOKENS = 5
BOARD_SLOTS = 4


@dataclass(frozen=True, slots=True)
class Card:
    id: int
    tier: int  # 1..3
    color: int  # 0..4
    points: int
    cost: tuple[int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class Noble:
    id: int
    points: int
    requirement: tuple[int, int, int, int, int]


def load_data(path: Path = DATA_FILE) -> tuple[tuple[Card, ...], tuple[Noble, ...]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cards = tuple(
        Card(c["id"], c["tier"], COLORS.index(c["color"]), c["points"], tuple(c["cost"]))
        for c in raw["cards"]
    )
    nobles = tuple(Noble(n["id"], n["points"], tuple(n["requirement"])) for n in raw["nobles"])
    assert all(c.id == i for i, c in enumerate(cards)) and all(n.id == i for i, n in enumerate(nobles))
    return cards, nobles


CARDS, NOBLES = load_data()

# --- Action space -------------------------------------------------------------------------
# Every action is an int in [0, N_ACTIONS). The layout is fixed so neural networks can use it.
TAKE3_COMBOS = tuple(combinations(range(5), 3))  # 10
TAKE2_COMBOS = tuple(combinations(range(5), 2))  # 10 (only when < 3 colours are available)
A_TAKE3 = 0
A_TAKE2_DIFF = A_TAKE3 + len(TAKE3_COMBOS)  # 10
A_TAKE1 = A_TAKE2_DIFF + len(TAKE2_COMBOS)  # 20 (only when 1 colour is available)
A_TAKE2_SAME = A_TAKE1 + 5  # 25
A_RESERVE = A_TAKE2_SAME + 5  # 30: + (tier-1)*4 + slot
A_RESERVE_DECK = A_RESERVE + 12  # 42: + (tier-1)
A_BUY = A_RESERVE_DECK + 3  # 45: + (tier-1)*4 + slot
A_BUY_RESERVED = A_BUY + 12  # 57: + reserved index
A_RETURN = A_BUY_RESERVED + 3  # 60: + token index (0..5, 5 = gold)
A_NOBLE = A_RETURN + 6  # 66: + index in the noble row
A_PASS = A_NOBLE + 5  # 71
N_ACTIONS = A_PASS + 1  # 72

# Turn phases. A turn is MAIN, then RETURN while above 10 tokens, then NOBLE if >1 qualifies.
MAIN, RETURN, NOBLE = 0, 1, 2


class State:
    """Complete game state. Card and noble fields hold ids into CARDS / NOBLES."""

    __slots__ = (
        "n_players", "bank", "tokens", "bonuses", "points", "bought", "reserved",
        "reserved_hidden", "player_nobles", "board", "decks", "nobles", "current",
        "turn", "phase", "end_triggered", "done", "winners",
    )

    def copy(self) -> "State":
        s = State.__new__(State)
        s.n_players = self.n_players
        s.bank = self.bank[:]
        s.tokens = [t[:] for t in self.tokens]
        s.bonuses = [b[:] for b in self.bonuses]
        s.points = self.points[:]
        s.bought = [b[:] for b in self.bought]
        s.reserved = [r[:] for r in self.reserved]
        s.reserved_hidden = [r[:] for r in self.reserved_hidden]
        s.player_nobles = [n[:] for n in self.player_nobles]
        s.board = [row[:] for row in self.board]
        s.decks = [d[:] for d in self.decks]
        s.nobles = self.nobles[:]
        s.current = self.current
        s.turn = self.turn
        s.phase = self.phase
        s.end_triggered = self.end_triggered
        s.done = self.done
        s.winners = self.winners
        return s

    # Convenience views ------------------------------------------------------------------
    def total_tokens(self, p: int) -> int:
        return sum(self.tokens[p])

    def round_number(self) -> int:
        return self.turn // self.n_players

    def to_dict(self) -> dict:
        """JSON-friendly snapshot of the full state (used by the web UI and logs)."""
        return {
            "n_players": self.n_players,
            "bank": self.bank,
            "players": [
                {
                    "tokens": self.tokens[p],
                    "bonuses": self.bonuses[p],
                    "points": self.points[p],
                    "bought": self.bought[p],
                    "reserved": self.reserved[p],
                    "reserved_hidden": self.reserved_hidden[p],
                    "nobles": self.player_nobles[p],
                }
                for p in range(self.n_players)
            ],
            "board": self.board,
            "deck_sizes": [len(d) for d in self.decks],
            "nobles": self.nobles,
            "current": self.current,
            "turn": self.turn,
            "phase": self.phase,
            "done": self.done,
            "winners": list(self.winners),
        }


def new_game(n_players: int = 2, seed: int | None = None, rng: random.Random | None = None) -> State:
    if n_players not in TOKENS_PER_COLOR:
        raise ValueError("Splendor is played by 2-4 players")
    rng = rng or random.Random(seed)
    s = State.__new__(State)
    s.n_players = n_players
    s.bank = [TOKENS_PER_COLOR[n_players]] * 5 + [GOLD_TOKENS]
    s.tokens = [[0] * 6 for _ in range(n_players)]
    s.bonuses = [[0] * 5 for _ in range(n_players)]
    s.points = [0] * n_players
    s.bought = [[] for _ in range(n_players)]
    s.reserved = [[] for _ in range(n_players)]
    s.reserved_hidden = [[] for _ in range(n_players)]
    s.player_nobles = [[] for _ in range(n_players)]
    s.decks = []
    s.board = []
    for tier in (1, 2, 3):
        deck = [c.id for c in CARDS if c.tier == tier]
        rng.shuffle(deck)
        s.board.append([deck.pop() for _ in range(BOARD_SLOTS)])
        s.decks.append(deck)
    s.nobles = rng.sample(range(len(NOBLES)), n_players + 1)
    s.current = 0
    s.turn = 0
    s.phase = MAIN
    s.end_triggered = False
    s.done = False
    s.winners = ()
    return s


# --- Move generation ------------------------------------------------------------------------

def can_afford(s: State, p: int, card_id: int) -> bool:
    cost = CARDS[card_id].cost
    tok = s.tokens[p]
    bon = s.bonuses[p]
    short = 0
    for c in range(5):
        need = cost[c] - bon[c] - tok[c]
        if need > 0:
            short += need
    return short <= tok[GOLD]


def legal_actions(s: State) -> list[int]:
    if s.done:
        return []
    p = s.current
    if s.phase == RETURN:
        return [A_RETURN + t for t in range(6) if s.tokens[p][t] > 0]
    if s.phase == NOBLE:
        return [A_NOBLE + i for i in eligible_nobles(s, p)]

    acts: list[int] = []
    bank = s.bank
    avail = [c for c in range(5) if bank[c] > 0]
    if len(avail) >= 3:
        for i, combo in enumerate(TAKE3_COMBOS):
            if bank[combo[0]] and bank[combo[1]] and bank[combo[2]]:
                acts.append(A_TAKE3 + i)
    elif len(avail) == 2:
        acts.append(A_TAKE2_DIFF + TAKE2_COMBOS.index(tuple(avail)))
    elif len(avail) == 1:
        acts.append(A_TAKE1 + avail[0])
    for c in range(5):
        if bank[c] >= 4:
            acts.append(A_TAKE2_SAME + c)
    if len(s.reserved[p]) < MAX_RESERVED:
        for t in range(3):
            for slot, cid in enumerate(s.board[t]):
                if cid >= 0:
                    acts.append(A_RESERVE + t * 4 + slot)
        for t in range(3):
            if s.decks[t]:
                acts.append(A_RESERVE_DECK + t)
    for t in range(3):
        for slot, cid in enumerate(s.board[t]):
            if cid >= 0 and can_afford(s, p, cid):
                acts.append(A_BUY + t * 4 + slot)
    for i, cid in enumerate(s.reserved[p]):
        if can_afford(s, p, cid):
            acts.append(A_BUY_RESERVED + i)
    if not acts:
        acts.append(A_PASS)
    return acts


def eligible_nobles(s: State, p: int) -> list[int]:
    """Indices (into s.nobles) of nobles player p currently qualifies for."""
    bon = s.bonuses[p]
    out = []
    for i, nid in enumerate(s.nobles):
        req = NOBLES[nid].requirement
        if bon[0] >= req[0] and bon[1] >= req[1] and bon[2] >= req[2] and bon[3] >= req[3] and bon[4] >= req[4]:
            out.append(i)
    return out


# --- Applying actions --------------------------------------------------------------------

def apply_action(s: State, a: int, check: bool = True) -> None:
    """Apply a legal action in place. Raises ValueError on an illegal action.
    Search code that already took `a` from legal_actions() passes check=False to skip
    re-generating the move list."""
    if s.done:
        raise ValueError("game is over")
    p = s.current
    if s.phase == RETURN:
        t = a - A_RETURN
        if not (0 <= t < 6) or s.tokens[p][t] <= 0:
            raise ValueError(f"illegal return action {a}")
        s.tokens[p][t] -= 1
        s.bank[t] += 1
        if sum(s.tokens[p]) <= MAX_TOKENS:
            _resolve_nobles(s)
        return
    if s.phase == NOBLE:
        i = a - A_NOBLE
        if i not in eligible_nobles(s, p):
            raise ValueError(f"illegal noble action {a}")
        _take_noble(s, p, i)
        _end_turn(s)
        return

    if check and a not in legal_actions(s):
        raise ValueError(f"illegal action {a} ({describe_action(s, a)})")
    tok, bank = s.tokens[p], s.bank
    if a < A_TAKE2_DIFF:
        for c in TAKE3_COMBOS[a - A_TAKE3]:
            bank[c] -= 1
            tok[c] += 1
    elif a < A_TAKE1:
        for c in TAKE2_COMBOS[a - A_TAKE2_DIFF]:
            bank[c] -= 1
            tok[c] += 1
    elif a < A_TAKE2_SAME:
        c = a - A_TAKE1
        bank[c] -= 1
        tok[c] += 1
    elif a < A_RESERVE:
        c = a - A_TAKE2_SAME
        bank[c] -= 2
        tok[c] += 2
    elif a < A_RESERVE_DECK:
        t, slot = divmod(a - A_RESERVE, 4)
        s.reserved[p].append(s.board[t][slot])
        s.reserved_hidden[p].append(False)
        _refill(s, t, slot)
        _take_gold(s, p)
    elif a < A_BUY:
        t = a - A_RESERVE_DECK
        s.reserved[p].append(s.decks[t].pop())
        s.reserved_hidden[p].append(True)
        _take_gold(s, p)
    elif a < A_BUY_RESERVED:
        t, slot = divmod(a - A_BUY, 4)
        cid = s.board[t][slot]
        _pay_and_take(s, p, cid)
        _refill(s, t, slot)
    elif a < A_RETURN:
        i = a - A_BUY_RESERVED
        cid = s.reserved[p].pop(i)
        s.reserved_hidden[p].pop(i)
        _pay_and_take(s, p, cid)
    # A_PASS: nothing happens.

    if sum(tok) > MAX_TOKENS:
        s.phase = RETURN
    else:
        _resolve_nobles(s)


def _take_gold(s: State, p: int) -> None:
    if s.bank[GOLD] > 0:
        s.bank[GOLD] -= 1
        s.tokens[p][GOLD] += 1


def _refill(s: State, t: int, slot: int) -> None:
    s.board[t][slot] = s.decks[t].pop() if s.decks[t] else -1


def _pay_and_take(s: State, p: int, cid: int) -> None:
    """Pay for a card using coloured tokens first and gold for the rest (gold is always worth
    at least as much as a coloured token, so this is never worse than any other payment)."""
    card = CARDS[cid]
    tok, bon, bank = s.tokens[p], s.bonuses[p], s.bank
    gold = 0
    for c in range(5):
        need = card.cost[c] - bon[c]
        if need > 0:
            paid = need if tok[c] >= need else tok[c]
            tok[c] -= paid
            bank[c] += paid
            gold += need - paid
    tok[GOLD] -= gold
    bank[GOLD] += gold
    bon[card.color] += 1
    s.points[p] += card.points
    s.bought[p].append(cid)


def _take_noble(s: State, p: int, i: int) -> None:
    nid = s.nobles.pop(i)
    s.player_nobles[p].append(nid)
    s.points[p] += NOBLES[nid].points


def _resolve_nobles(s: State) -> None:
    p = s.current
    el = eligible_nobles(s, p)
    if len(el) > 1:
        s.phase = NOBLE
        return
    if el:
        _take_noble(s, p, el[0])
    _end_turn(s)


def _end_turn(s: State) -> None:
    p = s.current
    if s.points[p] >= TARGET_POINTS:
        s.end_triggered = True
    s.phase = MAIN
    s.turn += 1
    s.current = (p + 1) % s.n_players
    if s.end_triggered and s.current == 0:  # the round is complete
        s.done = True
        s.winners = compute_winners(s)


def compute_winners(s: State) -> tuple[int, ...]:
    key = [(s.points[p], -len(s.bought[p])) for p in range(s.n_players)]
    best = max(key)
    return tuple(p for p in range(s.n_players) if key[p] == best)


# --- Hidden information --------------------------------------------------------------------

def determinize(s: State, observer: int, rng: random.Random) -> State:
    """Return a copy of `s` in which everything `observer` cannot see is re-dealt at random:
    the order of each deck and the opponents' face-down reserved cards. Agents are only ever
    given determinized states, so they cannot peek at hidden cards."""
    d = s.copy()
    for t in range(3):
        pool = d.decks[t][:]
        slots = []
        for q in range(d.n_players):
            if q == observer:
                continue
            for i, cid in enumerate(d.reserved[q]):
                if d.reserved_hidden[q][i] and CARDS[cid].tier == t + 1:
                    pool.append(cid)
                    slots.append((q, i))
        rng.shuffle(pool)
        for q, i in slots:
            d.reserved[q][i] = pool.pop()
        d.decks[t] = pool
    return d


# --- Human-readable descriptions -----------------------------------------------------------

def card_str(cid: int) -> str:
    c = CARDS[cid]
    cost = " ".join(f"{n}{COLORS[i][0].upper()}" for i, n in enumerate(c.cost) if n)
    return f"T{c.tier} {COLORS[c.color]} {c.points}pt [{cost}]"


def action_info(s: State, a: int) -> dict:
    """Structured description of action `a` in state `s` (before it is applied), for UIs.
    A card reserved blind from a deck is not revealed (card is None)."""
    p = s.current
    info: dict = {"id": a, "text": describe_action(s, a)}
    if a < A_TAKE2_DIFF:
        info.update(kind="take", tokens=list(TAKE3_COMBOS[a]))
    elif a < A_TAKE1:
        info.update(kind="take", tokens=list(TAKE2_COMBOS[a - A_TAKE2_DIFF]))
    elif a < A_TAKE2_SAME:
        info.update(kind="take", tokens=[a - A_TAKE1])
    elif a < A_RESERVE:
        info.update(kind="take", tokens=[a - A_TAKE2_SAME] * 2)
    elif a < A_RESERVE_DECK:
        t, slot = divmod(a - A_RESERVE, 4)
        info.update(kind="reserve", tier=t + 1, slot=slot, card=s.board[t][slot])
    elif a < A_BUY:
        info.update(kind="reserve_deck", tier=a - A_RESERVE_DECK + 1, card=None)
    elif a < A_BUY_RESERVED:
        t, slot = divmod(a - A_BUY, 4)
        info.update(kind="buy", tier=t + 1, slot=slot, card=s.board[t][slot])
    elif a < A_RETURN:
        i = a - A_BUY_RESERVED
        info.update(kind="buy_reserved", index=i, card=s.reserved[p][i])
    elif a < A_NOBLE:
        info.update(kind="return", token=a - A_RETURN)
    elif a < A_PASS:
        i = a - A_NOBLE
        info.update(kind="noble", index=i, noble=s.nobles[i])
    else:
        info.update(kind="pass")
    return info


def describe_action(s: State, a: int) -> str:
    p = s.current
    if a < A_TAKE2_DIFF:
        return "take " + "+".join(COLORS[c] for c in TAKE3_COMBOS[a])
    if a < A_TAKE1:
        return "take " + "+".join(COLORS[c] for c in TAKE2_COMBOS[a - A_TAKE2_DIFF])
    if a < A_TAKE2_SAME:
        return f"take {COLORS[a - A_TAKE1]}"
    if a < A_RESERVE:
        return f"take 2 {COLORS[a - A_TAKE2_SAME]}"
    if a < A_RESERVE_DECK:
        t, slot = divmod(a - A_RESERVE, 4)
        return f"reserve {card_str(s.board[t][slot])}" if s.board[t][slot] >= 0 else "reserve ?"
    if a < A_BUY:
        return f"reserve from tier {a - A_RESERVE_DECK + 1} deck"
    if a < A_BUY_RESERVED:
        t, slot = divmod(a - A_BUY, 4)
        return f"buy {card_str(s.board[t][slot])}" if s.board[t][slot] >= 0 else "buy ?"
    if a < A_RETURN:
        i = a - A_BUY_RESERVED
        return f"buy reserved {card_str(s.reserved[p][i])}" if i < len(s.reserved[p]) else "buy reserved ?"
    if a < A_NOBLE:
        return f"return {TOKEN_NAMES[a - A_RETURN]}"
    if a < A_PASS:
        i = a - A_NOBLE
        return f"take noble #{s.nobles[i]}" if i < len(s.nobles) else "noble ?"
    return "pass"
