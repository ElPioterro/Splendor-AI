"""Agents. Every agent implements `act(state) -> action` for state.current.

Agents are only ever given a determinized copy of the real state (see engine.determinize),
so they can do anything they like with it without seeing hidden cards.

Agents are built from short spec strings so they can be passed to worker processes and
typed on the command line: "random", "greedy", "mcts", "mcts:iters=2000",
"mcts:time=1.5", "az:model=runs/az/best.pt,iters=400" (see make_agent).
"""

from __future__ import annotations

import math
import random
import time

from .engine import State, apply_action, determinize, legal_actions
from . import heuristic


class Agent:
    name = "agent"

    def act(self, s: State) -> int:
        raise NotImplementedError

    def info(self) -> dict:
        """Optional details about the last decision (shown in the UI)."""
        return {}


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, s: State) -> int:
        return self.rng.choice(legal_actions(s))


class GreedyAgent(Agent):
    """1-ply lookahead: plays the action whose resulting position the heuristic likes best
    (relative to the strongest opponent)."""

    name = "greedy"

    def __init__(self, seed: int | None = None, weights: dict | None = None):
        self.rng = random.Random(seed)
        self.w = weights or heuristic.load_weights()

    def _rel(self, s: State, p: int) -> float:
        mine = heuristic.score(s, p, self.w)
        other = max(heuristic.score(s, q, self.w) for q in range(s.n_players) if q != p)
        return mine - other

    def act(self, s: State) -> int:
        p = s.current
        best, best_v = [], -math.inf
        for a in legal_actions(s):
            c = s.copy()
            apply_action(c, a, check=False)
            v = self._rel(c, p) + self.rng.random() * 1e-6
            if v > best_v:
                best, best_v = [a], v
        return best[0]


class _Node:
    __slots__ = ("prior", "value0", "N", "W", "children", "visits")

    def __init__(self):
        self.prior: dict[int, float] | None = None  # None until expanded
        self.value0: dict[int, list[float]] = {}  # static evaluation of each child
        self.N: dict[int, int] = {}
        self.W: dict[int, float] = {}
        self.children: dict[int, _Node] = {}
        self.visits = 0


class MCTSAgent(Agent):
    """Information-set MCTS with PUCT selection.

    Every simulation re-deals the hidden cards (determinization) so the search never relies
    on information the player doesn't have. Node expansion evaluates every child with an
    evaluator that returns (priors, child values); here it is the heuristic, and the
    AlphaZero agent plugs a neural network into the same search.
    """

    name = "mcts"

    def __init__(self, iters: int = 1500, time_limit: float | None = None, c_puct: float = 1.4,
                 prior_temp: float = 0.08, seed: int | None = None, weights: dict | None = None):
        self.iters = iters
        self.time_limit = time_limit
        self.c_puct = c_puct
        self.prior_temp = prior_temp
        self.rng = random.Random(seed)
        self.w = weights or heuristic.load_weights()
        self._last: dict = {}

    # The evaluator: returns priors over `actions` and the value vector of each child.
    def expand(self, s: State, actions: list[int]) -> tuple[dict[int, float], dict[int, list[float]]]:
        p = s.current
        child_vals = {}
        logits = {}
        for a in actions:
            c = s.copy()
            apply_action(c, a, check=False)
            v = heuristic.values(c, self.w)
            child_vals[a] = v
            logits[a] = v[p]
        m = max(logits.values())
        ex = {a: math.exp((x - m) / self.prior_temp) for a, x in logits.items()}
        tot = sum(ex.values())
        return {a: e / tot for a, e in ex.items()}, child_vals

    def leaf_values(self, s: State) -> list[float]:
        return heuristic.values(s, self.w)

    def act(self, s: State) -> int:
        acts = legal_actions(s)
        if len(acts) == 1:
            self._last = {"simulations": 0, "top": [(acts[0], 1, 1.0)]}
            return acts[0]
        me = s.current
        root = _Node()
        deadline = time.perf_counter() + self.time_limit if self.time_limit else None
        n = 0
        while True:
            if deadline is not None:
                if time.perf_counter() >= deadline and n >= 16:
                    break
            elif n >= self.iters:
                break
            self._simulate(root, determinize(s, me, self.rng))
            n += 1
        best = max(root.N, key=lambda a: (root.N[a], root.prior.get(a, 0.0)))
        top = sorted(root.N, key=lambda a: -root.N[a])[:5]
        self._last = {
            "simulations": n,
            "visits": dict(root.N),
            "top": [(a, root.N[a], root.W[a] / root.N[a]) for a in top],
            "win_estimate": root.W[best] / root.N[best],
        }
        return best

    def info(self) -> dict:
        return self._last

    def _simulate(self, root: _Node, d: State) -> None:
        node = root
        path: list[tuple[_Node, int, int]] = []
        while True:
            if d.done:
                vals = heuristic.values(d, self.w)
                break
            acts = legal_actions(d)
            if node.prior is None:
                node.prior, node.value0 = self.expand(d, acts)
            pl = d.current
            a = self._select(node, acts, pl, d)
            path.append((node, a, pl))
            apply_action(d, a, check=False)
            child = node.children.get(a)
            if child is None:
                node.children[a] = _Node()
                vals = node.value0.get(a) or self.leaf_values(d)
                break
            node = child
        for nd, a, pl in path:
            nd.visits += 1
            nd.N[a] = nd.N.get(a, 0) + 1
            nd.W[a] = nd.W.get(a, 0.0) + vals[pl]

    def _select(self, node: _Node, acts: list[int], pl: int, d: State) -> int:
        if len(acts) == 1:
            return acts[0]
        sqrt_n = math.sqrt(node.visits + 1)
        best_a, best_u = acts[0], -math.inf
        prior, N, W, v0 = node.prior, node.N, node.W, node.value0
        default_p = 1.0 / len(acts)
        c = self.c_puct
        for a in acts:
            n = N.get(a, 0)
            if n:
                q = W[a] / n
            else:
                v = v0.get(a)
                if v is None:  # action only legal in some determinizations
                    c2 = d.copy()
                    apply_action(c2, a, check=False)
                    v = v0[a] = heuristic.values(c2, self.w)
                q = v[pl]
            u = q + c * prior.get(a, default_p * 0.1) * sqrt_n / (1 + n)
            if u > best_u:
                best_a, best_u = a, u
        return best_a


def make_agent(spec, seed: int | None = None) -> Agent:
    """Build an agent from a spec like 'mcts:iters=800,c_puct=1.2'. A spec can also be a
    (spec, extra_kwargs) tuple, e.g. ("greedy", {"weights": {...}}) for the tuner."""
    extra: dict = {}
    if isinstance(spec, tuple):
        spec, extra = spec
    kind, _, args = spec.partition(":")
    kw: dict = {}
    for part in filter(None, args.split(",")):
        k, _, v = part.partition("=")
        try:
            kw[k] = int(v)
        except ValueError:
            try:
                kw[k] = float(v)
            except ValueError:
                kw[k] = v
    if "time" in kw:
        kw["time_limit"] = float(kw.pop("time"))
    kw.update(extra)
    if kind == "random":
        agent = RandomAgent(seed=seed)
    elif kind == "greedy":
        agent = GreedyAgent(seed=seed, **kw)
    elif kind == "mcts":
        agent = MCTSAgent(seed=seed, **kw)
    elif kind == "az":
        from .az.agent import AlphaZeroAgent  # needs torch
        agent = AlphaZeroAgent(seed=seed, **kw)
    elif kind == "hybrid":
        from .az.agent import HybridAgent  # needs numpy
        agent = HybridAgent(seed=seed, **kw)
    else:
        raise ValueError(f"unknown agent '{spec}'")
    agent.name = spec
    return agent
