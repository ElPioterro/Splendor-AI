"""AlphaZero-style agent: PUCT tree search guided by the policy/value network.

Like the heuristic MCTS agent, every simulation runs on a fresh determinization so the
search never uses hidden cards. Works for 2-player games (the network's input format).

`hv` blends the hand-made heuristic into the leaf value: 0 = network only (self-play),
1 = heuristic only, with the network still choosing which moves to search first.
HybridAgent goes the other way: heuristic MCTS with the network's policy in its priors.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np

from .. import heuristic
from ..agents import Agent, MCTSAgent
from ..engine import N_ACTIONS, State, apply_action, determinize, legal_actions
from .encode import encode
from .net import NumpyNet

_NET_CACHE: dict[str, NumpyNet] = {}


def load_net(path: str | Path) -> NumpyNet:
    key = str(Path(path).resolve())
    if key not in _NET_CACHE:
        _NET_CACHE[key] = NumpyNet(path)
    return _NET_CACHE[key]


class _Node:
    __slots__ = ("prior", "N", "W", "children", "visits", "wsum")

    def __init__(self):
        self.prior: dict[int, float] | None = None
        self.N: dict[int, int] = {}
        self.W: dict[int, float] = {}
        self.children: dict[int, _Node] = {}
        self.visits = 0
        self.wsum = 0.0


class AlphaZeroAgent(Agent):
    name = "az"

    def __init__(self, model: str | Path = "runs/az/best.npz", iters: int = 400, time_limit: float | None = None,
                 c_puct: float = 1.5, fpu: float = 0.15, dirichlet_alpha: float = 0.3, noise_frac: float = 0.0,
                 temperature: float = 0.0, hv: float = 0.0, seed: int | None = None,
                 net: NumpyNet | None = None):
        self.net = net or load_net(model)
        self.hv = hv
        self.w = heuristic.load_weights() if hv > 0 else None
        self.iters = iters
        self.time_limit = time_limit
        self.c_puct = c_puct
        self.fpu = fpu
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_frac = noise_frac  # > 0 in self-play: root exploration noise
        self.temperature = temperature  # > 0 in self-play: sample moves by visit count
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self._last: dict = {}

    def evaluate(self, s: State, acts: list[int]) -> tuple[dict[int, float], list[float]]:
        logits, v = self.net(encode(s))
        sub = logits[acts]
        sub = np.exp(sub - sub.max())
        sub /= sub.sum()
        p_win = (v + 1.0) / 2.0
        if self.hv > 0:
            p_win = (1 - self.hv) * p_win + self.hv * heuristic.values(s, self.w)[s.current]
        vals = [0.0, 0.0]
        vals[s.current] = p_win
        vals[1 - s.current] = 1.0 - p_win
        return dict(zip(acts, sub.tolist())), vals

    def act(self, s: State) -> int:
        acts = legal_actions(s)
        if len(acts) == 1:
            pol = np.zeros(N_ACTIONS, dtype=np.float32)
            pol[acts[0]] = 1.0
            self._last = {"simulations": 0, "policy": pol, "top": [(acts[0], 1, 1.0)]}
            return acts[0]
        me = s.current
        root = _Node()
        root.prior, _ = self.evaluate(s, acts)
        if self.noise_frac > 0:
            noise = self.np_rng.dirichlet([self.dirichlet_alpha] * len(acts))
            root.prior = {a: (1 - self.noise_frac) * p + self.noise_frac * n
                          for (a, p), n in zip(root.prior.items(), noise)}
        deadline = time.perf_counter() + self.time_limit if self.time_limit else None
        n = 0
        while (deadline is None and n < self.iters) or (deadline is not None and
                                                         (time.perf_counter() < deadline or n < 16)):
            self._simulate(root, determinize(s, me, self.rng))
            n += 1

        counts = np.zeros(N_ACTIONS, dtype=np.float32)
        for a, c in root.N.items():
            counts[a] = c
        policy = counts / counts.sum()
        if self.temperature > 0:
            w = counts ** (1.0 / self.temperature)
            choice = int(self.np_rng.choice(N_ACTIONS, p=w / w.sum()))
        else:
            choice = max(root.N, key=lambda a: (root.N[a], root.prior.get(a, 0.0)))
        best = max(root.N, key=root.N.get)
        top = sorted(root.N, key=lambda a: -root.N[a])[:5]
        self._last = {
            "simulations": n, "policy": policy,
            "top": [(a, root.N[a], root.W[a] / root.N[a]) for a in top],
            "win_estimate": root.W[best] / root.N[best],
        }
        return choice

    def info(self) -> dict:
        return self._last

    def _simulate(self, root: _Node, d: State) -> None:
        node = root
        path: list[tuple[_Node, int, int]] = []
        while True:
            if d.done:
                vals = [1.0 / len(d.winners) if p in d.winners else 0.0 for p in range(d.n_players)]
                break
            acts = legal_actions(d)
            if node.prior is None:
                node.prior, vals = self.evaluate(d, acts)
                break
            pl = d.current
            a = self._select(node, acts)
            path.append((node, a, pl))
            apply_action(d, a, check=False)
            child = node.children.get(a)
            if child is None:
                child = node.children[a] = _Node()
            node = child
        for nd, a, pl in path:
            nd.visits += 1
            nd.wsum += vals[pl]
            nd.N[a] = nd.N.get(a, 0) + 1
            nd.W[a] = nd.W.get(a, 0.0) + vals[pl]

    def _select(self, node: _Node, acts: list[int]) -> int:
        if len(acts) == 1:
            return acts[0]
        sqrt_n = math.sqrt(node.visits + 1)
        fpu_q = (node.wsum / node.visits if node.visits else 0.5) - self.fpu
        prior, N, W = node.prior, node.N, node.W
        default_p = 0.5 / len(acts)
        c = self.c_puct
        best_a, best_u = acts[0], -math.inf
        for a in acts:
            n = N.get(a, 0)
            q = W[a] / n if n else fpu_q
            u = q + c * prior.get(a, default_p) * sqrt_n / (1 + n)
            if u > best_u:
                best_a, best_u = a, u
        return best_a


class HybridAgent(MCTSAgent):
    """The heuristic MCTS agent with the network's policy mixed into its move priors:
    prior = (1 - pm) * heuristic prior + pm * network policy. Values stay heuristic."""

    name = "hybrid"

    def __init__(self, model: str | Path = "runs/az/best.npz", pm: float = 0.5, **kw):
        super().__init__(**kw)
        self.net = load_net(model)
        self.pm = pm

    def expand(self, s: State, actions: list[int]) -> tuple[dict[int, float], dict[int, list[float]]]:
        priors, child_vals = super().expand(s, actions)
        logits, _ = self.net(encode(s))
        sub = logits[actions]
        sub = np.exp(sub - sub.max())
        sub /= sub.sum()
        mixed = {a: (1 - self.pm) * priors[a] + self.pm * float(p) for a, p in zip(actions, sub)}
        return mixed, child_vals
