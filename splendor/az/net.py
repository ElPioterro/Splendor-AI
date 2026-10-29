"""Policy/value network.

Training uses PyTorch; play and self-play use a NumPy copy of the weights (NumpyNet),
which is much faster than torch for one small position at a time and means playing
against a trained model doesn't need torch installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..engine import N_ACTIONS
from .encode import STATE_DIM

HIDDEN = 384
BLOCKS = 4


def build_torch_net(hidden: int = HIDDEN, blocks: int = BLOCKS):
    import torch
    from torch import nn

    class ResBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(hidden, hidden)
            self.fc2 = nn.Linear(hidden, hidden)

        def forward(self, x):
            return torch.relu(x + self.fc2(torch.relu(self.fc1(x))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(STATE_DIM, hidden)
            self.blocks = nn.ModuleList([ResBlock() for _ in range(blocks)])
            self.policy = nn.Linear(hidden, N_ACTIONS)
            self.value1 = nn.Linear(hidden, 64)
            self.value2 = nn.Linear(64, 1)

        def forward(self, x):
            h = torch.relu(self.inp(x))
            for b in self.blocks:
                h = b(h)
            return self.policy(h), torch.tanh(self.value2(torch.relu(self.value1(h)))).squeeze(-1)

    return Net()


def export_numpy(net, path: str | Path) -> None:
    """Save the torch net's weights as a .npz that NumpyNet can load."""
    arrays = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez(path, **arrays)


class NumpyNet:
    def __init__(self, path: str | Path):
        w = np.load(path)
        t = lambda k: np.ascontiguousarray(w[k].T)  # torch Linear stores (out, in)
        self.inp = (t("inp.weight"), w["inp.bias"])
        self.blocks = []
        i = 0
        while f"blocks.{i}.fc1.weight" in w:
            self.blocks.append((t(f"blocks.{i}.fc1.weight"), w[f"blocks.{i}.fc1.bias"],
                                t(f"blocks.{i}.fc2.weight"), w[f"blocks.{i}.fc2.bias"]))
            i += 1
        self.policy = (t("policy.weight"), w["policy.bias"])
        self.value1 = (t("value1.weight"), w["value1.bias"])
        self.value2 = (t("value2.weight"), w["value2.bias"])

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """x: (STATE_DIM,) -> (policy logits (N_ACTIONS,), value in [-1, 1] for the player to move)."""
        h = np.maximum(x @ self.inp[0] + self.inp[1], 0)
        for w1, b1, w2, b2 in self.blocks:
            h = np.maximum(h + (np.maximum(h @ w1 + b1, 0) @ w2 + b2), 0)
        logits = h @ self.policy[0] + self.policy[1]
        v = np.maximum(h @ self.value1[0] + self.value1[1], 0) @ self.value2[0] + self.value2[1]
        return logits, float(np.tanh(v[0]))
