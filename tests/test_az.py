import random

import pytest

torch = pytest.importorskip("torch")

from splendor.agents import make_agent  # noqa: E402
from splendor.az.agent import AlphaZeroAgent  # noqa: E402
from splendor.az.encode import STATE_DIM, encode  # noqa: E402
from splendor.az.net import NumpyNet, build_torch_net, export_numpy  # noqa: E402
from splendor.az.train import gate_passed, selfplay_game  # noqa: E402
from splendor.engine import A_RESERVE_DECK, apply_action, determinize, legal_actions, new_game  # noqa: E402


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("az") / "net.npz"
    net = build_torch_net()
    export_numpy(net, path)
    return net, path


def test_encoding_shape_and_no_hidden_leak():
    s = new_game(2, seed=2)
    assert encode(s).shape == (STATE_DIM,)
    apply_action(s, A_RESERVE_DECK + 2)  # player 0 reserves blind; player 1 to move
    # From player 1's view, re-dealing the hidden card must not change the encoding.
    a = encode(determinize(s, 1, random.Random(1)))
    b = encode(determinize(s, 1, random.Random(2)))
    assert (a == b).all()


def test_numpy_net_matches_torch(model):
    net, path = model
    x = encode(new_game(2, seed=5))
    with torch.no_grad():
        lt, vt = net(torch.from_numpy(x)[None])
    ln, vn = NumpyNet(path)(x)
    assert abs(lt[0].numpy() - ln).max() < 1e-4 and abs(float(vt[0]) - vn) < 1e-4


def test_az_agent_plays_legal_moves(model):
    _, path = model
    agent = AlphaZeroAgent(path, iters=30, seed=0, noise_frac=0.25, temperature=1.0)
    s = new_game(2, seed=6)
    for _ in range(20):
        a = agent.act(determinize(s, s.current, random.Random(0)))
        assert a in legal_actions(s)
        assert abs(agent.info()["policy"].sum() - 1) < 1e-5
        apply_action(s, a)


def test_az_agent_with_heuristic_value_plays_legal_moves(model):
    _, path = model
    agent = AlphaZeroAgent(path, iters=30, seed=0, hv=1.0)
    s = new_game(2, seed=7)
    for _ in range(20):
        a = agent.act(determinize(s, s.current, random.Random(0)))
        assert a in legal_actions(s)
        assert 0.0 <= agent.info().get("win_estimate", 0.5) <= 1.0  # absent on forced moves
        apply_action(s, a)


def test_hybrid_agent_plays_legal_moves(model):
    _, path = model
    agent = make_agent(f"hybrid:model={path},iters=30,pm=0.5", seed=0)
    s = new_game(2, seed=8)
    for _ in range(20):
        a = agent.act(determinize(s, s.current, random.Random(0)))
        assert a in legal_actions(s)
        apply_action(s, a)


def test_selfplay_produces_training_data(model):
    _, path = model
    for kind in ("mcts", "az"):
        xs, pis, zs, qs = selfplay_game((kind, str(path), 20, 1, 4, 1.0, 20))
        assert len(xs) == len(pis) == len(zs) == len(qs) > 10
        assert set(zs) <= {-1.0, 0.0, 1.0}
        assert all(-1.0 <= q <= 1.0 for q in qs)
        assert all(abs(p.sum() - 1) < 1e-5 for p in pis)


def test_selfplay_records_only_a_fraction_of_moves(model):
    _, path = model
    full, _, _, _ = selfplay_game(("az", str(path), 8, 3, 4, 1.0, 8))
    part, _, _, _ = selfplay_game(("az", str(path), 8, 3, 4, 0.25, 4))
    assert 0 < len(part) < len(full) / 2


def test_gate_needs_a_clear_win():
    assert not gate_passed(0.55, 100, 1.28)  # 55% of 100 games is within noise
    assert gate_passed(0.60, 100, 1.28)
    assert gate_passed(0.55, 1000, 1.28)


def test_train_net_starts_fresh_when_the_saved_net_has_another_size(tmp_path):
    import numpy as np

    from splendor.az.train import train_net
    from splendor.engine import N_ACTIONS

    torch.save(build_torch_net(64, 1).state_dict(), tmp_path / "latest.pt")
    rng = np.random.default_rng(0)
    X = rng.random((64, STATE_DIM), dtype=np.float32)
    P = np.full((64, N_ACTIONS), 1 / N_ACTIONS, np.float32)
    Z = rng.choice([-1.0, 1.0], 64).astype(np.float32)
    train_net(tmp_path, X, P, Z, steps=2, batch=16, lr=1e-3, weight_decay=0.0, fresh=(X[:8], Z[:8]),
              new_net_steps=3)
    build_torch_net().load_state_dict(torch.load(tmp_path / "latest.pt"))  # now the default size
    NumpyNet(tmp_path / "latest.npz")(X[0])
