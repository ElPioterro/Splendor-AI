import random

import pytest

from splendor.agents import make_agent
from splendor.arena import fit_elo, play_game
from splendor.engine import apply_action, determinize, legal_actions, new_game


@pytest.mark.parametrize("spec", ["random", "greedy", "mcts:iters=60"])
def test_agents_choose_legal_actions(spec):
    rng = random.Random(0)
    agent = make_agent(spec, seed=1)
    s = new_game(2, seed=4)
    for _ in range(40):
        if s.done:
            break
        a = agent.act(determinize(s, s.current, rng))
        assert a in legal_actions(s)
        apply_action(s, a)


def test_full_games_finish():
    r = play_game(["greedy", "mcts:iters=40"], seed=3)
    assert not r.capped and r.winners and max(r.points) >= 15


def test_greedy_beats_random():
    wins = sum(0 in play_game(["greedy", "random"], seed=k).winners for k in range(6))
    assert wins == 6


def test_mcts_does_not_see_hidden_cards():
    """Search runs on determinized copies; the real state must be untouched."""
    s = new_game(2, seed=9)
    before = (s.decks[0][:], s.board[0][:])
    make_agent("mcts:iters=50", seed=0).act(determinize(s, 0, random.Random(1)))
    assert (s.decks[0], s.board[0]) == before


def test_make_agent_spec_parsing():
    a = make_agent("mcts:iters=123,c_puct=2.5,time=0.5")
    assert a.iters == 123 and a.c_puct == 2.5 and a.time_limit == 0.5
    with pytest.raises(ValueError):
        make_agent("nonsense")


def test_fit_elo_orders_players():
    tally = {("a", "b"): [30, 40], ("b", "c"): [30, 40], ("a", "c"): [38, 40]}
    r = fit_elo(["a", "b", "c"], tally, anchor="c")
    assert r["c"] == 0 and r["a"] > r["b"] > 0
