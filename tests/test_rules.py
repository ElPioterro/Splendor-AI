import random
from collections import Counter

import pytest

from splendor.engine import (
    A_BUY, A_BUY_RESERVED, A_NOBLE, A_PASS, A_RESERVE, A_RESERVE_DECK, A_RETURN, A_TAKE1,
    A_TAKE2_DIFF, A_TAKE2_SAME, A_TAKE3, CARDS, GOLD, MAIN, NOBLE, NOBLES, RETURN, TAKE2_COMBOS,
    TAKE3_COMBOS, apply_action, determinize, legal_actions, new_game,
)

W, U, G, R, K = range(5)  # white, blue, green, red, black


def take3(*colors):
    return A_TAKE3 + TAKE3_COMBOS.index(tuple(sorted(colors)))


def put_on_board(s, cid, tier_slot=(None, 0)):
    """Place card `cid` in slot `tier_slot[1]` of its tier row; returns the buy action."""
    t = CARDS[cid].tier - 1
    slot = tier_slot[1]
    for row in s.decks:
        if cid in row:
            row.remove(cid)
    for row in s.board:
        if cid in row:
            row[row.index(cid)] = -2  # placeholder, replaced below
    old = s.board[t][slot]
    s.board[t][slot] = cid
    for row in s.board:
        for i, x in enumerate(row):
            if x == -2:
                row[i] = old
    return A_BUY + t * 4 + slot


def find_card(tier, color, points, cost):
    return next(c.id for c in CARDS if (c.tier, c.color, c.points, c.cost) == (tier, color, points, cost))


# --- Card data -----------------------------------------------------------------------------

def test_card_data_matches_official_deck():
    assert Counter(c.tier for c in CARDS) == {1: 40, 2: 30, 3: 20}
    for tier, per_color in ((1, 8), (2, 6), (3, 4)):
        assert Counter(c.color for c in CARDS if c.tier == tier) == {c: per_color for c in range(5)}
    # Spot checks against the printed cards.
    find_card(1, K, 0, (0, 0, 1, 3, 1))  # black: 1 green, 3 red, 1 black
    find_card(1, U, 1, (0, 0, 0, 4, 0))  # blue: 4 red -> 1 point
    find_card(2, K, 2, (5, 0, 0, 0, 0))  # black: 5 white
    find_card(2, U, 2, (5, 3, 0, 0, 0))  # blue: 5 white 3 blue
    find_card(3, W, 5, (3, 0, 0, 0, 7))  # white: 3 white 7 black
    find_card(3, G, 3, (5, 3, 0, 3, 3))  # green: 5W 3U 3R 3K
    assert len(NOBLES) == 10 and all(n.points == 3 for n in NOBLES)
    assert sorted(sorted(n.requirement) for n in NOBLES) == sorted(
        [[0, 0, 0, 4, 4]] * 5 + [[0, 0, 3, 3, 3]] * 5)


def test_card_point_totals():
    assert sum(c.points for c in CARDS if c.tier == 1) == 5
    assert sum(c.points for c in CARDS if c.tier == 2) == 5 * 11
    assert sum(c.points for c in CARDS if c.tier == 3) == 5 * 16


# --- Setup ---------------------------------------------------------------------------------

@pytest.mark.parametrize("n,tokens", [(2, 4), (3, 5), (4, 7)])
def test_setup(n, tokens):
    s = new_game(n, seed=1)
    assert s.bank == [tokens] * 5 + [5]
    assert len(s.nobles) == n + 1
    assert [len(r) for r in s.board] == [4, 4, 4]
    assert [len(d) for d in s.decks] == [36, 26, 16]
    assert s.current == 0 and s.phase == MAIN


def test_bad_player_count():
    with pytest.raises(ValueError):
        new_game(5)


# --- Taking tokens -------------------------------------------------------------------------

def test_take_three_different():
    s = new_game(2, seed=1)
    apply_action(s, take3(W, U, G))
    assert s.tokens[0][:5] == [1, 1, 1, 0, 0] and s.bank[:5] == [3, 3, 3, 4, 4]
    assert s.current == 1


def test_take_two_same_needs_four():
    s = new_game(2, seed=1)
    assert A_TAKE2_SAME + R in legal_actions(s)
    s.bank[R] = 3
    assert A_TAKE2_SAME + R not in legal_actions(s)


def test_take_fewer_when_few_colours_left():
    s = new_game(2, seed=1)
    s.bank[:5] = [0, 0, 2, 0, 1]
    acts = legal_actions(s)
    assert not any(A_TAKE3 <= a < A_TAKE2_DIFF for a in acts)
    assert A_TAKE2_DIFF + TAKE2_COMBOS.index((G, K)) in acts
    s.bank[:5] = [0, 0, 0, 0, 1]
    assert A_TAKE1 + K in legal_actions(s)
    s.bank[:5] = [0, 0, 0, 0, 0]
    assert not any(A_TAKE3 <= a < A_RESERVE for a in legal_actions(s))


def test_taking_over_ten_tokens_is_allowed_then_return():
    s = new_game(2, seed=1)
    s.tokens[0] = [2, 2, 2, 2, 1, 0]  # 9 tokens
    s.bank[:5] = [2, 2, 2, 2, 3]
    assert take3(W, U, G) in legal_actions(s)  # old engine refused this
    apply_action(s, take3(W, U, G))
    assert s.phase == RETURN and s.current == 0
    assert sorted(legal_actions(s)) == [A_RETURN + c for c in range(5)]
    apply_action(s, A_RETURN + K)
    assert s.phase == RETURN  # 11 tokens: still one more to return
    apply_action(s, A_RETURN + W)
    assert s.phase == MAIN and s.current == 1 and sum(s.tokens[0]) == 10
    assert s.bank[W] == 2 and s.bank[K] == 4


def test_gold_can_be_returned():
    s = new_game(2, seed=1)
    s.tokens[0] = [2, 2, 2, 2, 2, 0]
    s.bank[:5] = [2, 2, 2, 2, 2]
    apply_action(s, A_RESERVE_DECK + 0)
    assert s.phase == RETURN and A_RETURN + GOLD in legal_actions(s)
    apply_action(s, A_RETURN + GOLD)
    assert s.tokens[0][GOLD] == 0 and s.bank[GOLD] == 5 and s.phase == MAIN


def test_cannot_end_turn_above_ten():
    s = new_game(2, seed=1)
    s.tokens[0] = [2, 2, 2, 2, 2, 0]
    s.bank[:5] = [2, 2, 2, 2, 2]
    apply_action(s, take3(R, U, G))
    with pytest.raises(ValueError):
        apply_action(s, take3(W, U, G))


# --- Reserving -----------------------------------------------------------------------------

def test_reserve_visible_takes_gold_and_refills():
    s = new_game(2, seed=1)
    cid = s.board[1][2]
    top = s.decks[1][-1]
    apply_action(s, A_RESERVE + 1 * 4 + 2)
    assert s.reserved[0] == [cid] and s.reserved_hidden[0] == [False]
    assert s.tokens[0][GOLD] == 1 and s.bank[GOLD] == 4
    assert s.board[1][2] == top


def test_reserve_from_deck_is_hidden():
    s = new_game(2, seed=1)
    top = s.decks[2][-1]
    apply_action(s, A_RESERVE_DECK + 2)
    assert s.reserved[0] == [top] and s.reserved_hidden[0] == [True]


def test_reserve_without_gold_left():
    s = new_game(2, seed=1)
    s.bank[GOLD] = 0
    apply_action(s, A_RESERVE + 0)
    assert s.tokens[0][GOLD] == 0 and len(s.reserved[0]) == 1


def test_reserve_limit_three():
    s = new_game(2, seed=1)
    s.reserved[0] = [s.decks[0].pop() for _ in range(3)]
    s.reserved_hidden[0] = [True] * 3
    assert not any(A_RESERVE <= a < A_BUY for a in legal_actions(s))


def test_empty_deck_leaves_empty_slot():
    s = new_game(2, seed=1)
    s.decks[2] = []
    apply_action(s, A_RESERVE + 2 * 4 + 1)
    assert s.board[2][1] == -1
    assert A_RESERVE_DECK + 2 not in legal_actions(s)


# --- Buying --------------------------------------------------------------------------------

def test_buy_uses_bonuses_then_tokens_then_gold():
    s = new_game(2, seed=1)
    cid = find_card(2, K, 2, (5, 0, 0, 0, 0))  # 5 white
    buy = put_on_board(s, cid)
    s.bonuses[0][W] = 2
    s.tokens[0] = [2, 0, 0, 0, 0, 1]
    assert buy in legal_actions(s)
    bank_before = s.bank[:]
    apply_action(s, buy)
    assert s.tokens[0] == [0, 0, 0, 0, 0, 0]
    assert s.bank[W] == bank_before[W] + 2 and s.bank[GOLD] == bank_before[GOLD] + 1
    assert s.points[0] == 2 and s.bonuses[0][K] == 1 and s.bought[0] == [cid]


def test_cannot_buy_unaffordable():
    s = new_game(2, seed=1)
    cid = find_card(2, K, 2, (5, 0, 0, 0, 0))
    buy = put_on_board(s, cid)
    s.tokens[0] = [3, 0, 0, 0, 0, 1]
    assert buy not in legal_actions(s)


def test_buy_reserved_card():
    s = new_game(2, seed=1)
    cid = find_card(1, U, 1, (0, 0, 0, 4, 0))
    for d in s.decks:
        if cid in d:
            d.remove(cid)
    for row in s.board:
        if cid in row:
            row[row.index(cid)] = s.decks[0].pop()
    s.reserved[0] = [cid]
    s.reserved_hidden[0] = [True]
    s.tokens[0] = [0, 0, 0, 4, 0, 0]
    apply_action(s, A_BUY_RESERVED + 0)
    assert s.reserved[0] == [] and s.reserved_hidden[0] == [] and s.points[0] == 1


def test_pass_only_without_other_moves():
    s = new_game(2, seed=1)
    assert A_PASS not in legal_actions(s)
    s.bank[:5] = [0] * 5
    s.reserved[0] = [s.decks[0].pop() for _ in range(3)]
    s.reserved_hidden[0] = [True] * 3
    assert legal_actions(s) == [A_PASS]
    apply_action(s, A_PASS)
    assert s.current == 1


# --- Nobles --------------------------------------------------------------------------------

def _noble_setup():
    s = new_game(2, seed=1)
    # nobles 0 needs 4 blue 4 green, find the ids by requirement to stay data-independent
    ub = next(i for i, n in enumerate(NOBLES) if n.requirement == (0, 4, 4, 0, 0))
    wu = next(i for i, n in enumerate(NOBLES) if n.requirement == (4, 4, 0, 0, 0))
    s.nobles = [ub, wu, next(i for i in range(10) if i not in (ub, wu))]
    return s, ub, wu


def test_noble_taken_automatically():
    s, ub, _ = _noble_setup()
    s.bonuses[0] = [0, 4, 4, 0, 0]
    apply_action(s, take3(W, R, K))
    assert s.player_nobles[0] == [ub] and s.points[0] == 3 and ub not in s.nobles


def test_choose_between_nobles_and_cannot_refuse():
    s, ub, wu = _noble_setup()
    s.bonuses[0] = [4, 4, 4, 0, 0]
    apply_action(s, take3(W, R, K))
    assert s.phase == NOBLE and s.current == 0
    acts = legal_actions(s)
    assert sorted(acts) == [A_NOBLE + 0, A_NOBLE + 1]  # no "decline" option
    apply_action(s, A_NOBLE + 1)
    assert s.player_nobles[0] == [wu] and s.current == 1
    assert len(s.player_nobles[0]) == 1  # only one noble per turn


# --- End of game ---------------------------------------------------------------------------

def test_second_player_triggering_ends_game_immediately():
    s = new_game(2, seed=1)
    apply_action(s, take3(W, U, G))
    s.points[1] = 15
    apply_action(s, take3(W, U, G))
    assert s.done and s.winners == (1,)  # old engine gave player 0 an extra turn


def test_first_player_triggering_lets_round_finish():
    s = new_game(2, seed=1)
    s.points[0] = 15
    apply_action(s, take3(W, U, G))
    assert not s.done and s.current == 1
    s.points[1] = 16
    apply_action(s, take3(W, U, G))
    assert s.done and s.winners == (1,)


def test_tie_broken_by_fewest_cards_then_shared():
    s = new_game(3, seed=1)
    s.points = [15, 15, 3]
    s.bought = [[1, 2, 3], [4, 5], []]
    s.end_triggered = True
    for _ in range(3):
        apply_action(s, take3(W, U, G))
    assert s.done and s.winners == (1,)
    s = new_game(2, seed=1)
    s.points = [15, 15]
    s.bought = [[1, 2], [3, 4]]
    s.end_triggered = True
    apply_action(s, take3(W, U, G))
    apply_action(s, take3(W, U, G))
    assert s.winners == (0, 1)


# --- Hidden information --------------------------------------------------------------------

def test_determinize_hides_decks_and_opponent_blind_reserves():
    s = new_game(2, seed=3)
    apply_action(s, A_RESERVE_DECK + 2)  # player 0 blind-reserves a tier-3 card
    secret = s.reserved[0][0]
    seen = set()
    for k in range(30):
        d = determinize(s, observer=1, rng=random.Random(k))
        assert d.board == s.board and d.tokens == s.tokens
        assert sorted(d.decks[2] + d.reserved[0]) == sorted(s.decks[2] + s.reserved[0])
        seen.add(d.reserved[0][0])
    assert len(seen) > 5  # opponent's view of the secret card varies
    for k in range(5):
        assert determinize(s, observer=0, rng=random.Random(k)).reserved[0] == [secret]


# --- Invariants over random games ----------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4])
def test_random_games_keep_invariants(n):
    rng = random.Random(n)
    for g in range(150):
        s = new_game(n, seed=g)
        total = s.bank[:]
        for _ in range(1000):
            if s.done:
                break
            acts = legal_actions(s)
            assert acts
            phase_before, player_before = s.phase, s.current
            apply_action(s, rng.choice(acts))
            for c in range(6):
                assert s.bank[c] + sum(t[c] for t in s.tokens) == total[c]
                assert s.bank[c] >= 0 and all(t[c] >= 0 for t in s.tokens)
            if s.current != player_before:  # turn ended
                assert sum(s.tokens[player_before]) <= 10
            cards = [c for r in s.board for c in r if c >= 0] + [c for d in s.decks for c in d]
            cards += [c for p in range(n) for c in s.bought[p] + s.reserved[p]]
            assert sorted(cards) == list(range(90))
            assert all(len(r) <= 3 for r in s.reserved)
            assert all(s.points[p] == sum(CARDS[c].points for c in s.bought[p]) + 3 * len(s.player_nobles[p])
                       for p in range(n))
        if s.done:
            assert max(s.points) >= 15 and s.current == 0
