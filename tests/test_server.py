import json

import pytest
from fastapi.testclient import TestClient

from splendor import server
from splendor.engine import State, apply_action
from splendor.server import app

client = TestClient(app)


def test_game_flow_hides_information():
    meta = client.get("/api/meta").json()
    assert len(meta["cards"]) == 90 and meta["levels"]

    g = client.post("/api/games", json={"level": "novice", "human_seat": 0}).json()
    assert g["your_turn"] and g["legal"]
    assert "decks" not in g["state"] and g["state"]["deck_sizes"] == [36, 26, 16]

    # Reserve blind from the tier-3 deck: our own reserved card is visible to us.
    blind = next(a for a in g["legal"] if a["kind"] == "reserve_deck" and a["tier"] == 3)
    v = client.post(f"/api/games/{g['id']}/action", json={"action": blind["id"]}).json()
    assert isinstance(v["state"]["players"][0]["reserved"][0], int)
    assert not v["your_turn"]

    v = client.post(f"/api/games/{g['id']}/ai").json()
    assert v["your_turn"] and v["log"][-1]["by"] == "ai"
    opp = v["state"]["players"][1]
    for r in opp["reserved"]:  # the AI's blind reserves would show only their tier
        assert isinstance(r, int) or r == {"hidden": True, "tier": r["tier"]}

    v = client.post(f"/api/games/{g['id']}/undo").json()
    assert v["your_turn"] and v["log"] == [] and v["state"]["players"][0]["reserved"] == []


def test_illegal_and_out_of_turn_actions_rejected():
    g = client.post("/api/games", json={"level": "novice", "human_seat": 1}).json()
    assert client.post(f"/api/games/{g['id']}/action", json={"action": 0}).status_code == 409
    v = client.post(f"/api/games/{g['id']}/ai").json()
    assert v["your_turn"]
    assert client.post(f"/api/games/{g['id']}/action", json={"action": 71}).status_code == 400


@pytest.fixture(autouse=True)
def games_dir(tmp_path, monkeypatch):
    """Game records go to a temporary folder, not runs/games."""
    monkeypatch.setattr(server, "GAMES_DIR", tmp_path)
    return tmp_path


def _state_from_record(init: dict) -> State:
    s = State.__new__(State)
    pl = init["players"]
    s.n_players, s.bank, s.board, s.decks, s.nobles = init["n_players"], init["bank"], init["board"], init["decks"], init["nobles"]
    s.tokens, s.bonuses = [p["tokens"] for p in pl], [p["bonuses"] for p in pl]
    s.points, s.bought = [p["points"] for p in pl], [p["bought"] for p in pl]
    s.reserved, s.reserved_hidden = [p["reserved"] for p in pl], [p["reserved_hidden"] for p in pl]
    s.player_nobles = [p["nobles"] for p in pl]
    s.current, s.turn, s.phase = init["current"], init["turn"], init["phase"]
    s.end_triggered, s.done, s.winners = False, init["done"], tuple(init["winners"])
    return s


def test_games_are_recorded_and_replayable(games_dir):
    g = client.post("/api/games", json={"level": "novice", "human_seat": 0}).json()
    sid, v = g["id"], g
    while not v["state"]["done"]:
        if v["your_turn"]:
            v = client.post(f"/api/games/{sid}/action", json={"action": v["legal"][-1]["id"]}).json()
        else:
            v = client.post(f"/api/games/{sid}/ai").json()
    files = list(games_dir.glob("*_novice_*.json"))
    assert len(files) == 1
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["done"] and rec["result"]["result"] in ("win", "loss", "draw")
    s = _state_from_record(rec["initial"])
    for m in rec["moves"]:
        apply_action(s, m["id"])
    assert s.done and s.points == [p["points"] for p in v["state"]["players"]]
    rows = (games_dir / "results.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2 and rec["file"] in rows[1]


def test_bundled_grandmaster_when_no_training(monkeypatch, tmp_path):
    """A fresh clone has no runs/az: the Grandmaster level then plays the bundled champion."""
    monkeypatch.setattr(server, "AZ_MODEL", tmp_path / "missing.npz")
    gm = next(lv for lv in server.available_levels() if lv["id"] == "grandmaster")
    assert server.BUNDLED_MODEL.as_posix() in gm["spec"]
    assert server._model_iteration(gm["spec"]) == 532
    g = client.post("/api/games", json={"level": "grandmaster", "human_seat": 1}).json()
    assert client.post(f"/api/games/{g['id']}/ai").json()["your_turn"]
