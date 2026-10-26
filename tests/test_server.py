from fastapi.testclient import TestClient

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
