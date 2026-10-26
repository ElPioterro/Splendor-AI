"""Web UI backend: a small FastAPI app that serves the browser front-end (splendor/web)
and runs games between a human and an AI agent.

The browser never sees hidden information: decks are sent as sizes only and the
opponent's blind-reserved cards as their tier only.
"""

from __future__ import annotations

import csv
import json
import random
import threading
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agents import MCTSAgent, make_agent
from .engine import (
    CARDS, COLORS, MAIN, NOBLES, State, action_info, apply_action, describe_action, determinize,
    legal_actions, new_game,
)

WEB_DIR = Path(__file__).parent / "web"
RUNS_DIR = Path("runs")

# Opponents offered in the menu. AlphaZero levels are added when a trained model exists.
LEVELS = [
    {"id": "novice", "name": "Novice", "spec": "greedy", "blurb": "Looks one move ahead."},
    {"id": "adept", "name": "Adept", "spec": "mcts:iters=400", "blurb": "Short tree search (~0.1 s/move)."},
    {"id": "expert", "name": "Expert", "spec": "mcts:time=1.5", "blurb": "Tree search, 1.5 s per move."},
    {"id": "master", "name": "Master", "spec": "mcts:time=4", "blurb": "Deep tree search, 4 s per move."},
]
AZ_MODEL = RUNS_DIR / "az" / "best.npz"


def available_levels() -> list[dict]:
    levels = list(LEVELS)
    if AZ_MODEL.exists():
        levels.append({"id": "grandmaster", "name": "Grandmaster", "spec": f"az:model={AZ_MODEL.as_posix()},time=3",
                       "blurb": "AlphaZero network + search (self-play trained)."})
    return levels


@dataclass
class Session:
    state: State
    seats: list[str | None]  # agent spec per seat, None = human
    level: str
    rng: random.Random
    agents: dict = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    history: list[tuple[State, int]] = field(default_factory=list)  # (state, log length) for undo
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def human(self) -> int:
        return self.seats.index(None)


SESSIONS: dict[str, Session] = {}


class NewGame(BaseModel):
    level: str = "expert"
    human_seat: int | None = 0  # None = random


class ActionReq(BaseModel):
    action: int


app = FastAPI(title="Splendor AI")


@app.get("/api/meta")
def meta():
    return {
        "colors": list(COLORS),
        "cards": [{"id": c.id, "tier": c.tier, "color": c.color, "points": c.points, "cost": c.cost} for c in CARDS],
        "nobles": [{"id": n.id, "points": n.points, "requirement": n.requirement} for n in NOBLES],
        "levels": available_levels(),
    }


@app.post("/api/games")
def create_game(req: NewGame):
    level = next((lv for lv in available_levels() if lv["id"] == req.level), None)
    if level is None:
        raise HTTPException(400, "unknown level")
    rng = random.Random()
    seat = req.human_seat if req.human_seat in (0, 1) else rng.randrange(2)
    seats: list[str | None] = [level["spec"], level["spec"]]
    seats[seat] = None
    sid = uuid.uuid4().hex[:12]
    sess = Session(new_game(2, rng=rng), seats, level["id"], rng)
    sess.agents = {i: make_agent(sp, seed=rng.randrange(1 << 30)) for i, sp in enumerate(seats) if sp}
    SESSIONS[sid] = sess
    return {"id": sid, **view(sess)}


def _get(sid: str) -> Session:
    if sid not in SESSIONS:
        raise HTTPException(404, "no such game")
    return SESSIONS[sid]


@app.get("/api/games/{sid}")
def get_game(sid: str):
    return view(_get(sid))


@app.post("/api/games/{sid}/action")
def human_action(sid: str, req: ActionReq):
    sess = _get(sid)
    with sess.lock:
        s = sess.state
        if s.done or s.current != sess.human:
            raise HTTPException(409, "not your turn")
        if req.action not in legal_actions(s):
            raise HTTPException(400, "illegal action")
        if s.phase == MAIN:
            sess.history.append((s.copy(), len(sess.log)))
        _apply(sess, req.action, by="you")
        return view(sess)


@app.post("/api/games/{sid}/ai")
def ai_step(sid: str):
    """Let the AI play one action (the front-end calls this until it is the human's turn)."""
    sess = _get(sid)
    with sess.lock:
        s = sess.state
        if s.done or sess.seats[s.current] is None:
            return view(sess)
        agent = sess.agents[s.current]
        a = agent.act(determinize(s, s.current, sess.rng))
        info = agent.info()
        _apply(sess, a, by="ai", think=_think_summary(s, info))
        return view(sess)


@app.post("/api/games/{sid}/undo")
def undo(sid: str):
    sess = _get(sid)
    with sess.lock:
        if not sess.history:
            raise HTTPException(409, "nothing to undo")
        state, log_len = sess.history.pop()
        sess.state = state
        del sess.log[log_len:]
        return view(sess)


@app.get("/api/games/{sid}/hint")
def hint(sid: str):
    sess = _get(sid)
    with sess.lock:
        s = sess.state
        if s.done or s.current != sess.human:
            raise HTTPException(409, "not your turn")
        adviser = MCTSAgent(time_limit=1.5, seed=sess.rng.randrange(1 << 30))
        a = adviser.act(determinize(s, s.current, sess.rng))
        return {"action": action_info(s, a), **_think_summary(s, adviser.info())}


@app.get("/api/stats")
def stats():
    """Training artefacts for the dashboard page."""
    out: dict = {"ladder": None, "tune": [], "az": []}
    if (RUNS_DIR / "ladder.json").exists():
        out["ladder"] = json.loads((RUNS_DIR / "ladder.json").read_text(encoding="utf-8"))
    for key, path in (("tune", RUNS_DIR / "tune_log.csv"), ("az", RUNS_DIR / "az" / "log.csv")):
        if path.exists():
            with path.open(encoding="utf-8") as f:
                out[key] = list(csv.DictReader(f))
    return out


def _apply(sess: Session, a: int, by: str, think: dict | None = None) -> None:
    s = sess.state
    info = action_info(s, a)
    if info["kind"] == "reserve_deck" and by == "ai":
        info["card"] = None  # hidden from the human
    entry = {"player": s.current, "by": by, "round": s.round_number() + 1, "action": info}
    if think:
        entry["think"] = think
    apply_action(s, a)
    sess.log.append(entry)


def _think_summary(s: State, info: dict) -> dict:
    out = {}
    if "simulations" in info:
        out["simulations"] = info["simulations"]
    if "win_estimate" in info:
        out["win_estimate"] = round(info["win_estimate"], 3)
    if info.get("top"):
        out["top"] = [{"text": describe_action(s, a), "visits": n, "value": round(v, 3)} for a, n, v in info["top"]]
    return out


def view(sess: Session) -> dict:
    """What the human may see."""
    s = sess.state
    d = s.to_dict()
    me = sess.human
    for p, pl in enumerate(d["players"]):
        if p != me:
            pl["reserved"] = [
                {"hidden": True, "tier": CARDS[cid].tier} if hidden else cid
                for cid, hidden in zip(pl["reserved"], pl["reserved_hidden"])
            ]
    your_turn = not s.done and s.current == me
    return {
        "state": d,
        "human": me,
        "level": sess.level,
        "your_turn": your_turn,
        "legal": [action_info(s, a) for a in legal_actions(s)] if your_turn else [],
        "log": sess.log[-60:],
        "can_undo": bool(sess.history),
    }


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    import uvicorn

    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
