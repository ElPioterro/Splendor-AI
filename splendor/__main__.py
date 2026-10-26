"""Command line entry point: python -m splendor <command> ...

  play                       start the web UI (http://127.0.0.1:8000)
  match A B [-n 100]         head-to-head between two agents, e.g. greedy mcts:iters=800
  ladder A B C ... [-n 40]   round robin + Elo ratings
  tune [--generations 30]    genetic algorithm that tunes the heuristic weights
  train [...]                AlphaZero self-play training (needs torch)
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"]:  # the trainer has its own argument parser
        from .az.train import main as train_main
        train_main(argv[1:])
        return
    ap = argparse.ArgumentParser(prog="python -m splendor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("play", help="start the web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")

    p = sub.add_parser("match", help="head-to-head match")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("-n", "--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-j", "--workers", type=int, default=None)

    p = sub.add_parser("ladder", help="round robin with Elo ratings")
    p.add_argument("specs", nargs="+")
    p.add_argument("-n", "--games", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-j", "--workers", type=int, default=None)
    p.add_argument("--out", default="runs/ladder.json")

    p = sub.add_parser("tune", help="tune heuristic weights with a genetic algorithm")
    p.add_argument("--generations", type=int, default=30)
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--games", type=int, default=40, help="games per candidate per generation")
    p.add_argument("--opponent", default="greedy", help="agent kind used for evaluation games")
    p.add_argument("-j", "--workers", type=int, default=None)

    sub.add_parser("train", help="AlphaZero self-play training (see: train --help)")

    a = ap.parse_args(argv)
    if a.cmd == "play":
        from .server import serve
        serve(a.host, a.port, open_browser=not a.no_browser)
    elif a.cmd == "match":
        from .arena import match
        r = match(a.a, a.b, a.games, a.seed, a.workers)
        print(f"{a.a} scored {r['score_a']:.1f}/{r['games']} = {r['win_rate_a']:.1%} "
              f"(+/-{r['ci95']:.1%}), Elo diff {r['elo_diff']:+.0f}, avg {r['avg_turns']:.1f} rounds, "
              f"{r['capped']} capped")
    elif a.cmd == "ladder":
        from .arena import ladder
        ladder(a.specs, a.games, a.seed, a.workers, out=a.out)
    elif a.cmd == "tune":
        from .tune import run
        run(a.generations, a.population, a.games, a.opponent, a.workers)


if __name__ == "__main__":
    main(sys.argv[1:])
