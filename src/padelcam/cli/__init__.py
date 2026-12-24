"""Command line entry point: `padelcam <command>`, one command per stage
(docs/pipeline.md). Each command reads its inputs, calls its module and
prints what it found; the work is done in the modules.

The commands live in groups (camera, stages, training), each command's
arguments next to its handler. Only the group of the command given is
imported: `padelcam probe` does not load the stages, and only the
commands that run a network load torch.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys

# command -> (group module, help), in the order of `padelcam --help`
COMMANDS = {
    "probe": ("camera", "print size, fps and length of a recording"),
    "check": ("camera", "validate a court calibration file"),
    "fit-court": ("camera", "refine a rough calibration from the court's lines"),
    "drift": ("camera", "court features over time against a fixed calibration"),
    "track": ("stages", "1. detect and track people (GPU)"),
    "ball": ("stages", "2. ball candidates in every frame (GPU)"),
    "cuts": ("stages", "3. edit cuts (jumps in time) in a recording"),
    "scan": ("stages", "1-3. track, ball and cuts in one pass over the video (GPU)"),
    "players": ("stages", "4. the four players and their positions, from tracks"),
    "hit-candidates": (
        "stages",
        "5. where the ball changes direction, who is at it, pose and sound (GPU)",
    ),
    "poses": ("stages", "6. every player's pose four times a second (GPU)"),
    "rallies": ("stages", "7. the rallies and their hits, from candidates and poses"),
    "report": ("stages", "8. the match report and videos: condensed match, highlights"),
    "hits": ("training", "the hits alone, without rallies, to measure them"),
    "ball-train": ("training", "fine-tune the ball network on hand labels (GPU)"),
    "ball-eval": ("training", "score the ball track against hand labels"),
    "hits-train": ("training", "train the hit scorer on hand-labelled hits"),
    "rallies-train": ("training", "train the in-play model on labelled rallies"),
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="padelcam", description="Match analysis from one fixed padel-court camera."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)
    chosen = next((a for a in argv if not a.startswith("-")), None)
    for name, (group, help) in COMMANDS.items():
        p = sub.add_parser(name, help=help)
        if name == chosen:
            add_args, handler = importlib.import_module(
                f"padelcam.cli.{group}"
            ).COMMANDS[name]
            add_args(p)
            p.set_defaults(func=handler)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)
