"""What the commands share: common arguments and how they report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from padelcam.people.inplay import Play

SETTINGS = Path("configs/settings.json")


def window_args(p: argparse.ArgumentParser) -> None:
    """--start and --duration: the stretch of the recording to work on."""
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--duration", type=float, default=None, help="seconds")


def settings_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--settings", type=Path, default=SETTINGS)


def end_s(args) -> float | None:
    """Where the stretch of `window_args` ends, or None for the end."""
    return None if args.duration is None else args.start + args.duration


def fail(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 1


def used(with_sound: bool) -> str:
    return "picture and sound" if with_sound else "picture only"


def load_play(positions, poses, cut_file, settings) -> Play | None:
    """padelcam.people.inplay.Play, if the poses are given."""
    if poses is None:
        return None
    return Play.load(positions, poses, Path(settings.rallies.model), cut_file)
