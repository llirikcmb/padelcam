"""Training the models and measuring the stages against hand labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from padelcam import config, files
from padelcam.ball.evaluate import RADIUS_PX, load_labels, score
from padelcam.ball.foreign import rejector
from padelcam.ball.track import ball_track
from padelcam.cli.common import fail, load_play, settings_arg, used
from padelcam.media import video
from padelcam.people import inplay
from padelcam.play import hits


def _hits_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("candidates", type=Path, help="output of `padelcam hit-candidates`")
    p.add_argument("--out", type=Path, help="hits .csv")
    p.add_argument("--model", type=Path, help="override the settings' model")
    p.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p.add_argument("--labels", type=Path, help="hit_labeler .csv: score against it")
    settings_arg(p)


def _hits(args) -> int:
    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    chosen, with_sound = hits.choose(
        cands, header, args.model or settings.hits.model, args.no_audio
    )
    print(f"{len(chosen)} hits ({used(with_sound)})")
    if args.out:
        hits.write_csv(args.out, chosen)
        print(f"  -> {args.out}")
    if args.labels:
        print(f"  vs {args.labels}, {hits.score_text(chosen, args.labels)}")
    return 0


def _ball_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "plan", type=Path, help="training plan .json (see padelcam.ball.train)"
    )
    p.add_argument("--out", type=Path, required=True, help="fine-tuned weights")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument(
        "--weights", help="start from these, not the plan's init or the settings'"
    )
    settings_arg(p)


def _ball_train(args) -> int:
    from padelcam.ball import train  # torch: only for this command

    settings = config.load_settings(args.settings)

    def step_of(v: Path) -> int:
        return max(1, round(video.probe(v).fps / settings.processing_fps))

    plan = train.load_plan(args.plan, step_of)
    init = args.weights or json.loads(args.plan.read_text()).get("init")
    train.train(
        [
            (cache, load_labels(Path(s["labels"])), s.get("val_from"))
            for s, cache in plan
        ],
        Path(init or settings.ball.weights),
        args.out,
        epochs=args.epochs,
        threshold=settings.ball.threshold,
    )
    print(f"weights -> {args.out}")
    return 0


def _ball_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("ball", type=Path, help="output of `padelcam ball`")
    p.add_argument("--labels", type=Path, required=True, help="ball_labeler .csv")
    p.add_argument(
        "--court", type=Path, help="court_<match>.json: drop balls of other courts"
    )
    p.add_argument(
        "--tracks",
        type=Path,
        help="`padelcam track` output: drop balls carried by a player",
    )
    p.add_argument(
        "--positions",
        type=Path,
        help="`padelcam players --positions` output; with --poses, --court and "
        "--tracks: drop more balls of other courts (padelcam.ball.foreign)",
    )
    p.add_argument("--poses", type=Path, help="`padelcam poses` output")
    p.add_argument("--cuts", type=Path, metavar="JSON", help="`padelcam cuts` output")
    settings_arg(p)


def _ball_eval(args) -> int:
    if (args.positions is None) != (args.poses is None):
        return fail("--positions and --poses go together")
    if args.poses and not (args.court and args.tracks):
        return fail("--poses needs --court and --tracks")
    header, rows = files.read_ball(args.ball)
    labels = load_labels(args.labels)
    frames = [r[0] for r in rows]
    play = load_play(
        args.positions, args.poses, args.cuts, config.load_settings(args.settings)
    )
    reject = rejector(header, rows, args.court, args.tracks, play)
    track = ball_track([r[2] for r in rows], header["fps"], reject)
    variants = {
        "detector (top peak)": {
            f: (max(c, key=lambda c: c[3])[:2] if c else None) for f, _, c in rows
        },
        "tracker, seen only": {
            f: None if p is None or not p.seen else (p.x, p.y)
            for f, p in zip(frames, track, strict=True)
        },
        "tracker, gaps filled": {
            f: None if p is None else (p.x, p.y)
            for f, p in zip(frames, track, strict=True)
        },
    }
    print(
        f"{args.ball} vs {args.labels}, within {RADIUS_PX:.0f} px"
        + (", balls of other courts dropped" if args.court else "")
        + (", carried balls dropped" if args.tracks else "")
        + (", in-play rules" if play else "")
        + ":"
    )
    for name, pts in variants.items():
        s = score(pts, labels)
        print(
            f"  {name:22s} found {s.found:4d}/{s.visible:<4d} {100 * s.found_rate:5.1f} %"
            f"   false {s.false:4d}/{s.reported:<4d} {100 * s.false_rate:5.1f} %"
        )
    return 0


def _hits_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "plan", type=Path, help='.json: [{"candidates": ..., "labels": ...}, ...]'
    )
    p.add_argument("--out", type=Path, required=True, help="model file")


def _hits_train(args) -> int:
    models, lines = hits.train(json.loads(args.plan.read_text()))
    print("\n".join(lines))
    hits.save_models(args.out, models)
    print(f"model -> {args.out}")
    return 0


def _rallies_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "plan",
        type=Path,
        help='.json: [{"poses": ..., "labels": ..., "cuts": optional}, ...]',
    )
    p.add_argument("--out", type=Path, required=True, help="model file")


def _rallies_train(args) -> int:
    try:
        model, summary = inplay.train(json.loads(args.plan.read_text()))
    except ValueError as e:
        return fail(str(e))
    model.save(args.out)
    print(f"{summary} -> {args.out}")
    return 0


COMMANDS = {
    "hits": (_hits_args, _hits),
    "ball-train": (_ball_train_args, _ball_train),
    "ball-eval": (_ball_eval_args, _ball_eval),
    "hits-train": (_hits_train_args, _hits_train),
    "rallies-train": (_rallies_train_args, _rallies_train),
}
