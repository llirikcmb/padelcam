"""Command line entry point: `padelcam <command>`, one command per stage
(docs/pipeline.md). Each command reads its inputs, calls its module and
prints what it found; the work is done in the modules."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from padelcam import config, video

SETTINGS = Path("configs/settings.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="padelcam", description="Match analysis from one fixed padel-court camera."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, fn, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        p.set_defaults(func=fn)
        return p

    # the camera
    p = command("probe", _probe, "print size, fps and length of a recording")
    p.add_argument("video", type=Path)

    p = command("check", _check, "validate a court calibration file")
    p.add_argument("court", type=Path, help="configs/court_<match>.json")

    p = command(
        "fit-court", _fit_court, "refine a rough calibration from the court's lines"
    )
    p.add_argument("video", type=Path)
    p.add_argument("--court", type=Path, required=True, help="rough calibration")
    p.add_argument("--out", type=Path, help="default: overwrite --court")
    p.add_argument("--frames", type=int, default=15, help="for the clean plate")
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--end", type=float, default=None, help="seconds")
    p.add_argument("--plate", type=Path, help="cache the clean plate here")
    p.add_argument("--fix-lens", action="store_true", help="keep k1, k2")
    p.add_argument(
        "--free-centre", action="store_true", help="fit the distortion centre too"
    )
    p.add_argument(
        "--features", help="comma-separated subset of " + ", ".join(_feature_names())
    )
    p.add_argument("--debug", type=Path, metavar="JPG", help="overlay picture")

    p = command("drift", _drift, "court features over time against a fixed calibration")
    p.add_argument("video", type=Path)
    p.add_argument("--court", type=Path, required=True)
    p.add_argument("--every", type=float, default=600.0, help="seconds")
    p.add_argument(
        "--limit-px", type=float, default=3.0, help="median error that flags drift"
    )

    # the stages, in the order `make demo` runs them
    p = command("track", _track, "1. detect and track people (GPU)")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="tracks .jsonl")
    _window(p)
    p.add_argument(
        "--plate", type=Path, help="clean plate image (cached here if missing)"
    )
    p.add_argument(
        "--no-appearance", action="store_true", help="skip appearance descriptors"
    )
    _settings(p)

    p = command("ball", _ball, "2. ball candidates in every frame (GPU)")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="ball candidates .jsonl")
    _window(p)
    p.add_argument("--weights", help="override the settings' ball weights")
    _settings(p)

    p = command("cuts", _cuts, "3. edit cuts (jumps in time) in a recording")
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="cuts .json")
    _window(p)

    p = command(
        "scan", _scan, "1-3. track, ball and cuts in one pass over the video (GPU)"
    )
    p.add_argument("video", type=Path)
    p.add_argument("--tracks", type=Path, required=True, help="tracks .jsonl")
    p.add_argument("--ball", type=Path, required=True, help="ball candidates .jsonl")
    p.add_argument("--cuts", type=Path, required=True, help="cuts .json")
    _window(p)
    p.add_argument(
        "--plate", type=Path, help="clean plate image (cached here if missing)"
    )
    p.add_argument(
        "--no-appearance", action="store_true", help="skip appearance descriptors"
    )
    _settings(p)

    p = command(
        "players", _players, "4. the four players and their positions, from tracks"
    )
    p.add_argument("tracks", type=Path, help="output of `padelcam track`")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p.add_argument(
        "--positions", type=Path, metavar="JSONL", help="per-frame positions"
    )
    p.add_argument(
        "--debug-write", type=Path, metavar="MP4", help="annotated video, 720p"
    )
    p.add_argument("--video", type=Path, help="the recording, for --debug-write")
    p.add_argument(
        "--no-reid",
        action="store_true",
        help="keep the roster's labels, for comparison",
    )
    _settings(p)

    p = command(
        "hit-candidates",
        _hit_candidates,
        "5. where the ball changes direction, who is at it, pose and sound (GPU)",
    )
    p.add_argument("ball", type=Path, help="output of `padelcam ball`")
    p.add_argument("--tracks", type=Path, required=True, help="`padelcam track` output")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument(
        "--positions",
        type=Path,
        required=True,
        help="`padelcam players --positions` output",
    )
    p.add_argument("--out", type=Path, required=True, help="candidates .jsonl")
    p.add_argument(
        "--video", type=Path, help="the recording (default: the ball file's)"
    )
    p.add_argument("--audio", type=Path, help="its sound, if not in the video file")
    p.add_argument("--no-audio", action="store_true", help="picture only")
    _settings(p)

    p = command("poses", _poses, "6. every player's pose four times a second (GPU)")
    p.add_argument("positions", type=Path, help="`padelcam players --positions` output")
    p.add_argument("--video", type=Path, required=True, help="the recording")
    p.add_argument("--out", type=Path, required=True, help="poses .npz")
    _settings(p)

    p = command(
        "rallies", _rallies, "7. the rallies and their hits, from candidates and poses"
    )
    p.add_argument("candidates", type=Path, help="output of `padelcam hit-candidates`")
    p.add_argument("--poses", type=Path, required=True, help="`padelcam poses` output")
    p.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p.add_argument("--out", type=Path, help="rallies .csv")
    p.add_argument("--hits-out", type=Path, help="hits .csv, with their rally")
    p.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p.add_argument("--labels", type=Path, help="hit_labeler .csv: score against it")
    _settings(p)

    # what the client gets
    p = command(
        "report",
        _report,
        "8. the match report and videos: condensed match, highlights",
    )
    p.add_argument("rallies", type=Path, help="rallies .csv of `padelcam rallies`")
    p.add_argument("--hits", type=Path, required=True, help="its hits .csv")
    p.add_argument(
        "--positions",
        type=Path,
        required=True,
        help="`padelcam players --positions` output",
    )
    p.add_argument("--ball", type=Path, required=True, help="`padelcam ball` output")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument("--tracks", type=Path, required=True, help="`padelcam track` output")
    p.add_argument("--cuts", type=Path, metavar="JSON", help="`padelcam cuts` output")
    p.add_argument(
        "--poses",
        type=Path,
        help="`padelcam poses` output: drop more balls of other courts",
    )
    p.add_argument(
        "--video", type=Path, help="the recording (default: the ball file's)"
    )
    p.add_argument("--audio", type=Path, help="its sound, if not in the video file")
    p.add_argument("--out", type=Path, required=True, help="folder for everything")
    p.add_argument("--top", type=int, default=5, help="rallies in the highlights")
    p.add_argument("--no-video", action="store_true", help="the report alone")
    p.add_argument(
        "--epic", action="store_true", help="also highlights with the announcer"
    )
    p.add_argument(
        "--data-view",
        action="store_true",
        help="also highlights on the rendered court, no pixel of the footage",
    )
    _settings(p)

    # training and measuring
    p = command("hits", _hits, "the hits alone, without rallies, to measure them")
    p.add_argument("candidates", type=Path, help="output of `padelcam hit-candidates`")
    p.add_argument("--out", type=Path, help="hits .csv")
    p.add_argument("--model", type=Path, help="override the settings' model")
    p.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p.add_argument("--labels", type=Path, help="hit_labeler .csv: score against it")
    _settings(p)

    p = command(
        "ball-train", _ball_train, "fine-tune the ball network on hand labels (GPU)"
    )
    p.add_argument(
        "plan", type=Path, help="training plan .json (see padelcam.ball.train)"
    )
    p.add_argument("--out", type=Path, required=True, help="fine-tuned weights")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument(
        "--weights", help="start from these, not the plan's init or the settings'"
    )
    _settings(p)

    p = command("ball-eval", _ball_eval, "score the ball track against hand labels")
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
    _settings(p)

    p = command("hits-train", _hits_train, "train the hit scorer on hand-labelled hits")
    p.add_argument(
        "plan", type=Path, help='.json: [{"candidates": ..., "labels": ...}, ...]'
    )
    p.add_argument("--out", type=Path, required=True, help="model file")

    p = command(
        "rallies-train", _rallies_train, "train the in-play model on labelled rallies"
    )
    p.add_argument(
        "plan",
        type=Path,
        help='.json: [{"poses": ..., "labels": ..., "cuts": optional}, ...]',
    )
    p.add_argument("--out", type=Path, required=True, help="model file")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return args.func(args)


def _window(p: argparse.ArgumentParser) -> None:
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--duration", type=float, default=None, help="seconds")


def _settings(p: argparse.ArgumentParser) -> None:
    p.add_argument("--settings", type=Path, default=SETTINGS)


def _end(args) -> float | None:
    return None if args.duration is None else args.start + args.duration


def _fail(msg: str) -> int:
    print(msg, file=sys.stderr)
    return 1


def _used(with_sound: bool) -> str:
    return "picture and sound" if with_sound else "picture only"


# --- the camera


def _probe(args) -> int:
    try:
        info = video.probe(args.video)
    except FileNotFoundError as e:
        return _fail(str(e))
    m, s = divmod(int(info.duration_s), 60)
    h, m = divmod(m, 60)
    print(
        f"{info.path}: {info.width}x{info.height}, {info.fps:.3f} fps, "
        f"{info.frames} frames, {h:d}:{m:02d}:{s:02d}"
    )
    return 0


def _check(args) -> int:
    path = args.court
    try:
        cfg = config.load(path)
        hom = cfg.homography()
    except (OSError, ValueError, ValidationError) as e:
        return _fail(f"{path}: {e}")
    ln = cfg.lens_model()
    und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in cfg.points.items()}
    print(
        f"{path}: {cfg.source}, {cfg.frame_size[0]}x{cfg.frame_size[1]}, "
        f"lens k1={cfg.lens.k1:.3f} k2={cfg.lens.k2:.3f}, {len(cfg.points)} points"
    )
    for name, err in hom.reprojection_errors(und).items():
        print(f"  {name:20s} {err:5.1f} px")
    return 0


def _feature_names() -> list[str]:
    from padelcam.calib import FEATURES

    return list(FEATURES)


def _fit_court(args) -> int:
    import cv2

    from padelcam import calib

    rough = config.load(args.court)
    if args.plate and args.plate.exists():
        plate = cv2.imread(str(args.plate))
    else:
        plate = calib.clean_plate(args.video, args.frames, args.start, args.end)
        if args.plate:
            cv2.imwrite(str(args.plate), plate)
    if (plate.shape[1], plate.shape[0]) != tuple(rough.frame_size):
        return _fail(f"{args.video} does not match {args.court}")
    names = args.features.split(",") if args.features else None
    try:
        res = calib.fit(
            plate,
            rough.homography(),
            rough.lens_model(),
            names=names,
            fix_lens=args.fix_lens,
            free_centre=args.free_centre,
        )
    except ValueError as e:
        return _fail(f"{args.court}: {e}")
    points = calib.points_in_frame(res.hom, res.lens, rough.frame_size)
    lens_cfg = config.LensModel(
        k1=round(res.lens.k1, 4),
        k2=round(res.lens.k2, 4),
        cx=round(res.lens.cx, 1) if args.free_centre else None,
        cy=round(res.lens.cy, 1) if args.free_centre else None,
    )
    out = rough.model_copy(
        update={
            "points": points,
            "lens": lens_cfg,
            "fit_rms": {k: round(v["rms_px"], 2) for k, v in res.report.items()},
        }
    )
    out = config.CourtConfig.model_validate(out.model_dump())
    config.save(out, args.out or args.court)
    print(
        f"lens k1={res.lens.k1:.3f} k2={res.lens.k2:.3f} "
        f"centre=({res.lens.cx:.0f}, {res.lens.cy:.0f}); overall {res.rms:.2f} px RMS"
    )
    for name, r in res.report.items():
        print(
            f"  {name:13s} {r['n']:4d} samples, {100 * r['inliers']:3.0f} % within "
            f"10 px, {r['rms_px']:5.2f} px RMS"
        )
    print(f"{len(points)} points -> {args.out or args.court}")
    if args.debug:
        cv2.imwrite(str(args.debug), calib.draw(plate, res))
    return 0


def _drift(args) -> int:
    from padelcam import calib

    cfg = config.load(args.court)
    hom, ln = cfg.homography(), cfg.lens_model()
    info = video.probe(args.video)
    flagged = 0
    print(f"{'time':>8s}  {'median px':>9s}  {'found':>5s}  worst feature")
    for t in np.arange(5.0, info.duration_s - 5.0, args.every):
        # a small clean plate around t: five frames over ten seconds
        img = calib.clean_plate(args.video, 5, t - 5.0, t + 5.0)
        s = calib.sample(img, hom, ln, half=15)
        r = np.abs(calib.residuals(s, hom, ln))
        rep = calib.report(s, hom, ln)
        med = float(np.median(r)) if len(r) else float("nan")
        worst = max(rep.items(), key=lambda kv: kv[1]["rms_px"], default=None)
        bad = not (med <= args.limit_px)
        flagged += bad
        print(
            f"{t:8.0f}  {med:9.2f}  {len(r):5d}  "
            + (f"{worst[0]} {worst[1]['rms_px']:.1f} px" if worst else "-")
            + ("  DRIFT" if bad else "")
        )
    return 1 if flagged else 0


# --- the stages


def _track(args, frames=None) -> int:
    from padelcam import detect, people

    settings = config.load_settings(args.settings)
    detector = detect.make_detector(settings.detector)
    # the tracker keeps a lost track for as long, in seconds, however often it is fed
    every = settings.people_every
    tcfg = settings.tracker.model_copy(
        update={"track_buffer": round(settings.tracker.track_buffer / every)}
    )
    tracker = detect.make_tracker(tcfg, detector.names)
    info = video.probe(args.video)
    detector.warmup((info.height, info.width))
    plate = None
    if not args.no_appearance:
        import cv2

        from padelcam import calib

        if args.plate and args.plate.exists():
            plate = cv2.imread(str(args.plate))
        else:
            plate = calib.clean_plate(args.video)
            if args.plate:
                cv2.imwrite(str(args.plate), plate)
    stats = {"n": 0, "infer": 0.0}
    t0 = time.perf_counter()

    def rows():
        for fr, tracks, ms in people.track(
            args.video,
            settings,
            detector,
            tracker,
            args.start,
            _end(args),
            plate,
            frames,
        ):
            stats["n"] += 1
            stats["infer"] += ms
            yield fr.index, fr.t_s, tracks

    header = {
        "video": str(args.video),
        "frame_size": [info.width, info.height],
        "fps": info.fps,
        "processing_fps": settings.processing_fps,
        "people_every": settings.people_every,
        "detector": settings.detector.model_dump(),
        "tracker": settings.tracker.model_dump(),
        "appearance": plate is not None,
    }
    people.write_tracks(args.out, rows(), header)
    wall = time.perf_counter() - t0
    n = stats["n"]
    print(
        f"{n} frames in {wall:.1f} s ({n / max(wall, 1e-6):.1f} fps), "
        f"inference {stats['infer'] / max(n, 1):.1f} ms/frame -> {args.out}"
    )
    return 0


def _cuts(args, frames=None) -> int:
    from padelcam import cuts

    found = cuts.detect(args.video, args.start, _end(args), frames)
    cuts.save(args.out, found, args.video, args.start, _end(args))
    print(f"{len(found)} cuts -> {args.out}")
    for t in found:
        print(f"  {int(t // 60)}:{t % 60:05.2f}")
    return 0


def _scan(args) -> int:
    """`track`, `ball` and `cuts` in one pass over the recording: each
    stage in a thread of its own on the frames it takes, decoded once."""
    from argparse import Namespace

    settings = config.load_settings(args.settings)
    fps = video.probe(args.video).fps
    step = max(1, round(fps / settings.processing_fps))
    common = {
        "video": args.video,
        "start": args.start,
        "duration": args.duration,
        "settings": args.settings,
    }
    track = Namespace(
        **common, out=args.tracks, plate=args.plate, no_appearance=args.no_appearance
    )
    ball = Namespace(**common, out=args.ball, weights=None)
    cut = Namespace(**common, out=args.cuts)
    for path in (args.tracks, args.ball, args.cuts):
        path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames = video.frames(args.video, start_s=args.start, end_s=_end(args))
    codes = video.share(
        frames,
        [
            (step, lambda fr: _track(track, fr)),
            (step, lambda fr: _ball(ball, fr)),
            (1, lambda fr: _cuts(cut, fr)),
        ],
    )
    print(f"scan: {time.perf_counter() - t0:.0f} s")
    return max(codes)


def _players(args) -> int:
    from padelcam import cuts, debug, people, players

    if args.debug_write and not args.video:
        return _fail("--debug-write needs --video")
    court_cfg = config.load(args.court)
    settings = config.load_settings(args.settings)
    header, rows = people.read_tracks(args.tracks)
    if tuple(header["frame_size"]) != tuple(court_cfg.frame_size):
        return _fail(
            f"{args.tracks} is {header['frame_size']}, the calibration was made on "
            f"{court_cfg.frame_size}"
        )
    w, h = court_cfg.frame_size
    geo = players.Geometry(court_cfg.homography(), court_cfg.lens_model(), (h, w))
    cut_times = cuts.load(args.cuts)
    assigned, roster, geo = players.assign(
        [(t, tr) for _, t, tr in rows], geo, settings.players, cut_times
    )
    reid = None
    if header.get("appearance") and not args.no_reid:
        from padelcam import identity

        assigned, _, reid = identity.resolve(
            [(t, a) for (_, t, _), a in zip(rows, assigned)], cuts=cut_times
        )
    if args.positions:
        players.write_positions(args.positions, rows, assigned)

    counts: dict[int, int] = {}
    hidden = {players.CUT_BY_FRAME: 0, players.CUT_BY_PERSON: 0}
    for a in assigned:
        counts[len(a)] = counts.get(len(a), 0) + 1
        for c in a.values():
            if c.foot.hidden:
                hidden[c.foot.hidden] += 1
    hm = geo.heights
    span = rows[-1][1] - rows[0][1] if len(rows) > 1 else 0
    print(
        f"{len(rows)} frames, {span:.0f} s; players per frame "
        f"{dict(sorted(counts.items()))}; feet extrapolated: frame edge "
        f"{hidden[players.CUT_BY_FRAME]}, "
        f"behind a player {hidden[players.CUT_BY_PERSON]}"
    )
    if hm:
        print(
            f"height model: {hm.a:.1f} + {hm.b:.3f} * row px ({hm.samples} boxes), "
            f"horizon row {-hm.a / hm.b:.0f}"
        )
    if reid is not None:
        print(
            f"re-id: {reid.segments} segments, {reid.relabelled} relabelled "
            f"({reid.relabelled_s:.0f} of {reid.total_s:.0f} s), "
            f"{reid.dropped_s:.0f} s left unlabelled"
        )
        for t0, t1, tid, old, new, d_old, d_new in reid.changes:
            print(
                f"  {t0:8.2f}-{t1:8.2f}s #{tid} {old} -> {new or 'none'}"
                f"  (distance {d_old:.2f} -> {d_new:.2f})"
            )
    elif not header.get("appearance"):
        print("re-id: off (tracks have no appearance descriptors)")
    if cut_times:
        print(f"edit cuts: {len(cut_times)}")
    per_hour = len(roster.log) / max(span / 3600, 1e-6)
    print(
        f"handovers: {len(roster.log)} ({per_hour:.0f}/h), "
        f"tracker swaps let go: {roster.swaps}"
    )
    for ho in roster.log:
        print(
            f"  {ho.t_s:8.2f}s {ho.label} #{ho.from_track} -> #{ho.to_track}"
            f"  {ho.distance_m:4.1f} m after {ho.gap_s:4.1f} s"
        )
    if args.debug_write:
        debug.write_video(args.debug_write, args.video, rows, assigned, geo, header)
    return 0


def _ball(args, frames=None) -> int:
    from padelcam.ball import detect

    settings = config.load_settings(args.settings)
    cfg = settings.ball
    step = max(1, round(video.probe(args.video).fps / settings.processing_fps))
    t0 = time.perf_counter()
    n, seen, fps = detect.run(
        args.video,
        args.out,
        args.weights or cfg.weights,
        cfg.threshold,
        cfg.half,
        step,
        args.start,
        _end(args),
        cfg.compile,
        frames,
        cfg.stride,
    )
    wall = time.perf_counter() - t0
    print(
        f"{n} frames at {fps:.0f} fps in {wall:.0f} s "
        f"({n / max(wall, 1e-6):.0f} fps); candidates in {seen} -> {args.out}"
    )
    return 0


def _hit_candidates(args) -> int:
    from padelcam import hits
    from padelcam.ball.detect import read_header

    settings = config.load_settings(args.settings)
    vid = args.video or Path(read_header(args.ball)["video"])
    sound = None if args.no_audio else (args.audio or vid)
    header, cands, took = hits.build(
        args.ball,
        args.court,
        args.tracks,
        args.positions,
        vid,
        settings.hits.pose_weights,
        sound,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits.save(args.out, header, cands)
    lag = header["audio"]["delay_s"] if header["audio"] else None
    print(
        f"{len(cands)} candidates, {sum(c.hitter is not None for c in cands)} at a player; "
        f"path {took['path']:.0f} s, pose {took['pose']:.0f} s, "
        + (f"sound {lag:+.2f} s late" if lag is not None else "no sound")
        + f" -> {args.out}"
    )
    return 0


def _poses(args) -> int:
    from padelcam import pose

    settings = config.load_settings(args.settings)
    t0 = time.perf_counter()
    p = pose.sample(
        args.positions, args.video, settings.hits.pose_weights, settings.rallies.step_s
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p.save(args.out)
    posed = float(np.isfinite(p.K[..., 0, 0]).mean()) if len(p.t) else 0.0
    print(
        f"{len(p.t)} samples every {p.step_s} s, {100 * posed:.0f} % of players posed, "
        f"{time.perf_counter() - t0:.0f} s -> {args.out}"
    )
    return 0


def _rallies(args) -> int:
    from padelcam import cuts, hits, pose, rallies

    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    if "net_stops" not in header:
        return _fail(
            f"{args.candidates} has no net stops: run `padelcam hit-candidates` again"
        )
    chosen, with_sound = hits.choose(cands, header, settings.hits.model, args.no_audio)
    try:
        found = rallies.find(
            chosen,
            pose.Poses.load(args.poses),
            rallies.Model.load(settings.rallies.model),
            header["net_stops"],
            cuts.load(args.cuts),
            header.get("catches", []),
        )
    except ValueError as e:
        return _fail(f"{args.poses}: {e}")
    kept = [c for r in found for c in r.hits]
    print(
        f"{len(found)} rallies "
        f"({sum(r.end_by == rallies.BY_NET for r in found)} end at the net, "
        f"{sum(r.end_by == rallies.BY_CATCH for r in found)} at a catch, "
        f"{sum(len(r.hits) == 1 for r in found)} of one serve), "
        f"{len(kept)} of {len(chosen)} hits in them ({_used(with_sound)})"
    )
    if args.out:
        rallies.write_csv(args.out, found)
        print(f"  -> {args.out}")
    if args.hits_out:
        rally_of = {id(c): i for i, r in enumerate(found, 1) for c in r.hits}
        hits.write_csv(args.hits_out, kept, rally_of)
        print(f"  -> {args.hits_out}")
    if args.labels and cands:
        s = rallies.score(found, rallies.truth(args.labels, cands[0].t, cands[-1].t))
        print(
            f"  vs {args.labels}: {s.found} rallies found, {s.labelled} labelled; "
            f"of {s.judged + s.missed} wholly in the stretch {s.missed} missed, "
            f"start within {rallies.END_TOL_S} s {s.start_ok}/{s.judged}, "
            f"end {s.end_ok}/{s.judged}"
        )
        print(f"  hits in rallies, {hits.score_text(kept, args.labels)}")
    return 0


def _report(args) -> int:
    import shutil

    from padelcam import booking, reel, report

    settings = config.load_settings(args.settings)
    b = booking.load(
        args.rallies,
        args.hits,
        args.positions,
        args.ball,
        args.court,
        args.tracks,
        args.cuts,
        args.video,
        args.audio,
        play=_play(args.positions, args.poses, args.cuts, settings),
    )
    data = report.write(b, args.out)
    print(
        f"{data['rallies']} rallies, ball in play {data['in_play_share'] * 100:.0f}% "
        f"of the time, {data['shots']} shots"
    )
    shutil.copyfile(args.rallies, args.out / "rallies.csv")
    shutil.copyfile(args.hits, args.out / "hits.csv")
    print(f"  -> {args.out / 'report.html'}, report.json, rallies.csv, hits.csv")
    if args.no_video:
        return 0
    s = reel.condensed(b, args.out / "condensed.mp4")
    print(f"  -> {args.out / 'condensed.mp4'} ({s:.0f} s of {b.end - b.start:.0f} s)")
    variants = [(False, False)]
    if args.epic or args.data_view:
        variants.append((args.epic, args.data_view))
    for epic, data_view in variants:
        name = "highlights" + ("_epic" if epic else "") + ("_data" if data_view else "")
        out = args.out / f"{name}.mp4"
        s = reel.highlights(
            b, out, args.top, epic, data_view, settings.hits.pose_weights
        )
        print(f"  -> {out} ({s:.0f} s)")
    return 0


def _play(positions, poses, cut_file, settings):
    """padelcam.ball.foreign.Play, if the poses are given."""
    if poses is None:
        return None
    from padelcam.ball.foreign import Play

    return Play.load(positions, poses, Path(settings.rallies.model), cut_file)


# --- training and measuring


def _hits(args) -> int:
    from padelcam import hits

    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    chosen, with_sound = hits.choose(
        cands, header, args.model or settings.hits.model, args.no_audio
    )
    print(f"{len(chosen)} hits ({_used(with_sound)})")
    if args.out:
        hits.write_csv(args.out, chosen)
        print(f"  -> {args.out}")
    if args.labels:
        print(f"  vs {args.labels}, {hits.score_text(chosen, args.labels)}")
    return 0


def _ball_train(args) -> int:
    import json

    from padelcam.ball import train
    from padelcam.ball.evaluate import load_labels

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


def _ball_eval(args) -> int:
    from padelcam.ball.detect import read_candidates
    from padelcam.ball.evaluate import RADIUS_PX, load_labels, score
    from padelcam.ball.foreign import rejector
    from padelcam.ball.track import ball_track

    if (args.positions is None) != (args.poses is None):
        return _fail("--positions and --poses go together")
    if args.poses and not (args.court and args.tracks):
        return _fail("--poses needs --court and --tracks")
    header, rows = read_candidates(args.ball)
    labels = load_labels(args.labels)
    frames = [r[0] for r in rows]
    play = _play(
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


def _hits_train(args) -> int:
    import json

    from padelcam import hits

    models, report = hits.train(json.loads(args.plan.read_text()))
    print("\n".join(report))
    hits.save_models(args.out, models)
    print(f"model -> {args.out}")
    return 0


def _rallies_train(args) -> int:
    import json

    from padelcam import rallies

    try:
        model, report = rallies.train(json.loads(args.plan.read_text()))
    except ValueError as e:
        return _fail(str(e))
    model.save(args.out)
    print(f"{report} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
