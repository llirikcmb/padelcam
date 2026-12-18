"""Command line entry point: `padelcam probe | check | fit-court | drift |
track | players`."""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from padelcam import config, video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="padelcam", description="Match report from one fixed padel-court camera."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="print size, fps and length of a recording")
    p_probe.add_argument("video", type=Path)

    p_check = sub.add_parser("check", help="validate a court calibration file")
    p_check.add_argument("court", type=Path, help="configs/court_<match>.json")

    p_fit = sub.add_parser(
        "fit-court", help="refine a rough calibration from the court's own lines"
    )
    p_fit.add_argument("video", type=Path)
    p_fit.add_argument("--court", type=Path, required=True, help="rough calibration")
    p_fit.add_argument("--out", type=Path, help="default: overwrite --court")
    p_fit.add_argument("--frames", type=int, default=15, help="for the clean plate")
    p_fit.add_argument("--start", type=float, default=0.0, help="seconds")
    p_fit.add_argument("--end", type=float, default=None, help="seconds")
    p_fit.add_argument("--plate", type=Path, help="cache the clean plate here")
    p_fit.add_argument("--fix-lens", action="store_true", help="keep k1, k2")
    p_fit.add_argument(
        "--free-centre", action="store_true", help="fit the distortion centre too"
    )
    p_fit.add_argument(
        "--features", help="comma-separated subset of " + ", ".join(_feature_names())
    )
    p_fit.add_argument("--debug", type=Path, metavar="JPG", help="overlay picture")

    p_drift = sub.add_parser(
        "drift", help="court features over time against a fixed calibration"
    )
    p_drift.add_argument("video", type=Path)
    p_drift.add_argument("--court", type=Path, required=True)
    p_drift.add_argument("--every", type=float, default=600.0, help="seconds")
    p_drift.add_argument(
        "--limit-px", type=float, default=3.0, help="median error that flags drift"
    )

    p_track = sub.add_parser("track", help="stage 1: detect and track people (GPU)")
    p_track.add_argument("video", type=Path)
    p_track.add_argument("--out", type=Path, required=True, help="tracks .jsonl")
    p_track.add_argument("--settings", type=Path, default=Path("configs/settings.json"))
    p_track.add_argument("--start", type=float, default=0.0, help="seconds")
    p_track.add_argument("--duration", type=float, default=None, help="seconds")
    p_track.add_argument(
        "--plate", type=Path, help="clean plate image (cached here if missing)"
    )
    p_track.add_argument(
        "--no-appearance", action="store_true", help="skip appearance descriptors"
    )

    p_ball = sub.add_parser("ball", help="stage 1b: ball candidates per frame (GPU)")
    p_ball.add_argument("video", type=Path)
    p_ball.add_argument(
        "--out", type=Path, required=True, help="ball candidates .jsonl"
    )
    p_ball.add_argument("--settings", type=Path, default=Path("configs/settings.json"))
    p_ball.add_argument("--start", type=float, default=0.0, help="seconds")
    p_ball.add_argument("--duration", type=float, default=None, help="seconds")
    p_ball.add_argument("--weights", help="override the settings' ball weights")

    p_bt = sub.add_parser(
        "ball-train", help="fine-tune the ball network on hand labels (GPU)"
    )
    p_bt.add_argument(
        "plan", type=Path, help="training plan .json (see padelcam.ball.train)"
    )
    p_bt.add_argument("--out", type=Path, required=True, help="fine-tuned weights")
    p_bt.add_argument("--settings", type=Path, default=Path("configs/settings.json"))
    p_bt.add_argument("--epochs", type=int, default=8)
    p_bt.add_argument(
        "--weights", help="start from these, not the plan's init or the settings'"
    )

    p_be = sub.add_parser("ball-eval", help="score the ball track against hand labels")
    p_be.add_argument("ball", type=Path, help="output of `padelcam ball`")
    p_be.add_argument("--labels", type=Path, required=True, help="ball_labeler .csv")
    p_be.add_argument(
        "--court", type=Path, help="court_<match>.json: drop balls of other courts"
    )
    p_be.add_argument(
        "--tracks",
        type=Path,
        help="`padelcam track` output: drop balls carried by a player",
    )

    p_hc = sub.add_parser(
        "hit-candidates",
        help="stage 3: where the ball's path breaks, who is at it, pose and sound (GPU)",
    )
    p_hc.add_argument("ball", type=Path, help="output of `padelcam ball`")
    p_hc.add_argument(
        "--tracks", type=Path, required=True, help="`padelcam track` output"
    )
    p_hc.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p_hc.add_argument(
        "--positions",
        type=Path,
        required=True,
        help="`padelcam players --positions` output",
    )
    p_hc.add_argument("--out", type=Path, required=True, help="candidates .jsonl")
    p_hc.add_argument(
        "--video", type=Path, help="the recording (default: the ball file's)"
    )
    p_hc.add_argument("--audio", type=Path, help="its sound, if not in the video file")
    p_hc.add_argument("--no-audio", action="store_true", help="picture only")
    p_hc.add_argument("--settings", type=Path, default=Path("configs/settings.json"))

    p_ht = sub.add_parser(
        "hits-train", help="train the hit model on hand-labelled hits"
    )
    p_ht.add_argument(
        "plan", type=Path, help='.json: [{"candidates": ..., "labels": ...}, ...]'
    )
    p_ht.add_argument("--out", type=Path, required=True, help="model file")

    p_hits = sub.add_parser("hits", help="stage 3b: the hits, from the candidates")
    p_hits.add_argument(
        "candidates", type=Path, help="output of `padelcam hit-candidates`"
    )
    p_hits.add_argument("--out", type=Path, help="hits .csv")
    p_hits.add_argument("--model", type=Path, help="override the settings' model")
    p_hits.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p_hits.add_argument(
        "--labels", type=Path, help="hit_labeler .csv: score against it"
    )
    p_hits.add_argument("--settings", type=Path, default=Path("configs/settings.json"))

    p_po = sub.add_parser(
        "poses", help="stage 4: every player's pose a few times a second (GPU)"
    )
    p_po.add_argument(
        "positions", type=Path, help="`padelcam players --positions` output"
    )
    p_po.add_argument("--video", type=Path, required=True, help="the recording")
    p_po.add_argument("--out", type=Path, required=True, help="poses .npz")
    p_po.add_argument("--settings", type=Path, default=Path("configs/settings.json"))

    p_rt = sub.add_parser(
        "rallies-train", help="train the in-play model on hand-labelled rallies"
    )
    p_rt.add_argument(
        "plan",
        type=Path,
        help='.json: [{"poses": ..., "labels": ..., "cuts": optional}, ...]',
    )
    p_rt.add_argument("--out", type=Path, required=True, help="model file")

    p_ra = sub.add_parser(
        "rallies", help="stage 4b: the rallies and their hits, from hits and poses"
    )
    p_ra.add_argument(
        "candidates", type=Path, help="output of `padelcam hit-candidates`"
    )
    p_ra.add_argument(
        "--poses", type=Path, required=True, help="`padelcam poses` output"
    )
    p_ra.add_argument(
        "--tracks", type=Path, required=True, help="`padelcam track` output"
    )
    p_ra.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p_ra.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p_ra.add_argument("--out", type=Path, help="rallies .csv")
    p_ra.add_argument("--hits-out", type=Path, help="hits .csv, with their rally")
    p_ra.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p_ra.add_argument("--labels", type=Path, help="hit_labeler .csv: score against it")
    p_ra.add_argument("--settings", type=Path, default=Path("configs/settings.json"))

    p_cuts = sub.add_parser(
        "cuts", help="find edit cuts (jumps in time) in a recording"
    )
    p_cuts.add_argument("video", type=Path)
    p_cuts.add_argument("--out", type=Path, required=True, help="cuts .json")
    p_cuts.add_argument("--start", type=float, default=0.0, help="seconds")
    p_cuts.add_argument("--duration", type=float, default=None, help="seconds")

    p_pl = sub.add_parser("players", help="stage 2: the four players from tracks")
    p_pl.add_argument("tracks", type=Path, help="output of `padelcam track`")
    p_pl.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p_pl.add_argument("--settings", type=Path, default=Path("configs/settings.json"))
    p_pl.add_argument(
        "--positions", type=Path, metavar="JSONL", help="per-frame player positions"
    )
    p_pl.add_argument(
        "--debug-write", type=Path, metavar="MP4", help="annotated video at 720p"
    )
    p_pl.add_argument("--video", type=Path, help="the recording, for --debug-write")
    p_pl.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p_pl.add_argument(
        "--no-reid",
        action="store_true",
        help="keep the roster's labels (positions only), for comparison",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "probe":
        return _probe(args.video)
    if args.command == "check":
        return _check(args.court)
    if args.command == "fit-court":
        return _fit_court(args)
    if args.command == "drift":
        return _drift(args)
    if args.command == "track":
        return _track(args)
    if args.command == "ball":
        return _ball(args)
    if args.command == "ball-train":
        return _ball_train(args)
    if args.command == "ball-eval":
        return _ball_eval(args)
    if args.command == "cuts":
        return _cuts(args)
    if args.command == "hit-candidates":
        return _hit_candidates(args)
    if args.command == "hits-train":
        return _hits_train(args)
    if args.command == "hits":
        return _hits(args)
    if args.command == "poses":
        return _poses(args)
    if args.command == "rallies-train":
        return _rallies_train(args)
    if args.command == "rallies":
        return _rallies(args)
    if args.command == "players":
        return _players(args)
    return 2


def _probe(path: Path) -> int:
    try:
        info = video.probe(path)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    m, s = divmod(int(info.duration_s), 60)
    h, m = divmod(m, 60)
    print(
        f"{info.path}: {info.width}x{info.height}, {info.fps:.3f} fps, "
        f"{info.frames} frames, {h:d}:{m:02d}:{s:02d}"
    )
    return 0


def _check(path: Path) -> int:
    try:
        cfg = config.load(path)
    except (OSError, ValueError, ValidationError) as e:
        print(f"{path}: {e}", file=sys.stderr)
        return 1
    try:
        hom = cfg.homography()
    except ValueError as e:
        print(f"{path}: {e}", file=sys.stderr)
        return 1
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
        print(f"{args.video} does not match {args.court}", file=sys.stderr)
        return 1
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
        print(f"{args.court}: {e}", file=sys.stderr)
        return 1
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


def _track(args) -> int:
    from padelcam import detect, pipeline

    settings = config.load_settings(args.settings)
    detector = detect.make_detector(settings.detector)
    tracker = detect.make_tracker(settings.tracker, detector.names)
    info = video.probe(args.video)
    detector.warmup((info.height, info.width))
    end = None if args.duration is None else args.start + args.duration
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
        for fr, tracks, ms in pipeline.track(
            args.video, settings, detector, tracker, args.start, end, plate
        ):
            stats["n"] += 1
            stats["infer"] += ms
            yield fr.index, fr.t_s, tracks

    header = {
        "video": str(args.video),
        "frame_size": [info.width, info.height],
        "fps": info.fps,
        "processing_fps": settings.processing_fps,
        "detector": settings.detector.model_dump(),
        "tracker": settings.tracker.model_dump(),
        "appearance": plate is not None,
    }
    pipeline.write_tracks(args.out, rows(), header)
    wall = time.perf_counter() - t0
    n = stats["n"]
    print(
        f"{n} frames in {wall:.1f} s ({n / max(wall, 1e-6):.1f} fps), "
        f"inference {stats['infer'] / max(n, 1):.1f} ms/frame -> {args.out}"
    )
    return 0


def _ball(args) -> int:
    import json

    from padelcam.ball.contrast import OFFSETS_S, Buffer
    from padelcam.ball.detect import BallDetector

    settings = config.load_settings(args.settings)
    cfg = settings.ball
    weights = args.weights or cfg.weights
    det = BallDetector(weights, threshold=cfg.threshold, half=cfg.half)
    info = video.probe(args.video)
    step = max(1, round(info.fps / settings.processing_fps))
    end = None if args.duration is None else args.start + args.duration
    stamps: list[tuple[int, float]] = []
    buf = Buffer(info.fps / step)

    def images():
        for fr in video.frames(args.video, step=step, start_s=args.start, end_s=end):
            stamps.append((fr.index, fr.t_s))
            yield fr.image

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n = seen = 0
    with open(args.out, "w") as f:
        header = {
            "video": str(args.video),
            "frame_size": [info.width, info.height],
            "fps": info.fps / step,
            "weights": str(weights),
            "threshold": cfg.threshold,
            "contrast_offsets_s": list(OFFSETS_S),
        }
        f.write(json.dumps({"header": header}) + "\n")

        def write(done):
            nonlocal n, seen
            for k, cands, contrast in done:
                index, t_s = stamps[k]
                n += 1
                seen += bool(cands)
                row = [
                    [
                        round(c.x, 1),
                        round(c.y, 1),
                        round(c.score, 2),
                        round(c.peak, 3),
                        None if math.isnan(v) else round(v),
                    ]
                    for c, v in zip(cands, contrast, strict=True)
                ]
                r = {"frame": index, "t": round(t_s, 3), "c": row}
                f.write(json.dumps(r) + "\n")

        for k, cands in enumerate(det.detect(buf.tap(images()))):
            buf.push(k, [(c.x, c.y, c) for c in cands])
            write((k, [c for *_, c in row], v) for k, row, v in buf.ready())
        write((k, [c for *_, c in row], v) for k, row, v in buf.flush())
    wall = time.perf_counter() - t0
    print(
        f"{n} frames at {info.fps / step:.0f} fps in {wall:.0f} s "
        f"({n / max(wall, 1e-6):.0f} fps); candidates in {seen} -> {args.out}"
    )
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
    from padelcam.ball.reject import rejector
    from padelcam.ball.track import ball_track

    header, rows = read_candidates(args.ball)
    labels = load_labels(args.labels)
    frames = [r[0] for r in rows]
    reject = rejector(header["fps"], args.court, args.tracks, frames)
    track = ball_track([r[2] for r in rows], header["fps"], reject)
    variants = {
        "detector (top peak)": {
            f: (max(c, key=lambda c: c[3])[:2] if c else None) for f, _, c in rows
        },
        "tracker, seen only": {
            f: None if p is None or p.kind != "seen" else (p.x, p.y)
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
        + ":"
    )
    for name, pts in variants.items():
        s = score(pts, labels)
        print(
            f"  {name:22s} found {s.found:4d}/{s.visible:<4d} {100 * s.found_rate:5.1f} %"
            f"   false {s.false:4d}/{s.reported:<4d} {100 * s.false_rate:5.1f} %"
        )
    return 0


def _hit_candidates(args) -> int:
    import numpy as np

    from padelcam import audio, hits
    from padelcam.ball.detect import read_candidates
    from padelcam.ball.events import events
    from padelcam.ball.reject import rejector
    from padelcam.ball.track import ball_track

    settings = config.load_settings(args.settings)
    t0 = time.perf_counter()
    header, rows = read_candidates(args.ball)
    fps = header["fps"]
    vid = args.video or Path(header["video"])
    frames = [r[0] for r in rows]
    times = [r[1] for r in rows]
    track = ball_track(
        [r[2] for r in rows], fps, rejector(fps, args.court, args.tracks, frames)
    )
    positions = hits.load_positions(args.positions)
    cands = hits.candidates(events(track, fps), track, frames, times, positions, fps)
    t1 = time.perf_counter()
    hits.add_pose(cands, vid, settings.hits.pose_weights, track, frames, positions, fps)
    t2 = time.perf_counter()
    out_header = {"ball": str(args.ball), "video": str(vid), "fps": fps, "audio": None}
    sound = None
    if not args.no_audio and times:
        span = times[-1] - times[0] + 1.0
        sound = audio.load(args.audio or vid, times[0], span)
    if sound is not None:
        o = audio.onsets(sound, start_s=times[0])
        ts = np.array([c.t for c in cands])
        lag = audio.delay(o, ts)
        for c, row in zip(cands, audio.features(o, ts, lag), strict=True):
            c.features.update(zip(audio.FEATURES, map(float, row), strict=True))
        out_header["audio"] = {"source": str(args.audio or vid), "delay_s": lag}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits.save(args.out, out_header, cands)
    print(
        f"{len(cands)} candidates, {sum(c.hitter is not None for c in cands)} at a player; "
        f"path {t1 - t0:.0f} s, pose {t2 - t1:.0f} s, "
        + (f"sound {lag:+.2f} s late" if sound is not None else "no sound")
        + f" -> {args.out}"
    )
    return 0


def _hits_train(args) -> int:
    import json

    import numpy as np

    from padelcam import audio, hits

    plan = json.loads(args.plan.read_text())
    sets = []
    for s in plan:
        _, cands = hits.load(s["candidates"])
        hit_t, _ = hits.load_labels(s["labels"])
        sets.append((cands, hits.targets(cands, hit_t)))
    names = {"video": hits.FEATURES, "audio": hits.FEATURES + audio.FEATURES}
    decoders = {
        "video": hits.Decoder(bias=-2.5),
        "audio": hits.Decoder(bias=-2.75),
    }
    models = {}
    for kind, feats in names.items():
        use = [(c, y) for c, y in sets if c and all(f in c[0].features for f in feats)]
        if not use:
            print(f"{kind}: no candidates with these features, skipped")
            continue
        X = np.vstack([hits.matrix(c, feats) for c, _ in use])
        y = np.concatenate([y for _, y in use])
        models[kind] = hits.Model.fit(X, y, feats, decoders[kind])
        print(f"{kind}: {len(use)} windows, {int(y.sum())} hits of {len(y)} candidates")
    hits.save_models(args.out, models)
    print(f"model -> {args.out}")
    return 0


def _decode_hits(cands, header, model_path, no_audio):
    """The decoded hits and which model chose them ("audio" or "video")."""
    from padelcam import hits

    models = hits.load_models(model_path)
    kind = (
        "audio"
        if header.get("audio") and not no_audio and "audio" in models
        else "video"
    )
    m = models[kind]
    return hits.decode(
        cands, m.log_odds(hits.matrix(cands, m.features)), m.decoder
    ), kind


def _write_hits(path, chosen, rally_of=None) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "t", "player", "half", "x", "y"]
            + (["rally"] if rally_of is not None else [])
        )
        for c in chosen:
            w.writerow(
                [
                    c.frame,
                    f"{c.t:.3f}",
                    c.hitter.name,
                    "near" if c.hitter.near else "far",
                    round(c.event.x),
                    round(c.event.y),
                ]
                + ([rally_of[id(c)]] if rally_of is not None else [])
            )


def _hit_score(chosen, labels) -> str:
    from padelcam import hits

    hit_t, _ = hits.load_labels(labels)
    right, reported, labelled = hits.score(chosen, hit_t)
    return (
        f"within {hits.TOL_S} s: recall {right}/{labelled} "
        f"{100 * right / max(labelled, 1):.1f} %, precision {right}/{reported} "
        f"{100 * right / max(reported, 1):.1f} %"
    )


def _hits(args) -> int:
    from padelcam import hits

    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    chosen, kind = _decode_hits(
        cands, header, args.model or settings.hits.model, args.no_audio
    )
    print(
        f"{len(chosen)} hits ({'picture and sound' if kind == 'audio' else 'picture only'})"
    )
    if args.out:
        _write_hits(args.out, chosen)
        print(f"  -> {args.out}")
    if args.labels:
        print(f"  vs {args.labels}, {_hit_score(chosen, args.labels)}")
    return 0


def _poses(args) -> int:
    from padelcam import rallies

    settings = config.load_settings(args.settings)
    t0 = time.perf_counter()
    p = rallies.poses(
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


def _cut_times(path) -> list[float]:
    import json

    return json.loads(Path(path).read_text())["cuts"] if path else []


def _rallies_train(args) -> int:
    import json

    from padelcam import rallies

    plan = json.loads(args.plan.read_text())
    Xs, ys, names, steps = [], [], None, set()
    for s in plan:
        p = rallies.Poses.load(s["poses"])
        X, names = rallies.features(p, _cut_times(s.get("cuts")))
        Xs.append(X)
        ys.append(rallies.in_play(p.t, rallies.label_spans(s["labels"])))
        steps.add(p.step_s)
    if len(steps) != 1:
        print(f"poses sampled at different steps: {sorted(steps)}", file=sys.stderr)
        return 1
    y = np.concatenate(ys)
    m = rallies.Model.fit(np.vstack(Xs), y, names, steps.pop())
    m.save(args.out)
    print(
        f"{len(plan)} stretches, {len(y)} samples, {100 * y.mean():.0f} % in play "
        f"-> {args.out}"
    )
    return 0


def _rallies(args) -> int:
    import csv

    from padelcam import hits, rallies
    from padelcam.ball.detect import read_candidates
    from padelcam.ball.reject import rejector
    from padelcam.ball.track import ball_track

    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    chosen, kind = _decode_hits(cands, header, settings.hits.model, args.no_audio)
    p = rallies.Poses.load(args.poses)
    model = rallies.Model.load(settings.rallies.model)
    if abs(model.step_s - p.step_s) > 1e-6:
        print(
            f"{args.poses} is sampled every {p.step_s} s, the model was trained "
            f"on {model.step_s} s",
            file=sys.stderr,
        )
        return 1
    cuts = _cut_times(args.cuts)
    X, names = rallies.features(p, cuts)
    lo = model.log_odds(X[:, [names.index(n) for n in model.features]])

    ball_header, rows = read_candidates(Path(header["ball"]))
    fps = ball_header["fps"]
    frames = [r[0] for r in rows]
    track = ball_track(
        [r[2] for r in rows], fps, rejector(fps, args.court, args.tracks, frames)
    )
    cfg = config.load(args.court)
    hom, lens = cfg.homography(), cfg.lens_model()
    times = [r[1] for r in rows]
    stops = rallies.net_stops(
        track, times, lambda xy: hom.to_metres(lens.undistort(xy)), fps
    )
    found = rallies.assemble(chosen, p.t, lo, stops, cuts)
    found = rallies.lone_serves(
        found, chosen, lambda c: rallies.serve_flight(c, track, times, p), stops, cuts
    )
    kept = [c for r in found for c in r.hits]
    print(
        f"{len(found)} rallies ({sum(r.end_by == 'net' for r in found)} end at the net, "
        f"{sum(len(r.hits) == 1 for r in found)} of one serve), "
        f"{len(kept)} of {len(chosen)} hits in them "
        f"({'picture and sound' if kind == 'audio' else 'picture only'})"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rally", "start", "end", "end_by", "hits"])
            for i, r in enumerate(found, 1):
                w.writerow([i, f"{r.start:.3f}", f"{r.end:.3f}", r.end_by, len(r.hits)])
        print(f"  -> {args.out}")
    if args.hits_out:
        _write_hits(
            args.hits_out,
            kept,
            {id(c): i for i, r in enumerate(found, 1) for c in r.hits},
        )
        print(f"  -> {args.hits_out}")
    if args.labels and cands:
        labelled = rallies.truth(args.labels, cands[0].t, cands[-1].t)
        s = rallies.score(found, labelled)
        print(
            f"  vs {args.labels}: {s.found} rallies found, {s.labelled} labelled; "
            f"of {s.judged + s.missed} wholly in the stretch {s.missed} missed, "
            f"start within {rallies.END_TOL_S} s {s.start_ok}/{s.judged}, "
            f"end {s.end_ok}/{s.judged}"
        )
        print(f"  hits in rallies, {_hit_score(kept, args.labels)}")
    return 0


def _cuts(args) -> int:
    import json

    from padelcam import cuts

    end = None if args.duration is None else args.start + args.duration
    found = cuts.detect(args.video, args.start, end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "video": str(args.video),
                "start": args.start,
                "end": end,
                "cuts": [round(t, 3) for t in found],
            },
            indent=1,
        )
        + "\n"
    )
    print(f"{len(found)} cuts -> {args.out}")
    for t in found:
        print(f"  {int(t // 60)}:{t % 60:05.2f}")
    return 0


def _players(args) -> int:
    import json

    from padelcam import pipeline, players

    court_cfg = config.load(args.court)
    settings = config.load_settings(args.settings)
    header, rows = pipeline.read_tracks(args.tracks)
    if tuple(header["frame_size"]) != tuple(court_cfg.frame_size):
        print(
            f"{args.tracks} is {header['frame_size']}, the calibration was made on "
            f"{court_cfg.frame_size}",
            file=sys.stderr,
        )
        return 1
    w, h = court_cfg.frame_size
    geo = players.Geometry(court_cfg.homography(), court_cfg.lens_model(), (h, w))
    cut_times = json.loads(args.cuts.read_text())["cuts"] if args.cuts else []
    assigned, roster, geo = players.assign(
        [(t, tr) for _, t, tr in rows], geo, settings.players, cut_times
    )
    reid = None
    if header.get("appearance") and not args.no_reid:
        from padelcam import identity

        assigned, _, reid = identity.resolve(
            [(t, a) for (_, t, _), a in zip(rows, assigned)], cuts=cut_times
        )
    counts: dict[int, int] = {}
    hidden = {"frame": 0, "box": 0}
    for a in assigned:
        counts[len(a)] = counts.get(len(a), 0) + 1
        for c in a.values():
            if c.foot.hidden:
                hidden[c.foot.hidden] += 1
    if args.positions:
        with open(args.positions, "w") as f:
            for (index, t_s, _), a in zip(rows, assigned):
                f.write(
                    json.dumps(
                        {
                            "frame": index,
                            "t": t_s,
                            "players": {
                                k: {
                                    "track": c.track.id,
                                    "xy_m": [round(v, 2) for v in c.xy_m],
                                    "box": c.track.xyxy,
                                    "hidden": c.foot.hidden,
                                    "on_court": c.inside,
                                }
                                for k, c in a.items()
                            },
                        }
                    )
                    + "\n"
                )
    hm = geo.heights
    span = rows[-1][1] - rows[0][1] if len(rows) > 1 else 0
    print(
        f"{len(rows)} frames, {span:.0f} s; players per frame "
        f"{dict(sorted(counts.items()))}; feet extrapolated: frame edge "
        f"{hidden['frame']}, behind a player {hidden['box']}"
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
    per_hour = len(roster.log) / max(span / 3600, 1e-6)
    if cut_times:
        print(f"edit cuts: {len(cut_times)}")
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
        if not args.video:
            print("--debug-write needs --video", file=sys.stderr)
            return 1
        _write_debug(args, rows, assigned, geo, header)
    return 0


def _write_debug(args, rows, assigned, geo, header) -> None:
    import cv2

    from padelcam import debug

    by_frame = {index: (tracks, a) for (index, _, tracks), a in zip(rows, assigned)}
    writer = cv2.VideoWriter(
        str(args.debug_write),
        cv2.VideoWriter_fourcc(*"mp4v"),
        header["processing_fps"],
        (1280, 720),
    )
    step = max(1, round(header["fps"] / header["processing_fps"]))
    first, last = rows[0][0], rows[-1][0]
    for fr in video.frames(
        args.video,
        step=step,
        start_s=first / header["fps"],
        end_s=(last + 1) / header["fps"],
    ):
        if fr.index not in by_frame:
            continue
        tracks, a = by_frame[fr.index]
        chosen = {c.track.id for c in a.values()}
        frame = fr.image
        debug.draw_court(frame, geo.hom, geo.lens)
        debug.draw_players(frame, a, [t for t in tracks if t.id not in chosen])
        debug.draw_minimap(frame, a)
        debug.draw_hud(frame, f"{fr.t_s:7.2f}s  players {len(a)}  people {len(tracks)}")
        writer.write(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA))
    writer.release()


if __name__ == "__main__":
    sys.exit(main())
