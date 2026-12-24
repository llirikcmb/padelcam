"""The camera: probe a recording, check and fit a court calibration,
watch it drift."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError

from padelcam import config
from padelcam.cli.common import fail
from padelcam.geometry import calib
from padelcam.media import video


def _feature_names() -> list[str]:
    return list(calib.FEATURES)


def _probe_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)


def _probe(args) -> int:
    try:
        info = video.probe(args.video)
    except FileNotFoundError as e:
        return fail(str(e))
    m, s = divmod(int(info.duration_s), 60)
    h, m = divmod(m, 60)
    print(
        f"{info.path}: {info.width}x{info.height}, {info.fps:.3f} fps, "
        f"{info.frames} frames, {h:d}:{m:02d}:{s:02d}"
    )
    return 0


def _check_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("court", type=Path, help="configs/court_<match>.json")


def _check(args) -> int:
    path = args.court
    try:
        cfg = config.load(path)
        hom = cfg.homography()
    except (OSError, ValueError, ValidationError) as e:
        return fail(f"{path}: {e}")
    ln = cfg.lens_model()
    und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in cfg.points.items()}
    print(
        f"{path}: {cfg.source}, {cfg.frame_size[0]}x{cfg.frame_size[1]}, "
        f"lens k1={cfg.lens.k1:.3f} k2={cfg.lens.k2:.3f}, {len(cfg.points)} points"
    )
    for name, err in hom.reprojection_errors(und).items():
        print(f"  {name:20s} {err:5.1f} px")
    return 0


def _fit_court_args(p: argparse.ArgumentParser) -> None:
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


def _fit_court(args) -> int:
    rough = config.load(args.court)
    if args.plate and args.plate.exists():
        plate = cv2.imread(str(args.plate))
        if plate is None:
            return fail(f"cannot read {args.plate}")
    else:
        plate = calib.clean_plate(args.video, args.frames, args.start, args.end)
        if args.plate:
            cv2.imwrite(str(args.plate), plate)
    if (plate.shape[1], plate.shape[0]) != tuple(rough.frame_size):
        return fail(f"{args.video} does not match {args.court}")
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
        return fail(f"{args.court}: {e}")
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


def _drift_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--court", type=Path, required=True)
    p.add_argument("--every", type=float, default=600.0, help="seconds")
    p.add_argument(
        "--limit-px", type=float, default=3.0, help="median error that flags drift"
    )


def _drift(args) -> int:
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


COMMANDS = {
    "probe": (_probe_args, _probe),
    "check": (_check_args, _check),
    "fit-court": (_fit_court_args, _fit_court),
    "drift": (_drift_args, _drift),
}
