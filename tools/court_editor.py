#!/usr/bin/env python3
"""Click the court points on a still and write configs/court_<match>.json.

    uv run tools/court_editor.py data/samples/match_a.mp4 configs/court_match_a.json [--at 600]

Left click places the point named in the window title; Tab skips a point
the camera does not see (a camera on the back wall never sees the near
corners). `u` undoes the last click, `r` starts over, Enter or `w` writes
the file, `q` or Esc quits without writing. Once four points are in, the
court lines are drawn from them through the lens model, so a wrong click
shows as lines that miss the real ones. `--lens K1,K2` sets the radial
distortion (see padelcam.lens); an existing file keeps its lens and points.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padelcam import config, court, lens, video

ORDER = [
    "far_left",
    "far_right",
    "near_left",
    "near_right",
    "net_left",
    "net_right",
    "net_centre",
    "service_near_left",
    "service_near_right",
    "t_near",
    "service_far_left",
    "service_far_right",
    "t_far",
]
WINDOW = "padelcam court editor"
SKIPPED = None


def draw_court(frame, points: dict, ln: lens.Lens) -> None:
    """Court lines through the lens model; stops quietly if the points do
    not fit a homography yet."""
    try:
        und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in points.items()}
        hom = court.Homography.fit(und)
    except ValueError:
        return
    t = np.linspace(0, 1, 200)[:, None]
    for a, b in court.LINES.values():
        seg = np.array(a) + (np.array(b) - np.array(a)) * t
        px = ln.distort(hom.to_pixels(seg))
        px = px[~np.isnan(px).any(axis=1)].round().astype(np.int32)
        if len(px) > 1:
            cv2.polylines(frame, [px.reshape(-1, 1, 2)], False, (0, 255, 255), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--at", type=float, default=600.0, help="still at this second")
    ap.add_argument("--lens", default=None, help="K1,K2 radial distortion")
    args = ap.parse_args()

    base = video.still(args.video, args.at)
    h, w = base.shape[:2]
    # One slot per ORDER entry: a point, SKIPPED, or absent (not reached yet).
    slots: list = []
    lens_model = config.LensModel()
    if args.out.exists():
        old = config.load(args.out)
        lens_model = old.lens
        slots = [old.points.get(k, SKIPPED) for k in ORDER]
        while slots and slots[-1] is SKIPPED:
            slots.pop()
        print(f"loaded {len(old.points)} points from {args.out}")
    if args.lens:
        k1, k2 = (float(v) for v in args.lens.split(","))
        lens_model = config.LensModel(k1=k1, k2=k2)
    ln = lens.Lens(
        lens_model.k1,
        lens_model.k2,
        w / 2 if lens_model.cx is None else lens_model.cx,
        h / 2 if lens_model.cy is None else lens_model.cy,
        float(w),
    )

    def named() -> dict:
        return {k: p for k, p in zip(ORDER, slots) if p is not SKIPPED}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(slots) < len(ORDER):
            slots.append((float(x), float(y)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(w, 1600), int(min(w, 1600) * h / w))
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        frame = base.copy()
        pts = named()
        if len(pts) >= court.MIN_POINTS:
            draw_court(frame, pts, ln)
        for name, (x, y) in pts.items():
            cv2.circle(frame, (int(x), int(y)), 6, (0, 0, 255), 2)
            cv2.putText(
                frame,
                name,
                (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        nxt = (
            f"click {ORDER[len(slots)]} (Tab skips)"
            if len(slots) < len(ORDER)
            else "done, Enter writes"
        )
        cv2.setWindowTitle(WINDOW, f"{WINDOW}: {nxt}")
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            return 1
        if key == ord("u") and slots:
            slots.pop()
        elif key == ord("r"):
            slots.clear()
        elif key == 9 and len(slots) < len(ORDER):  # Tab
            slots.append(SKIPPED)
        elif key in (13, ord("w")) and len(named()) >= court.MIN_POINTS:
            break
    cv2.destroyAllWindows()

    pts = named()
    cfg = config.CourtConfig(
        source=args.video.name,
        frame_size=(w, h),
        points=pts,
        lens=lens_model,
        still_at_s=args.at,
    )
    try:
        hom = cfg.homography()
    except ValueError as e:
        print(f"not written: {e}", file=sys.stderr)
        return 1
    config.save(cfg, args.out)
    print(f"wrote {args.out}")
    und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in pts.items()}
    for name, err in hom.reprojection_errors(und).items():
        print(f"  {name:20s} {err:5.1f} px")
    # Reference still next to the config, as cambox does for zones.
    ref = args.out.with_suffix(".jpg")
    shown = base.copy()
    draw_court(shown, pts, ln)
    cv2.imwrite(str(ref), shown)
    print(f"wrote {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
