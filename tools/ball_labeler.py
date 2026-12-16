#!/usr/bin/env python3
"""Hand labels for the ball: one point (or none) per sampled frame.

    uv run tools/ball_labeler.py data/samples/match_a.mp4 data/labels/ball_match_a.csv \\
        --start 1200 --duration 300 --every 5 --ball data/ball/match_a_1200.jsonl

Two windows. The frame, with the tracker's guess as a yellow ring (from
--ball, the output of `padelcam ball`); and a zoom: the same spot in the
frame before, this frame and the frame after, three times larger, so a
small or blurred ball shows by moving. The zoom follows the mouse while
it is over the frame, else the guess.

What to label: the ball of THIS court, wherever it is (in flight, on the
floor, in a hand). Balls on other courts are not the ball.

    left click  (frame or zoom's middle panel)  the ball is here; next frame
    space       the guess is right (or: no guess and no ball); next frame
    n           no ball of this court visible; next frame
    h           the ball is in the frame but cannot be placed (hidden,
                one blurred streak among several); next frame
    k           keep this frame's label as it is (when going over labelled
                frames again); next frame
    p           play from 0.7 s before to 0.5 s after this frame at half
                speed, the guess ring kept in place (any key stops)
    b           back one frame
    q / Esc     save and quit (every label is saved at once anyway)

The CSV (frame, t, x, y, vis, ...) keeps vis 1 = placed, 0 = no ball,
2 = cannot be placed; a rerun on the same file resumes where it stopped.
tools/ball_review.py later sorts out disputed frames (carried and still
balls, a second ball: vis 3 and 4, x2, y2, vis2; see
padelcam.ball.evaluate).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padelcam import config, video
from padelcam.ball import detect, track

MAIN = "ball labeler"
ZOOM = "ball labeler: before / now / after"
VIEW_W = 1600
CROP = 100  # px each side of the centre in the full frame
ZOOM_K = 3


COLUMNS = ["frame", "t", "x", "y", "vis", "x2", "y2", "vis2", "reviewed"]


def load_labels(path: Path) -> dict[int, dict[str, str]]:
    """frame -> row (strings; the columns of COLUMNS, "" where unset)."""
    if not path.exists():
        return {}
    with open(path) as f:
        return {
            int(r["frame"]): {k: r.get(k) or "" for k in COLUMNS}
            for r in csv.DictReader(f)
        }


def row(frame: int, t: float, x="", y="", vis=0, **extra) -> dict[str, str]:
    r = {k: "" for k in COLUMNS}
    r.update(frame=str(frame), t=f"{t:.3f}", x=str(x), y=str(y), vis=str(vis))
    r.update({k: str(v) for k, v in extra.items()})
    return r


def save_labels(path: Path, labels: dict[int, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for fr in sorted(labels):
            w.writerow(labels[fr])
    tmp.replace(path)


class Reader:
    """Frames by index, with the neighbours the zoom needs."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.cache: dict[int, np.ndarray] = {}

    def get(self, index: int) -> np.ndarray:
        if index not in self.cache:
            if len(self.cache) > 32:
                self.cache.clear()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, im = self.cap.read()
            self.cache[index] = im if ok else np.zeros((1080, 1920, 3), np.uint8)
        return self.cache[index]


def crop(im: np.ndarray, cx: float, cy: float) -> np.ndarray:
    pad = cv2.copyMakeBorder(im, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT)
    x, y = round(cx) + CROP, round(cy) + CROP
    c = pad[y - CROP : y + CROP, x - CROP : x + CROP]
    return cv2.resize(c, None, fx=ZOOM_K, fy=ZOOM_K, interpolation=cv2.INTER_NEAREST)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path, help="labels .csv (resumed if it exists)")
    ap.add_argument("--start", type=float, required=True, help="seconds")
    ap.add_argument("--duration", type=float, default=300.0, help="seconds")
    ap.add_argument(
        "--every", type=int, default=5, help="label every n-th processed frame"
    )
    ap.add_argument("--ball", type=Path, help="`padelcam ball` output for the guesses")
    ap.add_argument("--settings", type=Path, default=Path("configs/settings.json"))
    ap.add_argument(
        "--frames",
        type=Path,
        help="a text file of frame numbers: go over just these again, labelled or not",
    )
    args = ap.parse_args()

    info = video.probe(args.video)
    step = max(1, round(info.fps / config.load_settings(args.settings).processing_fps))
    first = round(args.start * info.fps)
    last = min(info.frames - 1, round((args.start + args.duration) * info.fps))
    todo = list(range(first, last, step * args.every))

    guess: dict[int, tuple[float, float]] = {}
    if args.ball:
        _, rows = detect.read_candidates(args.ball)
        pts = track.ball_track([r[2] for r in rows], info.fps / step)
        guess = {r[0]: (p.x, p.y) for r, p in zip(rows, pts, strict=True) if p}

    labels = load_labels(args.out)
    if args.frames:
        wanted = {int(w) for w in args.frames.read_text().split()}
        todo = [f for f in todo if f in wanted]
        k = 0
    else:
        k = next((i for i, f in enumerate(todo) if f not in labels), len(todo))
    reader = Reader(args.video)
    scale = VIEW_W / info.width
    state = {"mouse": None, "click": None}

    def on_main(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse"] = (x / scale, y / scale)
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x / scale, y / scale)

    def on_zoom(event, x, y, flags, param):
        side = 2 * CROP * ZOOM_K
        if event == cv2.EVENT_LBUTTONDOWN and side <= x < 2 * side and state["centre"]:
            cx, cy = state["centre"]
            state["click"] = (
                cx + (x - side) / ZOOM_K - CROP,
                cy + y / ZOOM_K - CROP,
            )

    cv2.namedWindow(MAIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN, VIEW_W, int(VIEW_W * info.height / info.width))
    cv2.setMouseCallback(MAIN, on_main)
    cv2.namedWindow(ZOOM, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(ZOOM, on_zoom)
    state["centre"] = None

    def play(f: int, g) -> None:
        a = max(0, f - round(0.7 * info.fps))
        reader.cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for i in range(a, min(info.frames, f + round(0.5 * info.fps))):
            ok, im = reader.cap.read()
            if not ok:
                break
            shown = cv2.resize(
                im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            if g:
                c = (int(g[0] * scale), int(g[1] * scale))
                cv2.circle(shown, c, 14, (0, 255, 255), 2)
            s = f"play {(i - f) / info.fps:+.2f} s" + (
                "  <- this frame" if i == f else ""
            )
            cv2.putText(shown, s, (10, 30), 0, 0.8, (0, 0, 0), 4)
            cv2.putText(shown, s, (10, 30), 0, 0.8, (255, 255, 255), 2)
            cv2.imshow(MAIN, shown)
            wait = 600 if i == f else round(2000 / info.fps)
            if cv2.waitKey(wait) & 0xFF != 255:
                break
        reader.cache.clear()

    while 0 <= k < len(todo):
        f = todo[k]
        t = f / info.fps
        im = reader.get(f)
        g = guess.get(f)
        lab = labels.get(f)
        shown = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if g:
            cv2.circle(
                shown, (int(g[0] * scale), int(g[1] * scale)), 14, (0, 255, 255), 2
            )
        if lab and lab["vis"] == "1":
            cv2.drawMarker(
                shown,
                (int(float(lab["x"]) * scale), int(float(lab["y"]) * scale)),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                24,
                2,
            )
        done = sum(1 for x in todo if x in labels)
        text = (
            f"{k + 1}/{len(todo)}  frame {f}  {int(t // 60)}:{t % 60:05.2f}  "
            f"labelled {done}  guess {'yes' if g else 'none'}"
            + (f"  label vis={lab['vis']}" if lab else "")
        )
        cv2.putText(shown, text, (10, 30), 0, 0.8, (0, 0, 0), 4)
        cv2.putText(shown, text, (10, 30), 0, 0.8, (255, 255, 255), 2)
        cv2.imshow(MAIN, shown)
        centre = state["mouse"] or g or (info.width / 2, info.height / 2)
        state["centre"] = centre
        panels = [crop(reader.get(f + d), *centre) for d in (-step, 0, step)]
        mid = panels[1]
        c = CROP * ZOOM_K
        cv2.line(mid, (c - 12, c), (c + 12, c), (0, 0, 255), 1)
        cv2.line(mid, (c, c - 12), (c, c + 12), (0, 0, 255), 1)
        cv2.imshow(ZOOM, np.hstack(panels))

        key = cv2.waitKey(30) & 0xFF
        click, state["click"] = state["click"], None
        new = None
        if click is not None:
            new = row(f, t, f"{click[0]:.1f}", f"{click[1]:.1f}", 1)
        elif key == ord(" "):
            new = row(f, t, f"{g[0]:.1f}", f"{g[1]:.1f}", 1) if g else row(f, t)
        elif key == ord("n"):
            new = row(f, t)
        elif key == ord("h"):
            new = row(f, t, vis=2)
        elif key == ord("k") and lab:
            new = lab
        elif key == ord("p"):
            play(f, g)
        elif key == ord("b"):
            k = max(0, k - 1)
        elif key in (ord("q"), 27):
            break
        if new is not None:
            labels[f] = new
            save_labels(args.out, labels)
            k += 1
    save_labels(args.out, labels)
    cv2.destroyAllWindows()
    n = sum(1 for x in todo if x in labels)
    print(f"{n}/{len(todo)} frames labelled -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
