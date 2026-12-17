#!/usr/bin/env python3
"""Hand labels for hits and rally ends: the frame where the racket meets
the ball, and the moment each point is over.

    uv run tools/hit_labeler.py data/samples/match_a.mp4 data/labels/hits_a.csv \\
        --start 1500 --duration 300 --ball data/ball/match_a_1500_ct.jsonl

The window is 1280 px wide (--width to change) and can be resized by
dragging its edge. The video plays slowly; pause near a hit, step to the frame of contact
and mark it. A thin bar at the bottom shows the window with every mark
(green: hit, red: rally end) and where you are. The yellow ring is the
ball tracker's guess (from --ball), only a help for the eye.

What to mark, for the ball of THIS court:

    hit   every touch of the ball with a racket during play: serves (also
          faults), returns, volleys, smashes, a ball scooped off the glass.
          Not: bounces on the floor or glass, a ball hitting a body, balls
          patted or thrown to the other pair between points.
    end   the moment the point is over: the second bounce, the ball into
          the net or out of the court, a fault that ends the serve. One per
          rally (a first-serve fault is a rally of its own: hit, end).

Keys:

    space       play / pause
    , and .     one frame back / forward (pauses); also the arrows <- ->
    j and l     one second back / forward
    [ and ]     to 1 s before the previous / next rally (its first hit
                after a rally end), paused
    h           hit at this frame
    e           rally end at this frame
    x           delete the mark nearest to this frame (within 0.5 s)
    - and +     slower / faster (0.25, 0.5, 1x)
    q / Esc     quit (every mark is saved at once anyway)

The keys work on a Russian layout too (б ю о д р у ч й х ъ).

The CSV (kind, frame, t) holds the marks in time order; a rerun on the
same file starts 3 s before the last mark.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padelcam import config, video
from padelcam.ball import detect, track

WIN = "hit labeler"
VIEW_W = 1280  # fits a 1920 x 1080 screen with the bar and title
BAR_H = 26
SPEEDS = (0.25, 0.5, 1.0)
COLOURS = {"hit": (0, 220, 0), "end": (0, 0, 255)}
KEEP = 300  # frames kept for stepping back
# arrow keys as waitKeyEx gives them under Qt, GTK and Windows
LEFT = {0x1000012, 65361, 2424832}
RIGHT = {0x1000014, 65363, 2555904}
# the same keys on a Russian layout (ЙЦУКЕН)
RU = dict(zip("рРуУчЧоОдДйЙбБюЮхХъЪ", "hheexxjjllqq,,..[[]]"))


def key_of(code: int) -> str:
    """The key pressed, as the character it has on an English layout;
    "" for none, "left" / "right" for the arrows."""
    if code == -1:
        return ""
    if code in LEFT:
        return "left"
    if code in RIGHT:
        return "right"
    if code == 27:
        return "esc"
    try:
        ch = chr(code)
    except ValueError:
        return "?"
    return RU.get(ch, ch.lower() if ch.isalpha() else ch)


def load(path: Path) -> list[tuple[str, int, float]]:
    if not path.exists():
        return []
    with open(path) as f:
        return [(r["kind"], int(r["frame"]), float(r["t"])) for r in csv.DictReader(f)]


def save(path: Path, marks: list[tuple[str, int, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "frame", "t"])
        for kind, fr, t in sorted(marks, key=lambda m: m[1]):
            w.writerow([kind, fr, f"{t:.3f}"])
    tmp.replace(path)


class Player:
    """Processed frames k = 0, 1, ... of the window, read in order and
    kept for a while so that stepping back is instant."""

    def __init__(self, path: Path, first: int, step: int, scale: float) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.first, self.step, self.scale = first, step, scale
        self.next = None  # k the capture will deliver next
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def frame(self, k: int) -> int:
        return self.first + k * self.step

    def get(self, k: int) -> np.ndarray:
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        if self.next != k:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame(k))
        im = None
        for _ in range(self.step):
            ok, raw = self.cap.read()
            if im is None:
                im = raw if ok else None
        self.next = k + 1
        if im is None:
            im = np.zeros((1080, 1920, 3), np.uint8)
        im = cv2.resize(im, None, fx=self.scale, fy=self.scale)
        self.cache[k] = im
        while len(self.cache) > KEEP:
            self.cache.popitem(last=False)
        return im


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path, help="CSV of marks, created or resumed")
    ap.add_argument("--start", type=float, required=True, help="window start, s")
    ap.add_argument("--duration", type=float, required=True, help="window length, s")
    ap.add_argument("--ball", type=Path, help="`padelcam ball` output, drawn as a ring")
    ap.add_argument("--settings", type=Path, default=None)
    ap.add_argument("--at", type=float, help="open at this second, not where you left")
    ap.add_argument(
        "--width", type=int, default=VIEW_W, help="window width, px (drag to resize)"
    )
    args = ap.parse_args()

    info = video.probe(args.video)
    settings = config.load_settings(args.settings)
    step = max(1, round(info.fps / settings.processing_fps))
    fps = info.fps / step
    first = round(args.start * info.fps)
    n = int(args.duration * fps)
    scale = args.width / info.width
    player = Player(args.video, first, step, scale)

    guess: dict[int, tuple[float, float]] = {}
    if args.ball:
        _, rows = detect.read_candidates(args.ball)
        pts = track.ball_track([r[2] for r in rows], fps)
        guess = {r[0]: (p.x, p.y) for r, p in zip(rows, pts, strict=True) if p}

    marks = load(args.out)
    k = 0
    if marks:
        k = max(0, min(n - 1, (marks[-1][1] - first) // step - round(3 * fps)))
    if args.at is not None:
        k = max(0, min(n - 1, round((args.at - args.start) * fps)))

    def rally_starts() -> list[int]:
        """k of each rally's first hit: the first hit after an end."""
        out, open_ = [], False
        for kind, mf, _ in marks:
            if kind == "hit" and not open_:
                out.append((mf - first) // step)
                open_ = True
            elif kind == "end":
                open_ = False
        return out

    playing, speed = False, 1
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WIN, args.width, round(info.height * scale) + BAR_H)

    def draw(k: int) -> np.ndarray:
        im = player.get(k).copy()
        fr = player.frame(k)
        if fr in guess:
            x, y = guess[fr]
            cv2.circle(im, (round(x * scale), round(y * scale)), 14, (0, 255, 255), 1)
        here = [m for m in marks if abs(m[1] - fr) <= step // 2]
        t = fr / info.fps
        text = (
            f"{int(t // 60)}:{t % 60:05.2f}  frame {fr}  "
            f"{'play' if playing else 'pause'} {SPEEDS[speed]}x  "
            f"hits {sum(m[0] == 'hit' for m in marks)}  "
            f"ends {sum(m[0] == 'end' for m in marks)}"
        )
        if here:
            text += "   << " + " + ".join(m[0].upper() for m in here) + " >>"
        cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(im, text, (8, 21), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        bar = np.full((BAR_H, im.shape[1], 3), 40, np.uint8)
        w = im.shape[1]
        for kind, mf, _ in marks:
            x = round((mf - first) / step / max(n - 1, 1) * (w - 1))
            cv2.line(bar, (x, 2), (x, BAR_H - 3), COLOURS[kind], 1)
        x = round(k / max(n - 1, 1) * (w - 1))
        cv2.line(bar, (x, 0), (x, BAR_H), (255, 255, 255), 2)
        # nearby marks, zoomed: +-3 s around the cursor
        span = 3 * fps
        for kind, mf, _ in marks:
            d = (mf - first) / step - k
            if abs(d) <= span:
                cx = round(w / 2 + d / span * (w / 2 - 10))
                cv2.circle(bar, (cx, BAR_H // 2), 4, COLOURS[kind], -1)
        return np.vstack([im, bar])

    def mark(kind: str) -> None:
        fr = player.frame(k)
        marks[:] = [m for m in marks if not (m[0] == kind and m[1] == fr)]
        marks.append((kind, fr, fr / info.fps))
        marks.sort(key=lambda m: m[1])
        save(args.out, marks)

    last_show = time.perf_counter()
    while True:
        cv2.imshow(WIN, draw(k))
        if playing:
            wait = 1.0 / (fps * SPEEDS[speed]) - (time.perf_counter() - last_show)
            key = key_of(cv2.waitKeyEx(max(1, round(wait * 1000))))
        else:
            key = key_of(cv2.waitKeyEx(0))
        last_show = time.perf_counter()
        if key in ("q", "esc"):
            break
        if key == " ":
            playing = not playing
        elif key in (",", "<", "left"):
            playing, k = False, max(0, k - 1)
        elif key in (".", ">", "right"):
            playing, k = False, min(n - 1, k + 1)
        elif key == "j":
            k = max(0, k - round(fps))
        elif key == "]":
            later = [r for r in rally_starts() if r - round(fps) > k]
            if later:
                playing, k = False, max(0, later[0] - round(fps))
        elif key == "[":
            before = [r for r in rally_starts() if r - round(fps) < k]
            if before:
                playing, k = False, max(0, before[-1] - round(fps))
        elif key == "l":
            k = min(n - 1, k + round(fps))
        elif key == "h":
            mark("hit")
        elif key == "e":
            mark("end")
        elif key == "x":
            fr = player.frame(k)
            near = [m for m in marks if abs(m[1] - fr) <= 0.5 * info.fps]
            if near:
                marks.remove(min(near, key=lambda m: abs(m[1] - fr)))
                save(args.out, marks)
        elif key in ("-", "_"):
            speed = max(0, speed - 1)
        elif key in ("+", "="):
            speed = min(len(SPEEDS) - 1, speed + 1)
        elif playing and key == "":
            if k >= n - 1:
                playing = False
            else:
                k += 1
    cv2.destroyAllWindows()
    save(args.out, marks)
    print(
        f"{sum(m[0] == 'hit' for m in marks)} hits, "
        f"{sum(m[0] == 'end' for m in marks)} rally ends -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
