#!/usr/bin/env python3
"""Second pass over ball labels: only the frames where the labels and the
tracker disagree, or where the ball is inside a player's box.

    uv run tools/ball_review.py data/samples/match_a.mp4 data/labels/ball_eval_a.csv \\
        --ball data/ball/match_a_1500_ft.jsonl --court configs/court_match_a.json \\
        --tracks data/tracks/match_a_1500.jsonl

The ball is a ball of this court that nobody holds: in flight, bouncing
or rolling, in play or thrown between points (padelcam.ball.evaluate).
The first labelling pass did not draw that line, so these frames are
asked again. The yellow ring is the spot in question, the green cross
the labelled ball; the zoom shows the spot 0.2 and 0.1 s before, now, and
0.1 and 0.2 s after, so a ball in flight leaves the crop and a carried
one stays.

    f   a free ball (flight, bounce, rolling, a throw between points)
    c   carried: in a hand or a pocket, on a racket at rest
    s   a ball lying still on the floor
    x   not the ball of this court (another court, not a ball, nothing)
    h   the ball is hidden (behind a player, the net post): the frame is
        left out, whatever the ring shows, since nobody can check it
    click  where the ball really is (its centre), in the frame or the
        zoom's middle panel: a free ball off the ring, or the labelled
        ball (green cross) when the cross is off it. The red circle in
        the zoom is the 10 px the metric allows around the ring.

For "the ball elsewhere" the cross is always outside the circle: that is
why the frame is asked. Ring and cross on one ball: click its centre.
The ring on another free ball (two in the frame): f, or s if it lies.
The ring on nothing, the cross on the ball: x.
    p   play the second around this frame (any key stops)
    b   back one frame
    q   save and quit (every answer is saved at once anyway)

The labels file is changed in place; the first run keeps the original
next to it as <name>.orig.csv. A rerun skips frames already reviewed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ball_labeler import Reader, load_labels, save_labels

from padelcam import config, video
from padelcam.ball import detect, track
from padelcam.ball.carried import carried, holder, load_boxes
from padelcam.ball.evaluate import RADIUS_PX

MAIN = "ball review"
ZOOM = "ball review: -0.2 / -0.1 / now / +0.1 / +0.2 s"
VIEW_W = 1600
BAR = 160  # px of text above the frame
CROP = 90
ZOOM_K = 2
OFFSETS_S = (-0.2, -0.1, 0.0, 0.1, 0.2)
DETECTOR_PEAK = 0.5  # a missed-by-the-tracker candidate worth asking about

QUESTIONS = {
    "report": "tracker: a ball here, label: no ball",
    "detector": "detector: a ball here (tracker dropped it), label: no ball",
    "elsewhere": "tracker: a ball here, label: the ball elsewhere (green)",
    "in_box": "label: the ball inside a player's box",
}


def crop(im: np.ndarray, cx: float, cy: float) -> np.ndarray:
    pad = cv2.copyMakeBorder(im, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT)
    x, y = round(cx) + CROP, round(cy) + CROP
    c = pad[y - CROP : y + CROP, x - CROP : x + CROP]
    return cv2.resize(c, None, fx=ZOOM_K, fy=ZOOM_K, interpolation=cv2.INTER_NEAREST)


def disputed(labels, rows, points, boxes) -> list[tuple[int, str, tuple]]:
    """(frame, kind, spot) for every frame worth a second look."""
    out = []
    for (f, _, cands), p in zip(rows, points, strict=True):
        lab = labels.get(f)
        if lab is None or lab["vis"] not in ("0", "1"):
            continue
        if lab["vis"] == "0":
            if p is not None:
                out.append((f, "report", (p.x, p.y)))
            elif cands:
                top = max(cands, key=lambda c: c[3])
                if top[3] >= DETECTOR_PEAK:
                    out.append((f, "detector", top[:2]))
            continue
        lx, ly = float(lab["x"]), float(lab["y"])
        if p is not None and np.hypot(p.x - lx, p.y - ly) > RADIUS_PX:
            out.append((f, "elsewhere", (p.x, p.y)))
        elif holder(lx, ly, boxes.get(f, []), margin=0.0) is not None:
            out.append((f, "in_box", (lx, ly)))
    return out


def answer(orig: dict[str, str], kind: str, spot, key: str) -> dict[str, str]:
    """The label row after the answer `key` about `spot`; key "click"
    means the free ball (the labelled one, if there is one) is at spot."""
    r = dict(orig, reviewed="1")
    x, y = f"{spot[0]:.1f}", f"{spot[1]:.1f}"
    if key == "click":
        r.update(x=x, y=y, vis="1")
        return r
    if key == "h":  # hidden: nobody can tell where it is, the frame is left out
        r.update(x="", y="", vis="2", x2="", y2="", vis2="")
        return r
    vis = {"f": "1", "c": "3", "s": "4"}.get(key)
    if kind in ("report", "detector"):
        if vis is not None:
            r.update(x=x, y=y, vis=vis)
    elif kind == "elsewhere":
        if key in ("f", "s"):  # the ring is on a second ball
            r.update(x2=x, y2=y, vis2=vis)
    elif kind == "in_box":
        if key == "x":
            r.update(x="", y="", vis="0")
        elif vis is not None:
            r.update(vis=vis)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("labels", type=Path, help="ball_labeler .csv, changed in place")
    ap.add_argument("--ball", type=Path, required=True, help="`padelcam ball` output")
    ap.add_argument(
        "--tracks", type=Path, required=True, help="`padelcam track` output"
    )
    ap.add_argument("--court", type=Path, help="court_<match>.json: 3D flight filter")
    ap.add_argument("--list", action="store_true", help="count the frames and stop")
    args = ap.parse_args()

    backup = args.labels.with_suffix(".orig.csv")
    if not backup.exists():
        shutil.copy(args.labels, backup)
    labels = load_labels(args.labels)
    orig = load_labels(backup)
    info = video.probe(args.video)
    header, rows = detect.read_candidates(args.ball)
    fps = header["fps"]
    frames = [r[0] for r in rows]
    boxes = load_boxes(args.tracks)
    tests = [lambda t: carried(t, frames, boxes) is True]
    if args.court:
        from padelcam.ball import flight
        from padelcam.camera import Camera

        cam = Camera.from_court(config.load(args.court))
        tests.append(lambda t: flight.outside(cam, t, fps) is True)
    print("tracking ...", flush=True)
    points = track.ball_track(
        [r[2] for r in rows], fps, lambda t: any(test(t) for test in tests)
    )
    todo = disputed(orig, rows, points, boxes)
    print(
        f"{len(todo)} frames: "
        + ", ".join(f"{k} {sum(1 for d in todo if d[1] == k)}" for k in QUESTIONS)
    )
    if args.list:
        return 0
    k = next(
        (i for i, d in enumerate(todo) if labels[d[0]]["reviewed"] != "1"), len(todo)
    )

    reader = Reader(args.video)
    scale = VIEW_W / info.width
    cv2.namedWindow(MAIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN, VIEW_W, BAR + int(VIEW_W * info.height / info.width))
    cv2.namedWindow(ZOOM, cv2.WINDOW_AUTOSIZE)
    state = {"click": None, "spot": None}
    side = 2 * CROP * ZOOM_K
    mid = OFFSETS_S.index(0.0)

    def on_main(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and y >= BAR:
            state["click"] = (x / scale, (y - BAR) / scale)

    def on_zoom(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and mid * side <= x < (mid + 1) * side:
            cx, cy = state["spot"]
            state["click"] = (
                round(cx) + (x - mid * side) / ZOOM_K - CROP,
                round(cy) + y / ZOOM_K - CROP,
            )

    cv2.setMouseCallback(MAIN, on_main)
    cv2.setMouseCallback(ZOOM, on_zoom)

    def draw(im, f, spot, lab):
        shown = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for _, x1, y1, x2, y2 in boxes.get(f, []):
            p1 = (int(x1 * scale), int(y1 * scale))
            cv2.rectangle(shown, p1, (int(x2 * scale), int(y2 * scale)), (160,) * 3, 1)
        if lab["vis"] == "1":
            c = (int(float(lab["x"]) * scale), int(float(lab["y"]) * scale))
            cv2.drawMarker(shown, c, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        c = (int(spot[0] * scale), int(spot[1] * scale))
        cv2.circle(shown, c, 14, (0, 255, 255), 2)
        return cv2.copyMakeBorder(shown, BAR, 0, 0, 0, cv2.BORDER_CONSTANT)

    def text(im, lines):
        for j, s in enumerate(lines):
            y = 30 + 30 * j
            cv2.putText(im, s, (10, y), 0, 0.8, (0, 0, 0), 4)
            cv2.putText(im, s, (10, y), 0, 0.8, (255, 255, 255), 2)

    def play(f, spot, lab):
        a = max(0, f - round(0.7 * info.fps))
        reader.cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for i in range(a, f + round(0.5 * info.fps)):
            ok, im = reader.cap.read()
            if not ok:
                break
            shown = draw(im, i, spot, lab)
            text(shown, [f"play {(i - f) / info.fps:+.2f} s"])
            cv2.imshow(MAIN, shown)
            if cv2.waitKey(round(2000 / info.fps)) & 0xFF != 255:
                break

    while 0 <= k < len(todo):
        f, kind, spot = todo[k]
        t = f / info.fps
        lab = orig[f]
        shown = draw(reader.get(f), f, spot, lab)
        done = sum(1 for d in todo if labels[d[0]]["reviewed"] == "1")
        now = labels[f]
        text(
            shown,
            [
                f"{k + 1}/{len(todo)}  frame {f}  {int(t // 60)}:{t % 60:05.2f}"
                f"  reviewed {done}"
                + (
                    f"  (answered: vis {now['vis']} {now['vis2']})"
                    if now["reviewed"]
                    else ""
                ),
                QUESTIONS[kind],
                "the yellow ring:  f free  c carried  s still  x not ours  h ball hidden",
                "click = the ball's centre is here (a ball off the ring, or the green cross off the ball)",
                "p play  b back  q quit",
            ],
        )
        cv2.imshow(MAIN, shown)
        panels = [crop(reader.get(f + round(o * info.fps)), *spot) for o in OFFSETS_S]
        c = CROP * ZOOM_K
        for j, pnl in enumerate(panels):
            col = (0, 0, 255) if OFFSETS_S[j] == 0 else (0, 128, 255)
            cv2.circle(pnl, (c, c), round(RADIUS_PX * ZOOM_K), col, 1)
        cv2.imshow(ZOOM, np.hstack(panels))

        state["spot"], state["click"] = spot, None
        code = 255
        while code == 255 and state["click"] is None:
            code = cv2.waitKey(30) & 0xFF
        key = chr(code)
        if state["click"] is not None:
            # the free ball is where it was clicked
            labels[f] = answer(lab, kind, state["click"], "click")
            save_labels(args.labels, labels)
            k += 1
        elif key in "fcsxh":
            labels[f] = answer(lab, kind, spot, key)
            save_labels(args.labels, labels)
            k += 1
        elif key == "p":
            play(f, spot, lab)
            reader.cache.clear()
        elif key == "b":
            k = max(0, k - 1)
        elif key in ("q", "\x1b"):
            break
    save_labels(args.labels, labels)
    cv2.destroyAllWindows()
    done = sum(1 for d in todo if labels[d[0]]["reviewed"] == "1")
    print(f"{done}/{len(todo)} frames reviewed -> {args.labels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
