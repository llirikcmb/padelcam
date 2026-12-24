"""Balls caught in the hand: a sign the point is over.

After a point the players catch the ball or pick it up and hold it: the
ball's track ends at a player's hands and the ball does not fly off
again. In play a track also ends at a player for other reasons: a ball
bouncing low at the player's feet, a ball flying past the elbow out of
the picture, a yellow shoe or a swinging racket taken for the ball for
a moment. So a track end at hand height is only a candidate; it is
taken when the ball was followed for a while before (not a "ball" that
appeared at the player out of nowhere) and the player's pose has a
wrist at the ball. Candidates are few (about ten in five minutes of
play), so the pose costs next to nothing.
"""

from __future__ import annotations

import math
from pathlib import Path

from padelcam.ball.events import END, Event
from padelcam.ball.track import BallPoint
from padelcam.ball.track import at as ball_at
from padelcam.media.video import frames_at
from padelcam.people.pose import WRISTS, crop

AT_BOX = 0.1  # box heights from the player's box the track may end
HAND_TOP, HAND_LOW = 0.15, 0.75  # where hands hold a ball, box heights from the top
GONE_S = 1.5  # the ball does not come back flying off within this long
AWAY_H = 0.14  # frame heights it would fly from where it was caught
RUN_S = 0.3  # the ball was followed at least this long before it was caught
RUN_GAP_S = 0.2  # gaps in the track up to this long do not break that
WRIST = 0.2  # box heights from a wrist to the ball
KEY_CONF = 0.3  # a key point seen at least this sure


def candidates(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    positions: dict,
    fps: float,
    frame_size: tuple[int, int],
) -> list[tuple[Event, object]]:
    """Track ends that may be a catch, with the player at them: the track
    ends within AT_BOX of a player's box at hand height, was followed for
    RUN_S before, and the ball does not fly off in the GONE_S after."""
    seen = [k for k, b in enumerate(track) if b is not None and b.seen]
    where = {k: i for i, k in enumerate(seen)}
    gap, gone = round(RUN_GAP_S * fps), round(GONE_S * fps)
    out = []
    for e in evs:
        if e.kind != END or e.k not in where:
            continue
        at = []
        for p in positions.get(frames[e.k], []):
            x1, y1, x2, y2 = p.box
            h = y2 - y1
            d = math.hypot(max(x1 - e.x, 0.0, e.x - x2), max(y1 - e.y, 0.0, e.y - y2))
            if h > 0 and d <= AT_BOX * h and HAND_TOP <= (e.y - y1) / h <= HAND_LOW:
                at.append((d / h, p))
        if not at:
            continue
        i = j = where[e.k]
        while j > 0 and seen[j] - seen[j - 1] <= gap:
            j -= 1
        if (seen[i] - seen[j]) / fps < RUN_S:
            continue
        later = [track[k] for k in seen[i + 1 :] if k <= e.k + gone]
        if later:
            first = seen[i + 1]
            flight = [
                ball_at(track, k) for k in seen[i + 1 :] if k < first + round(fps)
            ]
            if (
                max(math.hypot(b.x - e.x, b.y - e.y) for b in flight)
                > AWAY_H * frame_size[1]
            ):
                continue
        out.append((e, min(at, key=lambda a: a[0])[1]))
    return out


def find(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    times: list[float],
    positions: dict,
    fps: float,
    frame_size: tuple[int, int],
    video: Path | str,
    model_path: Path | str,
) -> list[float]:
    """Times the ball is caught: the candidates whose player has a wrist
    within WRIST of the ball in the pose at that frame."""
    from ultralytics import YOLO

    cands = candidates(evs, track, frames, positions, fps, frame_size)
    if not cands:
        return []
    model = YOLO(str(model_path))
    by_frame: dict[int, list] = {}
    for e, p in cands:
        by_frame.setdefault(frames[e.k], []).append((e, p))
    out = []
    for frame, im in frames_at(video, sorted(by_frame)):
        for e, p in by_frame[frame]:
            kp = crop(model, im, p.box)
            if kp is None:
                continue
            h = p.box[3] - p.box[1]
            near = [
                math.hypot(kp[w, 0] - e.x, kp[w, 1] - e.y) / h
                for w in WRISTS
                if kp[w, 2] >= KEY_CONF
            ]
            if near and min(near) <= WRIST:
                out.append(float(times[e.k]))
    return sorted(out)
