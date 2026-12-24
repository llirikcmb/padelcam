"""`padelcam hit-candidates` and `padelcam hits-train`: the candidates
with their features and pose, the file they are kept in, and training
the hit scorer on them.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from padelcam import config
from padelcam.ball.events import Event, events, net_stops
from padelcam.ball.reject import rejector
from padelcam.ball.track import BallPoint, ball_track
from padelcam.files import Player, read_ball, read_hit_labels, read_players
from padelcam.media import audio
from padelcam.people import pose
from padelcam.play import catches
from padelcam.play.hits.featurize import FEATURES, add_pose, features
from padelcam.play.hits.model import (
    PICTURE,
    WITH_SOUND,
    Decoder,
    Model,
    matrix,
    targets,
)
from padelcam.play.hits.who import (
    UNSEEN,
    HitCandidate,
    at_ball,
    fill_edges,
    fill_holes,
    unseen,
)

# how the ball leaves the hitter (serve_flight)
FLIGHT_FROM_S = 0.3  # the reach is taken from this long after the hit ...
FLIGHT_TO_S = 1.0  # ... to this, and the rise over all of it
FLIGHT_STEP = 0.45  # the path breaks at a step over this many box heights a frame
FLIGHT_JUMP = 0.9  # or over this many at all


def candidates(
    evs: list[Event],
    track: list[BallPoint | None],
    frames: list[int],
    times: list[float],
    positions: dict[int, list[Player]],
    fps: float,
    frame_size: tuple[int, int],
) -> list[HitCandidate]:
    """Events with their hitter and features (pose features left unknown;
    see add_pose); `frame_size` is the picture's (width, height). Near
    players who stepped out of the picture at a side are put just outside
    it (fill_edges). Hidden hits are looked for with the players' short
    absences filled in too (fill_holes): the hitter is often the one hidden."""
    edged = fill_edges(positions, frames, fps, frame_size[0])
    filled = fill_holes(edged, frames, fps)
    evs = sorted(
        [*evs, *unseen(evs, track, frames, filled, fps, frame_size)], key=lambda e: e.k
    )
    out = []
    for e in evs:
        at = filled if e.kind == UNSEEN else edged
        opts = at_ball(at.get(frames[e.k], []), e.x, e.y)
        out.append(
            HitCandidate(
                e, frames[e.k], times[e.k], opts[0] if opts else None, options=opts
            )
        )
    features(out, track, frames, positions, fps)
    return out


def save(path: Path | str, header: dict, cands: list[HitCandidate]) -> None:
    """Candidates with their hitter and features, one JSON line each."""
    with open(path, "w") as f:
        f.write(json.dumps({"header": header}) + "\n")
        for c in cands:
            e, hb = c.event, c.hitter
            row = {
                "frame": c.frame,
                "t": round(c.t, 3),
                "k": e.k,
                "kind": e.kind,
                "xy": [round(e.x, 1), round(e.y, 1)],
                "hitter": None
                if hb is None
                else {
                    "name": hb.name,
                    "near": hb.near,
                    "box": [round(v) for v in hb.box],
                },
                "features": {k: round(v, 4) for k, v in c.features.items()},
            }
            f.write(json.dumps(row) + "\n")


def load(path: Path | str) -> tuple[dict, list[HitCandidate]]:
    """The candidates back from `save`."""
    header, out = {}, []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "header" in r:
                header = r["header"]
                continue
            h = r["hitter"]
            x, y = r["xy"]
            out.append(
                HitCandidate(
                    Event(r["k"], x, y, None, None, r["kind"]),
                    r["frame"],
                    r["t"],
                    None
                    if h is None
                    else Player(h["name"], tuple(h["box"]), h["near"]),
                    r["features"],
                )
            )
    return header, out


def serve_flight(c: HitCandidate, track, times) -> tuple[float, float]:
    """How the ball leaves `c`'s hitter, in heights of the hitter's box:
    its farthest point from the box centre FLIGHT_FROM_S to FLIGHT_TO_S
    after the hit, and how far it rises above the elbows (from the pose
    at the hit, else a third of the way down the box) on its unbroken
    path. `track` is the ball track, `times` its seconds. -9 for a ball
    not seen."""
    k0, t0 = c.event.k, times[c.event.k]
    hitter = c.player()
    x0, y0, x1, y1 = hitter.box
    h = y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    reach, top, (px, py, pk) = -9.0, None, (c.event.x, c.event.y, k0)
    broken = False
    for k in range(k0 + 1, len(track)):
        if times[k] > t0 + FLIGHT_TO_S:
            break
        q = track[k]
        if q is None or not q.seen:
            continue
        if times[k] > t0 + FLIGHT_FROM_S:
            reach = max(reach, float(np.hypot(q.x - cx, q.y - cy)) / h)
        jump = (
            np.hypot(q.x - px, q.y - py) > min(FLIGHT_STEP * (k - pk), FLIGHT_JUMP) * h
        )
        broken = broken or jump
        if not broken:
            top = q.y if top is None else min(top, q.y)
            px, py, pk = q.x, q.y, k
    if top is None:
        return reach, -9.0
    kp = c.pose.get(hitter.name, {}).get(0, (None,))[0]
    elbows = np.zeros((0, 3)) if kp is None else kp[[pose.L_ELBOW, pose.R_ELBOW]]
    elbows = elbows[elbows[:, 2] > 0.3]
    ref = elbows[:, 1].mean() if len(elbows) else y0 + 0.3 * h
    return reach, float(ref - top) / h


def build(
    ball: Path | str,
    court: Path | str,
    tracks: Path | str,
    positions: Path | str,
    video: Path | str,
    pose_weights: Path | str,
    sound: Path | str | None = None,
) -> tuple[dict, list[HitCandidate], dict[str, float]]:
    """What `padelcam hit-candidates` writes: a header and the candidates
    with their features, from the ball candidates, the court, the people
    tracks and the players' positions; the pose from `video`, the sound
    from `sound` if given. Also seconds spent per part."""
    t0 = time.perf_counter()
    ball_header, rows = read_ball(ball)
    fps = ball_header["fps"]
    frames = [r[0] for r in rows]
    times = [r[1] for r in rows]
    track = ball_track(
        [r[2] for r in rows], fps, rejector(fps, Path(court), Path(tracks), frames)
    )
    pos = read_players(positions)
    evs = events(track, fps)
    cands = candidates(evs, track, frames, times, pos, fps, ball_header["frame_size"])
    t1 = time.perf_counter()
    add_pose(cands, video, pose_weights, track, frames, pos, fps)
    caught = catches.find(
        evs,
        track,
        frames,
        times,
        pos,
        fps,
        ball_header["frame_size"],
        video,
        pose_weights,
    )
    t2 = time.perf_counter()
    # for `padelcam rallies`: how the ball leaves each hitter, where it
    # stops at the net and where it is caught
    for c in cands:
        if c.hitter is not None:
            reach, rise = serve_flight(c, track, times)
            c.features.update(serve_reach=reach, serve_rise=rise)
    cfg = config.load(Path(court))
    hom, lens = cfg.homography(), cfg.lens_model()
    stops = net_stops(track, times, lambda xy: hom.to_metres(lens.undistort(xy)), fps)
    header = {
        "ball": str(ball),
        "video": str(video),
        "fps": fps,
        "audio": None,
        "net_stops": [round(x, 3) for x in stops],
        "catches": [round(x, 3) for x in caught],
    }
    if sound is not None and times:
        lag = audio.tag(cands, sound, times[0], times[-1])
        if lag is not None:
            header["audio"] = {"source": str(sound), "delay_s": lag}
    took = {"path": t1 - t0, "pose": t2 - t1, "rest": time.perf_counter() - t2}
    return header, cands, took


def train(plan: list[dict]) -> tuple[dict[str, Model], list[str]]:
    """The hit models, PICTURE and WITH_SOUND, from a plan of {candidates,
    labels} windows; the second only from windows that have sound. Also a
    line of report per model."""
    sets = []
    for s in plan:
        _, cands = load(s["candidates"])
        hit_t, _ = read_hit_labels(s["labels"])
        sets.append((cands, targets(cands, hit_t)))
    names = {PICTURE: FEATURES, WITH_SOUND: FEATURES + audio.FEATURES}
    decoders = {PICTURE: Decoder(bias=-2.5), WITH_SOUND: Decoder(bias=-2.75)}
    models, report = {}, []
    for kind, feats in names.items():
        use = [(c, y) for c, y in sets if c and all(f in c[0].features for f in feats)]
        if not use:
            report.append(f"{kind}: no candidates with these features, skipped")
            continue
        X = np.vstack([matrix(c, feats) for c, _ in use])
        y = np.concatenate([y for _, y in use])
        models[kind] = Model.fit(X, y, feats, decoders[kind])
        report.append(
            f"{kind}: {len(use)} windows, {int(y.sum())} hits of {len(y)} candidates"
        )
    return models, report


def write_csv(path: Path | str, chosen: list[HitCandidate], rally_of=None) -> None:
    """The hits, one row each; with `rally_of` (id of a candidate -> rally
    number) a rally column too."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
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
                    c.player().name,
                    "near" if c.player().near else "far",
                    round(c.event.x),
                    round(c.event.y),
                ]
                + ([rally_of[id(c)]] if rally_of is not None else [])
            )
