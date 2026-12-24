"""The files the stages pass on, written and read in one place.

Every stage writes its result to a file under data/<stage>/ and later
stages read it back; the format of each file lives here, so a reader
never has its own idea of it. The JSON lines files hold one line per
processed frame; those of tracks and ball candidates open with a header
line (`{"header": {...}}`).

- tracks (`padelcam track`): people's boxes per frame, and a sidecar
  `<tracks>.app.npz` with what each confident box looks like.
- ball candidates (`padelcam ball`): every blob of the ball detector's
  heatmap per frame, with its contrast (padelcam.ball.contrast).
- positions (`padelcam players --positions`): the four players per
  frame, their track, feet in court metres and box.
- hit labels (tools/hit_labeler.py): hand-labelled hits and rally ends.

Nothing here needs torch or a GPU, so any stage or tool reads these
files cheaply.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from padelcam.geometry.court import NET_Y
from padelcam.people import appearance
from padelcam.people.detect.base import Track


def _header_line(header: dict) -> str:
    return json.dumps({"header": header}) + "\n"


# --- tracks


def tracks_sidecar(path: Path | str) -> Path:
    """The appearance descriptor file that goes with a tracks file."""
    return Path(str(path).removesuffix(".jsonl") + ".app.npz")


def write_tracks(
    path: Path | str, rows: Iterable[tuple[int, float, list[Track]]], header: dict
) -> None:
    """Write the tracks file (one JSON line per frame after a header) and, if tracks
    carry descriptors, its sidecar."""
    frames, ids, descs = [], [], []
    with open(path, "w") as f:
        f.write(_header_line(header))
        for index, t_s, tracks in rows:
            f.write(
                json.dumps(
                    {
                        "frame": index,
                        "t": round(t_s, 3),
                        "tracks": [
                            [t.id, *t.xyxy, round(t.conf, 3), t.label] for t in tracks
                        ],
                    }
                )
                + "\n"
            )
            for t in tracks:
                if t.desc is not None:
                    frames.append(index)
                    ids.append(t.id)
                    descs.append(np.round(t.desc * 255).astype(np.uint8))
    if descs:
        np.savez_compressed(
            tracks_sidecar(path),
            frame=np.array(frames, np.int32),
            track=np.array(ids, np.int32),
            desc=np.stack(descs),
        )


def read_tracks(path: Path | str) -> tuple[dict, list[tuple[int, float, list[Track]]]]:
    """The tracks file back: its header and (frame, t, tracks) per frame, with
    descriptors from the sidecar if there is one."""
    descs: dict[tuple[int, int], np.ndarray] = {}
    side = tracks_sidecar(path)
    if side.exists():
        z = np.load(side)
        for fi, ti, d in zip(z["frame"], z["track"], z["desc"]):
            descs[(int(fi), int(ti))] = d
    with open(path) as f:
        header = json.loads(f.readline())["header"]
        rows = []
        for line in f:
            r = json.loads(line)
            tracks = []
            for tid, x1, y1, x2, y2, conf, label in r["tracks"]:
                d = descs.get((r["frame"], tid))
                tracks.append(
                    Track(
                        tid,
                        label,
                        conf,
                        (x1, y1, x2, y2),
                        None if d is None else appearance.decode(d.tolist()),
                    )
                )
            rows.append((r["frame"], r["t"], tracks))
    return header, rows


Box = tuple[int, float, float, float, float]  # track id, x1, y1, x2, y2


def read_boxes(path: Path | str) -> dict[int, list[Box]]:
    """The tracks file as video frame -> people's boxes only (no
    descriptors, no other classes): what the ball's rules need."""
    out: dict[int, list[Box]] = {}
    with open(path) as f:
        next(f)  # header
        for line in f:
            r = json.loads(line)
            out[r["frame"]] = [
                (int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]))
                for b in r["tracks"]
                if b[6] == "person"
            ]
    return out


# --- ball candidates


def ball_header_line(header: dict) -> str:
    """The first line of a ball candidates file."""
    return _header_line(header)


def ball_line(
    frame: int, t_s: float, cands: Iterable[tuple[float, float, float, float, float]]
) -> str:
    """One frame of a ball candidates file: (x, y, score, peak, contrast)
    of each candidate, contrast NaN where unknown."""
    row = [
        [
            round(x, 1),
            round(y, 1),
            round(score, 2),
            round(peak, 3),
            None if math.isnan(contrast) else round(contrast),
        ]
        for x, y, score, peak, contrast in cands
    ]
    return json.dumps({"frame": frame, "t": round(t_s, 3), "c": row}) + "\n"


def read_ball_header(path: Path | str) -> dict:
    """The header of a ball candidates file (video, fps, weights, ...)."""
    with open(path) as f:
        return json.loads(f.readline())["header"]


def read_ball(path: Path | str) -> tuple[dict, list[tuple[int, float, list[tuple]]]]:
    """A ball candidates file: header and (frame, t, [(x, y, score, peak,
    contrast)]) per processed frame; contrast (None where unknown) is
    missing in files written before it was added."""
    with open(path) as f:
        header = json.loads(f.readline())["header"]
        rows = []
        for line in f:
            r = json.loads(line)
            rows.append((r["frame"], r["t"], [tuple(c) for c in r["c"]]))
    return header, rows


# --- positions


@dataclass
class Position:
    """One player in one frame of the positions file."""

    track: int
    xy_m: tuple[float, float]  # feet, court metres
    box: tuple[float, float, float, float]  # pixels
    # why the feet were extrapolated (padelcam.people.players), or None
    hidden: str | None
    on_court: bool


def write_positions(
    path: Path | str, rows: Iterable[tuple[int, float, dict[str, Position]]]
) -> None:
    """The positions file: per frame, each player (P1-P4) by label."""
    with open(path, "w") as f:
        for index, t_s, players in rows:
            out = {
                k: {
                    "track": p.track,
                    "xy_m": [round(v, 2) for v in p.xy_m],
                    "box": p.box,
                    "hidden": p.hidden,
                    "on_court": p.on_court,
                }
                for k, p in players.items()
            }
            f.write(json.dumps({"frame": index, "t": t_s, "players": out}) + "\n")


def read_positions(path: Path | str) -> list[tuple[int, float, dict[str, Position]]]:
    """The positions file back: (frame, t, label -> Position) per frame."""
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "players" not in r:
                continue
            out.append(
                (
                    r["frame"],
                    r["t"],
                    {
                        k: Position(
                            p["track"],
                            tuple(p["xy_m"]),
                            tuple(p["box"]),
                            p.get("hidden"),
                            p.get("on_court", True),
                        )
                        for k, p in r["players"].items()
                    },
                )
            )
    return out


@dataclass
class Player:
    """A player as the hit stage and the ball's rules know them: name, box
    and where they stand."""

    name: str
    box: tuple[float, float, float, float]
    near: bool  # on the camera's half
    xy: tuple[float, float] = (0.0, 0.0)  # court metres
    off: bool = False  # out of the picture at a side (play.hits.fill_edges)


def read_players(path: Path | str) -> dict[int, list[Player]]:
    """The positions file as video frame -> players, on the court or not."""
    return {
        frame: [
            Player(name, p.box, p.xy_m[1] > NET_Y, p.xy_m)
            for name, p in players.items()
        ]
        for frame, _, players in read_positions(path)
    }


# --- hit labels

LABEL_HIT = "hit"  # tools/hit_labeler.py's kind of a hit; any other ends a rally


def read_hit_labels(
    path: Path | str,
) -> tuple[list[float], list[tuple[float, float, bool]]]:
    """tools/hit_labeler.py output: the hit times, and (first hit, end,
    closed) of each rally; one the labels leave open ends a second after
    its last hit."""
    hits_t: list[float] = []
    spans: list[tuple[float, float, bool]] = []
    first: float | None = None
    last = 0.0  # the latest hit, read only once there is a first
    with open(path) as f:
        for r in csv.DictReader(f):
            t = float(r["t"])
            if r["kind"] == LABEL_HIT:
                hits_t.append(t)
                first = t if first is None else first
                last = t
            elif first is not None:
                spans.append((first, t, True))
                first = None
    if first is not None:
        spans.append((first, last + 1.0, False))
    return sorted(hits_t), spans
