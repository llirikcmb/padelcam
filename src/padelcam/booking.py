"""One booking's results, read back from the stage outputs: the rallies
and their hits, where the players stood, where the ball was. The report
(padelcam.report) and the videos (padelcam.reel) are made from this.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from padelcam import config, cuts, video
from padelcam.config import CourtConfig

if TYPE_CHECKING:
    from padelcam.ball.foreign import Play


@dataclass
class Rally:
    """A rally as `padelcam rallies` wrote it, with its hits."""

    number: int
    start: float
    end: float
    end_by: str
    hits: list[Hit] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Hit:
    """A shot: when, who, and where the ball was in the frame (pixels)."""

    frame: int
    t: float
    player: str
    near: bool
    xy: tuple[float, float]
    rally: int | None


@dataclass
class Placed:
    """A player in one frame: feet in court metres and the box (pixels)."""

    xy_m: tuple[float, float]
    box: tuple[int, int, int, int]


@dataclass
class Booking:
    """Everything the report and the videos need about one stretch."""

    name: str
    video: Path
    sound: Path | None  # where the sound is: the video itself or a sound file
    court: CourtConfig
    fps: float  # processed frames per second
    step: int  # every step-th frame of the video was processed
    start: float  # the processed stretch, seconds of the recording
    end: float
    rallies: list[Rally]
    hits: list[Hit]  # every hit in a rally
    positions: dict[int, dict[str, Placed]]  # video frame -> player -> where
    ball: dict[int, tuple[float, float, bool]]  # video frame -> x, y, seen
    cut_times: list[float] = field(default_factory=list)

    def frame_at(self, t: float) -> int:
        """The processed video frame nearest time t."""
        first = round(self.start * self.fps * self.step)
        k = round((t - self.start) * self.fps)
        return first + k * self.step


def _read_rallies(path: Path, hits_path: Path) -> tuple[list[Rally], list[Hit]]:
    with open(path) as f:
        rallies = [
            Rally(int(r["rally"]), float(r["start"]), float(r["end"]), r["end_by"])
            for r in csv.DictReader(f)
        ]
    by_number = {r.number: r for r in rallies}
    hits = []
    with open(hits_path) as f:
        for r in csv.DictReader(f):
            h = Hit(
                int(r["frame"]),
                float(r["t"]),
                r["player"],
                r["half"] == "near",
                (float(r["x"]), float(r["y"])),
                int(r["rally"]) if r.get("rally") else None,
            )
            hits.append(h)
            if h.rally in by_number:
                by_number[h.rally].hits.append(h)
    return rallies, hits


def _read_positions(path: Path) -> dict[int, dict[str, Placed]]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "players" not in r:
                continue
            out[r["frame"]] = {
                k: Placed(tuple(p["xy_m"]), tuple(p["box"]))
                for k, p in r["players"].items()
                if p.get("on_court", True)
            }
    return out


def _read_ball(
    path: Path, court: Path, tracks: Path, play: Play | None
) -> tuple[dict, float, str]:
    from padelcam.ball.detect import read_candidates
    from padelcam.ball.foreign import rejector
    from padelcam.ball.track import ball_track

    header, rows = read_candidates(path)
    fps = header["fps"]
    frames = [r[0] for r in rows]
    reject = rejector(header, rows, court, tracks, play)
    track = ball_track([r[2] for r in rows], fps, reject)
    ball = {f: (p.x, p.y, p.seen) for f, p in zip(frames, track) if p is not None}
    return ball, fps, header["video"]


def load(
    rallies: Path,
    hits: Path,
    positions: Path,
    ball: Path,
    court: Path,
    tracks: Path,
    cut_file: Path | None = None,
    video_path: Path | None = None,
    sound: Path | None = None,
    name: str | None = None,
    play: Play | None = None,
) -> Booking:
    """A booking from the stage outputs: `padelcam rallies` (rallies and
    hits .csv), `padelcam players --positions`, `padelcam ball`, the court
    calibration and the people tracks (to clean the ball track as the hit
    stage does; with `play`, padelcam.ball.foreign's rules too). The
    recording is the ball file's unless given."""
    rally_list, hit_list = _read_rallies(Path(rallies), Path(hits))
    ball_xy, fps, ball_video = _read_ball(Path(ball), Path(court), Path(tracks), play)
    vid = Path(video_path or ball_video)
    info = video.probe(vid)
    pos = _read_positions(Path(positions))
    frames = sorted(pos)
    start = frames[0] / info.fps if frames else 0.0
    end = (frames[-1] + 1) / info.fps if frames else 0.0
    return Booking(
        name=name or Path(rallies).stem,
        video=vid,
        sound=Path(sound) if sound else vid,
        court=config.load(Path(court)),
        fps=fps,
        step=max(1, round(info.fps / fps)),
        start=start,
        end=end,
        rallies=rally_list,
        hits=[h for h in hit_list if h.rally is not None],
        positions=pos,
        ball=ball_xy,
        cut_times=cuts.load(cut_file),
    )
