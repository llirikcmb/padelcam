"""The videos of a recording: the condensed match (every rally back to back,
the dead time between points cut out) and the highlights (the rallies
with the most shots, each after a title card, with everything the
program found drawn over them).

Video is decoded at the processing rate, drawn on at 1280 x 720 and piped
to ffmpeg (H.264); the sound is cut to the same pieces in numpy and muxed
in afterwards, so picture and sound stay in step whatever is skipped.

Highlights take two options. Epic mode (padelcam.output.epic) adds an
announcer. The data view draws everything on a picture of the court
rendered from the calibration (padelcam.output.scene) instead of the recording,
with the players as their pose skeletons: no pixel of the footage is in
it.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from padelcam.media import video
from padelcam.output import epic, overlay, scene
from padelcam.output.overlay import OUT_H, OUT_W
from padelcam.output.recording import Rally, Recording
from padelcam.people import pose

log = logging.getLogger(__name__)

RATE = 44100  # sound samples per second
LEAD_S = 1.0  # a rally is shown from this long before its first shot
TAIL_S = 1.0  # to this long after its end
TITLE_S = 1.6  # a title card lasts this long
TOP = 5  # rallies in the highlights


def read_sound(path: str, start_s: float, duration_s: float | None, rate: int = RATE):
    """Mono samples (float32) of `path` from start_s, or None if it has no
    sound."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed for the videos")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-i", path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, check=False)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, np.float32).copy()


class Writer:
    """Frames in (BGR, 1280 x 720), an H.264 file out; then the sound."""

    def __init__(self, path: Path, fps: float) -> None:
        self.path = Path(path)
        self.fps = fps
        self.frames = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = Path(tempfile.mkstemp(suffix=".mp4", dir=self.path.parent)[1])
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{OUT_W}x{OUT_H}",
            "-r",
            f"{fps}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            str(self._tmp),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if self._proc.stdin is None:  # never, with stdin=PIPE
            raise RuntimeError("no pipe to ffmpeg")
        self._stdin = self._proc.stdin

    def write(self, img: np.ndarray) -> None:
        self._stdin.write(np.ascontiguousarray(img).tobytes())
        self.frames += 1

    def close(self, sound: np.ndarray | None) -> None:
        """Finish the picture and mux `sound` (mono at RATE) under it."""
        self._stdin.close()
        if self._proc.wait() != 0:
            raise RuntimeError("ffmpeg failed writing the video")
        if sound is None:
            self._tmp.replace(self.path)
            return
        n = round(self.frames / self.fps * RATE)
        sound = np.pad(sound[:n], (0, max(0, n - len(sound))))
        wav = self._tmp.with_suffix(".wav")
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes((np.clip(sound, -1, 1) * 32767).astype(np.int16).tobytes())
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(self._tmp),
                "-i",
                str(wav),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(self.path),
            ],
            check=True,
        )
        self._tmp.unlink()
        wav.unlink()


@dataclass
class Clip:
    """A stretch of the recording to show, and the rally it is (if any)."""

    start: float
    end: float
    rally: Rally | None = None


class Painter:
    """Draws one output frame of a recording: the footage (or the rendered
    court for the data view) and what was found over it."""

    def __init__(
        self, b: Recording, data_view: bool = False, pose_weights=None
    ) -> None:
        self.b = b
        self.view = overlay.View.of(b.court)
        self.data_view = data_view
        self.background = scene.render(b.court, (OUT_W, OUT_H)) if data_view else None
        self._pose = None
        if data_view:
            from ultralytics import YOLO

            self._pose = YOLO(str(pose_weights))

    def base(self, image: np.ndarray) -> np.ndarray:
        """The picture to draw on: the frame at 720p, or the rendered court."""
        if self.background is not None:  # the data view
            return self.background.copy()
        return cv2.resize(image, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    def players(self, img, image, frame: int, t: float, rally: Rally | None) -> None:
        """Rings at the players' feet and their tags; skeletons in the data
        view. The player who just hit gets a bigger tag."""
        placed = self.b.positions.get(frame, {})
        recent = None
        if rally is not None:
            done = [h for h in rally.hits if 0 <= t - h.t < overlay.FLASH_S]
            recent = done[-1].player if done else None
        for name, p in sorted(placed.items(), key=lambda kv: kv[1].box[3]):
            colour = overlay.PLAYER.get(name, overlay.WHITE)
            overlay.foot_ring(img, self.view, p.xy_m, colour)
            if self._pose is not None:
                kp = pose.crop(self._pose, image, p.box)
                if kp is not None:
                    overlay.skeleton(img, kp, self.view.scale, colour)
            overlay.player_tag(
                img, name, p.box, self.view.scale, 1.0 if name == recent else 0.0
            )

    def ball(self, img, frame: int) -> None:
        """The ball's trail up to this frame."""
        n = max(2, round(overlay.TRAIL_S * self.b.fps))
        pts = [self.b.ball.get(frame - k * self.b.step) for k in range(n, -1, -1)]
        # only the run up to now without a hole in it
        run: list[tuple[float, float, bool]] = []
        for p in pts:
            run = [] if p is None else run + [p]
        overlay.ball_trail(img, run, self.view.scale)

    def frame(
        self,
        image,
        frame: int,
        t: float,
        rally: Rally | None,
        calls: list[epic.Call] | None = None,
        minimap: bool = True,
    ) -> np.ndarray:
        """One finished output frame."""
        img = self.base(image)
        self.players(img, image, frame, t, rally)
        self.ball(img, frame)
        if rally is not None:
            done = [h for h in rally.hits if h.t <= t + 1e-6]
            for h in done:
                overlay.shot_flash(
                    img,
                    h.xy,
                    self.view.scale,
                    t - h.t,
                    overlay.PLAYER.get(h.player, overlay.WHITE),
                )
            back = epic.returns(len(done))
            since = t - done[-1].t if back else 9.0
            overlay.counter(img, rally.number, back, since)
            if minimap:
                placed = self.b.positions.get(frame, {})
                shots = [
                    (h.player, xy) for h in done if (xy := self._where(h)) is not None
                ]
                overlay.minimap(img, {k: p.xy_m for k, p in placed.items()}, shots)
        if calls:
            epic.draw(img, calls, t)
        return img

    def _where(self, h) -> tuple[float, float] | None:
        p = self.b.positions.get(h.frame, {}).get(h.player)
        return None if p is None else p.xy_m


def _frames(b: Recording, start: float, end: float):
    return video.frames(b.video, step=b.step, start_s=start, end_s=end)


def _sound(b: Recording, start: float, end: float) -> np.ndarray:
    s = None if b.sound is None else read_sound(str(b.sound), start, end - start)
    n = round((end - start) * RATE)
    return (
        np.zeros(n, np.float32) if s is None else np.pad(s[:n], (0, max(0, n - len(s))))
    )


def clips(b: Recording) -> list[Clip]:
    """Every rally from LEAD_S before its first shot to TAIL_S after its
    end, within the processed stretch; overlapping ones joined."""
    out: list[Clip] = []
    for r in b.rallies:
        start, end = max(b.start, r.start - LEAD_S), min(b.end, r.end + TAIL_S)
        if out and start <= out[-1].end:
            out[-1].end = max(out[-1].end, end)
            continue
        out.append(Clip(start, end, r))
    return out


def condensed(b: Recording, path: Path) -> float:
    """The recording without the dead time: every rally back to back, with
    the rally number and its shots so far in the corner. Its length (s)."""
    painter = Painter(b)
    w = Writer(path, b.fps)
    sound = []
    for c in clips(b):
        n0 = w.frames
        for fr in _frames(b, c.start, c.end):
            rally = next(
                (r for r in b.rallies if r.start - LEAD_S <= fr.t_s <= r.end + TAIL_S),
                c.rally,
            )
            w.write(painter.frame(fr.image, fr.index, fr.t_s, rally, minimap=False))
        sound.append(_sound(b, c.start, c.start + (w.frames - n0) / b.fps))
    w.close(np.concatenate(sound) if sound else None)
    return w.frames / b.fps


def best(b: Recording, n: int = TOP) -> list[Rally]:
    """The n rallies with the most shots (the longer first on a tie), in
    the order they were played."""
    top = sorted(b.rallies, key=lambda r: (-len(r.hits), -r.duration))[:n]
    return sorted(top, key=lambda r: r.start)


def _clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m}:{s:02d}"


def highlights(
    b: Recording,
    path: Path,
    n: int = TOP,
    epic_mode: bool = False,
    data_view: bool = False,
    pose_weights=None,
    rallies: list[Rally] | None = None,
) -> float:
    """The n best rallies (`best`), each after a title card, with the
    players, the ball, the shots, the counter and the minimap drawn on;
    with `epic_mode` the announcer too, with `data_view` on the rendered
    court. Its length (s)."""
    painter = Painter(b, data_view, pose_weights)
    w = Writer(path, b.fps)
    sound = []
    for r in rallies or best(b, n):
        start, end = max(b.start, r.start - LEAD_S), min(b.end, r.end + TAIL_S)
        calls = epic.calls([h.t for h in r.hits]) if epic_mode else None
        first = next(iter(_frames(b, start, start + 1.0)))
        cover = painter.base(first.image)
        back = epic.returns(len(r.hits))
        lines = [f"{back} returns  ·  {r.duration:.1f} s  ·  {_clock(r.start)}"]
        n_title = round(TITLE_S * b.fps)
        for k in range(n_title):
            w.write(overlay.title_card(cover, f"RALLY {r.number}", lines, k / n_title))
        sound.append(np.zeros(round(n_title / b.fps * RATE), np.float32))
        n0 = w.frames
        for fr in _frames(b, start, end):
            w.write(painter.frame(fr.image, fr.index, fr.t_s, r, calls))
        track = _sound(b, start, start + (w.frames - n0) / b.fps)
        if data_view:
            track *= 0.0  # no sound of the recording either
        if calls:
            _announce(track, calls, start)
        sound.append(track)
        log.info("rally %d: %d shots, %.1f s", r.number, len(r.hits), r.duration)
    w.close(np.concatenate(sound) if sound else None)
    return w.frames / b.fps


def _announce(track: np.ndarray, calls: list[epic.Call], start: float) -> None:
    """Mix the announcer's lines into a clip's sound (which starts at
    `start` of the recording), the game's own sound ducked under them."""
    for c in calls:
        path = epic.voice(c)
        v = None if path is None else read_sound(str(path), 0.0, None)
        if v is None:
            continue
        i = round((c.t + epic.VOICE_DELAY_S - start) * RATE)
        if i >= len(track):
            continue
        part = v[: len(track) - i]
        track[i : i + len(part)] = track[i : i + len(part)] * 0.35 + part * 0.9
