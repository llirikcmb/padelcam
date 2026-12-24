"""Epic mode: an arena announcer for long rallies.

As the returns of a rally add up (every shot after the serve), a caption
flies in and a voice calls it at every other return from the third: 3 a
DOUBLE KILL, 5 a TRIPLE KILL, 7 a MEGA KILL, 9 a MONSTER KILL, and the
rare long rallies go on to RAMPAGE (11), UNSTOPPABLE (13) and GODLIKE
(15). Each call comes once per rally, at the return that reaches it.

The voice lines are small sound files in the package's assets/epic,
in a synthetic voice (its README.md says how they were made). Without
them the captions still show, silently.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from padelcam.output import overlay

# (returns in the rally, caption, colour BGR)
TIERS = (
    (3, "DOUBLE KILL", (60, 220, 255)),
    (5, "TRIPLE KILL", (40, 170, 255)),
    (7, "MEGA KILL", (40, 110, 255)),
    (9, "MONSTER KILL", (60, 60, 240)),
    (11, "RAMPAGE", (200, 60, 220)),
    (13, "UNSTOPPABLE", (255, 120, 80)),
    (15, "GODLIKE", (80, 230, 255)),
)
FLY_S = 0.3  # the caption flies in over this
HOLD_S = 1.3  # stays this long (from the shot)
FADE_S = 0.35  # and fades out over this
VOICE_DELAY_S = 0.1  # the voice starts this long after the shot
CAPTION_Y = 110  # above the far glass, clear of the far players


@dataclass
class Call:
    """One announcement: at time t (s), the caption and its colour."""

    t: float
    caption: str
    colour: tuple[int, int, int]

    @property
    def slug(self) -> str:
        return self.caption.lower().replace(" ", "_")


def returns(n_shots: int) -> int:
    """Returns among a rally's first n shots: all but the serve."""
    return max(0, n_shots - 1)


def calls(shot_times: list[float]) -> list[Call]:
    """The announcements of one rally, from its shots' times (the first
    is the serve)."""
    back = shot_times[1:]
    return [
        Call(back[n - 1], caption, colour)
        for n, caption, colour in TIERS
        if len(back) >= n
    ]


def draw(img: np.ndarray, calls_: list[Call], t: float) -> None:
    """The caption of the latest call still on screen at time t."""
    live = [c for c in calls_ if 0.0 <= t - c.t < HOLD_S + FADE_S]
    if not live:
        return
    c = live[-1]
    age = t - c.t
    k = overlay.ease_out(age / FLY_S)
    alpha = min(1.0, age / 0.12) if age < HOLD_S else 1.0 - (age - HOLD_S) / FADE_S
    big = overlay.text_image(c.caption, 60, c.colour, stroke=4, glow=10)
    overlay.paste(
        img, big, overlay.OUT_W / 2, CAPTION_Y, alpha=alpha, scale=1.8 - 0.8 * k
    )


def voice(call: Call) -> Path | None:
    """The sound file of a call's voice line, or None if there is none."""
    path = Path(
        str(resources.files("padelcam") / "assets" / "epic" / f"{call.slug}.ogg")
    )
    return path if path.is_file() else None
