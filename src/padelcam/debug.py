"""Drawing of the debug video: court lines through the lens, player boxes
with labels, a minimap with the four positions, and a one-line HUD."""

from __future__ import annotations

import cv2
import numpy as np

from padelcam import court
from padelcam.court import Homography
from padelcam.lens import Lens
from padelcam.players import Candidate

_FONT = cv2.FONT_HERSHEY_SIMPLEX
COURT = (0, 200, 255)
PLAYER = {
    "P1": (80, 220, 80),
    "P2": (80, 160, 255),
    "P3": (255, 160, 60),
    "P4": (200, 80, 255),
}
OTHER = (160, 160, 160)


def draw_court(frame: np.ndarray, hom: Homography, lens: Lens) -> None:
    t = np.linspace(0, 1, 120)[:, None]
    for a, b in court.LINES.values():
        seg = np.array(a) + (np.array(b) - np.array(a)) * t
        px = lens.distort(hom.to_pixels(seg))
        px = px[~np.isnan(px).any(axis=1)].round().astype(np.int32)
        if len(px) > 1:
            cv2.polylines(frame, [px.reshape(-1, 1, 2)], False, COURT, 1, cv2.LINE_AA)


def draw_players(
    frame: np.ndarray, players: dict[str, Candidate], others: list
) -> None:
    for t in others:
        x1, y1, x2, y2 = t.xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), OTHER, 1)
    for label, c in players.items():
        x1, y1, x2, y2 = c.track.xyxy
        color = PLAYER.get(label, OTHER)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        fx, fy = c.foot.xy_px
        fy = min(int(fy), frame.shape[0] - 1)
        cv2.circle(frame, (int(fx), fy), 5, color, 2 if c.foot.hidden else -1)
        text = f"{label} #{c.track.id} {c.xy_m[0]:.1f},{c.xy_m[1]:.1f}m"
        if c.foot.hidden:
            text += f" ({c.foot.hidden})"
        if not c.inside:
            text += " out"
        cv2.putText(
            frame, text, (x1, max(y1 - 6, 12)), _FONT, 0.55, color, 2, cv2.LINE_AA
        )


def draw_minimap(
    frame: np.ndarray, players: dict[str, Candidate], scale: float = 9.0
) -> None:
    img, to_px = court.minimap(scale=scale, margin=12)
    for label, c in players.items():
        cv2.circle(img, to_px(c.xy_m), 6, PLAYER.get(label, OTHER), -1)
        cv2.putText(
            img,
            label,
            (to_px(c.xy_m)[0] + 8, to_px(c.xy_m)[1] + 4),
            _FONT,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    h, w = img.shape[:2]
    frame[10 : 10 + h, frame.shape[1] - w - 10 : frame.shape[1] - 10] = img


def draw_hud(frame: np.ndarray, text: str) -> None:
    cv2.putText(
        frame,
        text,
        (10, frame.shape[0] - 12),
        _FONT,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
