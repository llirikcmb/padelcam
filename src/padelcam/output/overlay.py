"""What the videos draw over a frame: player tags and the rings at their
feet, the ball's trail, a flash at every shot, the shot counter, the
minimap, title cards, and the players as skeletons for the data view.

Everything works on the output frame (1280 x 720) with positions given in
the recording's pixels and scaled by `View.scale`. Text is drawn with
Pillow and the bundled Noto Sans (assets/fonts, SIL Open Font License).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from padelcam.config import CourtConfig
from padelcam.geometry import court

OUT_W, OUT_H = 1280, 720
# BGR; one colour per player label, the same in the videos and the report.
# Checked with a colour-vision validator over all pairs: told apart by
# colour-blind viewers too (CVD delta E >= 13.8), and every player also
# carries their label wherever their colour is shown.
PLAYER = {
    "P1": (180, 220, 79),  # mint #4fdcb4
    "P2": (48, 114, 244),  # orange #f47230
    "P3": (139, 77, 226),  # magenta #e24d8b
    "P4": (255, 140, 180),  # lilac #b48cff
}
BALL = (60, 250, 230)  # padel-ball yellow
WHITE = (255, 255, 255)
DARK = (28, 22, 20)
TRAIL_S = 0.35  # the ball's trail covers this much of the past
FLASH_S = 0.45  # a shot's flash lasts this long
FOOT_RING_M = 0.45  # radius of the ring at a player's feet
# COCO skeleton: pairs of key points
BONES = (
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


@cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Noto Sans Black (or Bold) at `size` px."""
    name = "NotoSans-Bold.ttf" if bold else "NotoSans-Black.ttf"
    path = resources.files("padelcam") / "assets" / "fonts" / name
    return ImageFont.truetype(str(path), size)


@cache
def text_image(
    text: str,
    size: int,
    colour: tuple[int, int, int] = WHITE,
    stroke: int = 0,
    glow: int = 0,
    bold: bool = False,
) -> np.ndarray:
    """`text` as a BGRA image, tight around it, with a dark outline of
    `stroke` px and a soft glow of `glow` px in its own colour."""
    f = font(size, bold)
    l, t, r, b = f.getbbox(text, stroke_width=stroke)
    pad = 2 * glow + 2
    dims = (int(r - l) + 2 * pad, int(b - t) + 2 * pad)  # ints, typed as floats
    im = Image.new("RGBA", dims, (0, 0, 0, 0))
    rgb = tuple(reversed(colour))
    if glow:
        halo = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(halo).text(
            (pad - l, pad - t),
            text,
            font=f,
            fill=rgb + (200,),
            stroke_width=stroke + glow // 2,
            stroke_fill=rgb + (200,),
        )
        im = Image.alpha_composite(im, halo.filter(ImageFilter.GaussianBlur(glow)))
    ImageDraw.Draw(im).text(
        (pad - l, pad - t),
        text,
        font=f,
        fill=rgb + (255,),
        stroke_width=stroke,
        stroke_fill=(20, 20, 24, 255),
    )
    a = np.asarray(im)
    return np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3]])


def paste(
    img: np.ndarray,
    bgra: np.ndarray,
    cx: float,
    cy: float,
    alpha: float = 1.0,
    scale: float = 1.0,
) -> None:
    """Blend `bgra` onto `img` centred at (cx, cy), scaled and faded."""
    if alpha <= 0.0:
        return
    if abs(scale - 1.0) > 1e-3:
        h, w = bgra.shape[:2]
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        bgra = cv2.resize(bgra, size, interpolation=cv2.INTER_LINEAR)
    h, w = bgra.shape[:2]
    x0, y0 = round(cx - w / 2), round(cy - h / 2)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + w, img.shape[1]), min(y0 + h, img.shape[0])
    if xa >= xb or ya >= yb:
        return
    part = bgra[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)
    a = part[..., 3:4] / 255.0 * alpha
    roi = img[ya:yb, xa:xb].astype(np.float32)
    img[ya:yb, xa:xb] = (roi * (1 - a) + part[..., :3] * a).astype(np.uint8)


def blend(img: np.ndarray, layer: np.ndarray, alpha: float) -> None:
    """Mix `layer` (drawn on a copy of img) back into img."""
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def panel(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    alpha: float = 0.6,
    radius: int = 12,
) -> None:
    """A dark rounded box to put text on."""
    layer = img.copy()
    cv2.rectangle(layer, (x0 + radius, y0), (x1 - radius, y1), DARK, -1)
    cv2.rectangle(layer, (x0, y0 + radius), (x1, y1 - radius), DARK, -1)
    for cx, cy in (
        (x0 + radius, y0 + radius),
        (x1 - radius, y0 + radius),
        (x0 + radius, y1 - radius),
        (x1 - radius, y1 - radius),
    ):
        cv2.circle(layer, (cx, cy), radius, DARK, -1, cv2.LINE_AA)
    blend(img, layer, alpha)


def ease_out(x: float) -> float:
    """0 -> 1, fast at first and settling at the end."""
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


@dataclass
class View:
    """How recording pixels and court metres land on the output frame."""

    court: CourtConfig
    scale: float  # output px per recording px

    @classmethod
    def of(cls, cfg: CourtConfig) -> View:
        return cls(cfg, OUT_W / cfg.frame_size[0])

    def floor(self, pts_m: np.ndarray) -> np.ndarray:
        """Court metres on the floor -> output pixels."""
        hom, lens = self.court.homography(), self.court.lens_model()
        return lens.distort(hom.to_pixels(np.asarray(pts_m, float))) * self.scale


def foot_ring(img, view: View, xy_m, colour, alpha: float = 0.85) -> None:
    """A ring on the floor around a player's feet."""
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.c_[xy_m[0] + FOOT_RING_M * np.cos(a), xy_m[1] + FOOT_RING_M * np.sin(a)]
    px = view.floor(ring)
    if np.isnan(px).any():
        return
    pts = [np.round(px * 16).astype(np.int32)]
    layer = img.copy()
    cv2.fillPoly(layer, pts, colour, cv2.LINE_AA, shift=4)
    blend(img, layer, 0.25 * alpha)
    cv2.polylines(img, pts, True, colour, 2, cv2.LINE_AA, shift=4)


def player_tag(img, label: str, box, scale: float, strong: float = 0.0) -> None:
    """The player's label in a coloured pill above their box; `strong`
    (0 to 1) enlarges it, for the player who just hit."""
    x0, y0, x1, _ = (v * scale for v in box)
    colour = PLAYER.get(label, (180, 180, 180))
    k = 1.0 + 0.35 * strong
    w, h = 40 * k, 22 * k
    cx, cy = (x0 + x1) / 2, y0 - h / 2 - 6
    layer = img.copy()
    p0 = (round(cx - w / 2), round(cy - h / 2))
    p1 = (round(cx + w / 2), round(cy + h / 2))
    r = round(h / 2)
    cv2.rectangle(layer, (p0[0] + r, p0[1]), (p1[0] - r, p1[1]), colour, -1)
    cv2.circle(layer, (p0[0] + r, p0[1] + r), r, colour, -1, cv2.LINE_AA)
    cv2.circle(layer, (p1[0] - r, p0[1] + r), r, colour, -1, cv2.LINE_AA)
    blend(img, layer, 0.9)
    paste(img, text_image(label, round(15 * k)), cx, cy + 1)


def ball_trail(img, points: list[tuple[float, float, bool]], scale: float) -> None:
    """The ball's recent path, oldest first, fading in; the ball itself
    at the end. Filled-in points are drawn fainter."""
    if not points:
        return
    layer = np.zeros_like(img)
    n = len(points)
    for i in range(1, n):
        (xa, ya, _), (xb, yb, seen) = points[i - 1], points[i]
        k = i / n
        cv2.line(
            layer,
            (round(xa * scale), round(ya * scale)),
            (round(xb * scale), round(yb * scale)),
            tuple(round(c * k * (1.0 if seen else 0.5)) for c in BALL),
            max(1, round(5 * k)),
            cv2.LINE_AA,
        )
    glow = cv2.GaussianBlur(layer, (0, 0), 4)
    cv2.add(img, glow, dst=img)
    cv2.add(img, layer, dst=img)
    x, y, _ = points[-1]
    c = (round(x * scale), round(y * scale))
    cv2.circle(img, c, 7, DARK, -1, cv2.LINE_AA)
    cv2.circle(img, c, 5, BALL, -1, cv2.LINE_AA)


def shot_flash(img, xy, scale: float, age: float, colour) -> None:
    """An expanding ring where a shot was hit, `age` seconds ago."""
    k = age / FLASH_S
    if not 0.0 <= k < 1.0:
        return
    c = (round(xy[0] * scale), round(xy[1] * scale))
    layer = img.copy()
    cv2.circle(layer, c, round(10 + 50 * ease_out(k)), colour, 3, cv2.LINE_AA)
    cv2.circle(layer, c, round(6 + 20 * ease_out(k)), WHITE, 2, cv2.LINE_AA)
    blend(img, layer, 1.0 - k)


def skeleton(img, kp: np.ndarray, scale: float, colour, min_conf: float = 0.3) -> None:
    """A player's pose (COCO key points in recording pixels) as bones,
    their thickness in step with the player's height on screen."""
    p = kp[:, :2] * scale
    ok = kp[:, 2] >= min_conf
    if ok.sum() < 3:
        return
    tall = float(np.ptp(p[ok, 1]))
    bone = int(np.clip(tall / 40, 1, 5))
    joint = int(np.clip(tall / 60, 1, 4))

    def at(j):
        return tuple(np.round(p[j]).astype(int))

    for a, b in BONES:
        if ok[a] and ok[b]:
            cv2.line(img, at(a), at(b), colour, bone, cv2.LINE_AA)
    for j in range(5, 17):
        if ok[j] and joint > 1:
            cv2.circle(img, at(j), joint, WHITE, -1, cv2.LINE_AA)
    head = [j for j in range(5) if ok[j]]
    if head:
        c = tuple(np.round(p[head].mean(axis=0)).astype(int))
        r = max(3, round(0.055 * tall))
        cv2.circle(img, c, r, colour, -1, cv2.LINE_AA)
        cv2.circle(img, c, r, WHITE, 1, cv2.LINE_AA)


def minimap(
    img,
    players: dict[str, tuple[float, float]],
    shots: Sequence[tuple[str, tuple[float, float]]] = (),
) -> None:
    """A top-down court top right, under the counter, with the players and
    where this rally's shots were hit from (the near players stand in the
    bottom corners of the picture)."""
    s, m = 7.0, 10
    w, h = round(court.WIDTH_M * s), round(court.LENGTH_M * s)
    x0, y0 = OUT_W - 20 - m - w, 116 + m
    panel(img, x0 - m, y0 - m, x0 + w + m, y0 + h + m, 0.55)

    def px(xy):
        return round(x0 + xy[0] * s), round(y0 + xy[1] * s)

    layer = img.copy()
    cv2.rectangle(
        layer, px((0, 0)), px((court.WIDTH_M, court.LENGTH_M)), (150, 92, 28), -1
    )
    blend(img, layer, 0.8)
    for a, b in court.LINES.values():
        cv2.line(img, px(a), px(b), (230, 230, 230), 1, cv2.LINE_AA)
    for name, xy in shots:
        cv2.circle(img, px(xy), 2, PLAYER.get(name, WHITE), -1, cv2.LINE_AA)
    for name, xy in players.items():
        cv2.circle(img, px(xy), 5, PLAYER.get(name, WHITE), -1, cv2.LINE_AA)
        cv2.circle(img, px(xy), 5, WHITE, 1, cv2.LINE_AA)


def counter(img, rally: int, returns: int, since_return: float) -> None:
    """The rally number and its returns so far (shots after the serve), top
    right (recordings often carry their own scoreboard top left); the
    number pops for a moment at every return."""
    x0, x1 = OUT_W - 200, OUT_W - 20
    panel(img, x0, 20, x1, 104, 0.6)
    cx = (x0 + x1) / 2
    paste(img, text_image(f"RALLY {rally}", 18, (200, 200, 200), bold=True), cx, 40)
    k = since_return / 0.25
    pop = 1.0 + 0.4 * (1 - ease_out(k)) if k < 1.0 else 1.0
    paste(img, text_image(str(returns), 40), cx - 38, 74, scale=pop)
    paste(img, text_image("RETURNS", 16, (200, 200, 200), bold=True), cx + 30, 78)


def title_card(img, title: str, lines: list[str], k: float) -> np.ndarray:
    """`img` darkened and blurred with a title and a few lines over it;
    `k` (0 to 1) fades the text in."""
    out = cv2.GaussianBlur(img, (0, 0), 12)
    out = (out.astype(np.float32) * 0.45).astype(np.uint8)
    a = ease_out(k * 2)
    paste(
        out,
        text_image(title, 84, WHITE, stroke=0, glow=10),
        OUT_W / 2,
        OUT_H / 2 - 40,
        alpha=a,
        scale=1.15 - 0.15 * a,
    )
    for i, line in enumerate(lines):
        paste(
            out,
            text_image(line, 28, (220, 220, 220), bold=True),
            OUT_W / 2,
            OUT_H / 2 + 50 + 40 * i,
            alpha=a,
        )
    return out


def hex_colour(bgr) -> str:
    """#rrggbb of a BGR colour."""
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"
