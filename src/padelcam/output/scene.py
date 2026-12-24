"""A picture of the court and the hall as our camera sees them, drawn from
the calibration alone: the floor, the blue court with its lines, the far
glass, the side walls and the net, all through the camera model
(padelcam.geometry.camera) and its lens, so they sit exactly where the court is in
the recording. The data view (padelcam.output.reel) draws the players and the
ball on it instead of on the video: what the program sees, without a
single frame of the footage.
"""

from __future__ import annotations

import cv2
import numpy as np

from padelcam.config import CourtConfig
from padelcam.geometry import court
from padelcam.geometry.camera import Camera, to_internal

# colours, BGR
HALL_TOP = (34, 26, 22)  # the hall's back wall and ceiling, dark
HALL_BOTTOM = (58, 48, 42)
FLOOR = (70, 66, 62)  # the hall floor around the court
TURF = (150, 92, 28)  # the court's blue turf
LINE = (238, 238, 238)
GLASS = (235, 220, 200)  # tint of the glass walls
FRAME = (40, 40, 44)  # their metal posts
MESH = (150, 150, 150)
NET = (30, 30, 30)
TAPE = (245, 245, 245)

LINE_W_M = 0.05  # painted lines
GLASS_H_M = 3.0  # back walls: glass this high ...
MESH_H_M = 4.0  # ... and mesh above it to this
SIDE_GLASS_M = ((0.0, 2.0, 3.0), (2.0, 4.0, 2.0))  # (from, to, height) from each back
SIDE_MESH_H_M = 3.0  # the rest of the side walls
NET_H_M = (0.92, 0.88)  # at the posts and in the middle
SEGMENT_PTS = 60  # points per edge, so that the lens bends them
NEAR_M = 0.3  # shapes are cut this far in front of the camera


def _edge(cam: Camera, a, b, n: int = SEGMENT_PTS) -> np.ndarray:
    """Pixels along the 3D segment a -> b (court metres, height)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    return cam.project(np.asarray(a, float) + (np.asarray(b, float) - a) * t)


def _depth(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """Distance in front of the camera along its axis, metres."""
    return (to_internal(pts) @ cam.R.T + cam.t)[:, 2]


def _quad(cam: Camera, p0, p1, p2, p3) -> np.ndarray | None:
    """The outline in pixels of the 3D quad p0 p1 p2 p3, cut off where it
    passes behind the camera; None if nothing of it is in front."""
    poly = np.array([p0, p1, p2, p3], float)
    d = _depth(cam, poly) - NEAR_M
    kept = []
    for i in range(len(poly)):  # Sutherland-Hodgman against depth >= NEAR_M
        a, b, da, db = poly[i], poly[(i + 1) % len(poly)], d[i], d[(i + 1) % len(poly)]
        if da >= 0:
            kept.append(a)
        if (da >= 0) != (db >= 0):
            kept.append(a + (b - a) * (da / (da - db)))
    if len(kept) < 3:
        return None
    pts = np.vstack(
        [_edge(cam, kept[i], kept[(i + 1) % len(kept)]) for i in range(len(kept))]
    )
    pts = pts[~np.isnan(pts).any(axis=1)]
    return pts if len(pts) >= 3 else None


def _fill(img, pts, colour, alpha: float = 1.0) -> None:
    if pts is None:
        return
    poly = [np.round(pts * 16).astype(np.int32)]
    if alpha >= 1.0:
        cv2.fillPoly(img, poly, colour, cv2.LINE_AA, shift=4)
        return
    over = img.copy()
    cv2.fillPoly(over, poly, colour, cv2.LINE_AA, shift=4)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)


def _line(img, pts, colour, width: int = 1, alpha: float = 1.0) -> None:
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < 2:
        return
    poly = [np.round(pts * 16).astype(np.int32)]
    if alpha >= 1.0:
        cv2.polylines(img, poly, False, colour, width, cv2.LINE_AA, shift=4)
        return
    over = img.copy()
    cv2.polylines(over, poly, False, colour, width, cv2.LINE_AA, shift=4)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)


def _background(w: int, h: int, horizon: float) -> np.ndarray:
    """The hall: a dark wall above the horizon, the floor below it."""
    rows = np.arange(h, dtype=np.float32)[:, None, None]
    top, bottom = np.array(HALL_TOP, np.float32), np.array(HALL_BOTTOM, np.float32)
    k = np.clip(rows / max(horizon, 1.0), 0.0, 1.0)
    img = top + (bottom - top) * k
    img = np.broadcast_to(img, (h, w, 3)).copy()
    # soft lights along the top of the hall
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for cx in (0.2, 0.5, 0.8):
        d = ((xx - cx * w) / (0.18 * w)) ** 2 + ((yy - 0.04 * h) / (0.12 * h)) ** 2
        img += np.exp(-d)[..., None] * 38.0
    return np.clip(img, 0, 255).astype(np.uint8)


def _turf_texture(img: np.ndarray, mask: np.ndarray, seed: int = 0) -> None:
    """A little grain on the turf so it does not look like flat paint."""
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 5.0, img.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(grain, (0, 0), 1.2)
    out = img.astype(np.float32) + noise[..., None] * (mask[..., None] > 0)
    img[:] = np.clip(out, 0, 255).astype(np.uint8)


def render(cfg: CourtConfig, size: tuple[int, int] | None = None) -> np.ndarray:
    """The court and the hall as the calibrated camera sees them, BGR, at
    the recording's frame size or `size` (width, height)."""
    cam = Camera.from_court(cfg)
    fw, fh = cfg.frame_size
    W, L = court.WIDTH_M, court.LENGTH_M
    horizon = float(
        np.nanmin(cam.project(np.array([[0.0, -60.0, 0.0], [W, -60.0, 0.0]]))[:, 1])
    )
    img = _background(fw, fh, horizon)

    # the hall floor around the court, then the court
    _fill(
        img,
        _quad(cam, (-8, -6, 0), (W + 8, -6, 0), (W + 8, L + 4, 0), (-8, L + 4, 0)),
        FLOOR,
    )
    turf = _quad(cam, (0, 0, 0), (W, 0, 0), (W, L, 0), (0, L, 0))
    _fill(img, turf, TURF)
    mask = np.zeros((fh, fw), np.uint8)
    if turf is not None:
        cv2.fillPoly(mask, [np.round(turf).astype(np.int32)], 255)
    _turf_texture(img, mask)

    # painted lines as thin floor quads, so they keep their width in perspective
    half = LINE_W_M / 2
    for name in ("service_far", "service_near", "centre"):
        (x0, y0), (x1, y1) = court.LINES[name]
        if x0 == x1:
            q = _quad(
                cam,
                (x0 - half, y0, 0),
                (x0 + half, y0, 0),
                (x1 + half, y1, 0),
                (x1 - half, y1, 0),
            )
        else:
            q = _quad(
                cam,
                (x0, y0 - half, 0),
                (x1, y0 - half, 0),
                (x1, y1 + half, 0),
                (x0, y1 + half, 0),
            )
        _fill(img, q, LINE)

    # the far wall: glass, then mesh above it
    _fill(
        img,
        _quad(cam, (0, 0, 0), (W, 0, 0), (W, 0, GLASS_H_M), (0, 0, GLASS_H_M)),
        GLASS,
        0.10,
    )
    _fill(
        img,
        _quad(
            cam,
            (0, 0, GLASS_H_M),
            (W, 0, GLASS_H_M),
            (W, 0, MESH_H_M),
            (0, 0, MESH_H_M),
        ),
        MESH,
        0.08,
    )
    for post in np.linspace(0, W, 5):  # glass panels' posts
        _line(img, _edge(cam, (post, 0, 0), (post, 0, MESH_H_M)), FRAME, 3)
    _line(img, _edge(cam, (0, 0, GLASS_H_M), (W, 0, GLASS_H_M)), FRAME, 3)
    _line(img, _edge(cam, (0, 0, MESH_H_M), (W, 0, MESH_H_M)), FRAME, 2)

    # the side walls: glass near each back wall, mesh in between
    for x in (0.0, W):
        for y_back, sign in ((0.0, 1.0), (L, -1.0)):
            for a, b, h in SIDE_GLASS_M:
                ya, yb = y_back + sign * a, y_back + sign * b
                _fill(
                    img,
                    _quad(cam, (x, ya, 0), (x, yb, 0), (x, yb, h), (x, ya, h)),
                    GLASS,
                    0.07,
                )
                _line(img, _edge(cam, (x, ya, h), (x, yb, h)), FRAME, 2)
                _line(img, _edge(cam, (x, yb, 0), (x, yb, h)), FRAME, 2)
        y0, y1 = 4.0, L - 4.0
        _fill(
            img,
            _quad(
                cam,
                (x, y0, 0),
                (x, y1, 0),
                (x, y1, SIDE_MESH_H_M),
                (x, y0, SIDE_MESH_H_M),
            ),
            MESH,
            0.06,
        )
        _line(img, _edge(cam, (x, y0, SIDE_MESH_H_M), (x, y1, SIDE_MESH_H_M)), FRAME, 2)
        for y in np.arange(y0, y1 + 0.01, 2.0):
            _line(img, _edge(cam, (x, y, 0), (x, y, SIDE_MESH_H_M)), FRAME, 2)

    # the net: a dark mesh band with a white tape on top, posts at the walls
    n = court.NET_Y
    xs = np.linspace(0, W, SEGMENT_PTS)
    sag = NET_H_M[0] - (NET_H_M[0] - NET_H_M[1]) * (1 - ((xs - W / 2) / (W / 2)) ** 2)
    top = cam.project(np.c_[xs, np.full_like(xs, n), sag])
    bottom = cam.project(np.c_[xs, np.full_like(xs, n), np.zeros_like(xs)])
    _fill(img, np.vstack([top, bottom[::-1]]), NET, 0.55)
    for h in np.linspace(0.1, 0.8, 8):  # the mesh's rows
        _line(
            img,
            cam.project(np.c_[xs, np.full_like(xs, n), np.minimum(h, sag)]),
            (90, 90, 90),
            1,
            0.5,
        )
    _line(img, top, TAPE, 3)
    for x in (0.0, W):
        _line(img, _edge(cam, (x, n, 0), (x, n, NET_H_M[0] + 0.05)), FRAME, 5)

    if size is not None and tuple(size) != (fw, fh):
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img
