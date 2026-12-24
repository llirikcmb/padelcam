"""Court geometry: metres on the floor <-> pixels in the camera frame.

Court coordinates are metres on the floor plane. Seen from the camera, the
origin is the far left corner, x runs to the right across the court (0 to
10 m), y runs towards the camera along the court (0 to 20 m). The net is at
y = 10, the service lines 6.95 m from the net, the centre service line at
x = 5 between the two service lines, under the net.

A calibration is a few named court points clicked once on a still (any
four or more of `KNOWN_POINTS` that are not on one line), then refined by
`padelcam.geometry.calib` from the court's own lines together with the lens model;
`Homography.fit` maps the points to the court. Everything else (minimap,
positions in metres, the reprojection check in the brief) derives from that
one matrix.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from padelcam.geometry.lens import Lens

WIDTH_M = 10.0
LENGTH_M = 20.0
NET_Y = LENGTH_M / 2
SERVICE_OFFSET_M = 6.95  # from the net
SERVICE_FAR_Y = NET_Y - SERVICE_OFFSET_M  # 3.05
SERVICE_NEAR_Y = NET_Y + SERVICE_OFFSET_M  # 16.95

# Named points a calibration may contain, in court metres. Any four or more
# that are not (nearly) on one line fit a homography; a camera on the back
# wall does not see the near corners at all, so it is calibrated from the
# far corners, the net ends and the near service line instead. Points not
# used for fitting are what the brief's reprojection check is made on.
CORNERS = {
    "far_left": (0.0, 0.0),
    "far_right": (WIDTH_M, 0.0),
    "near_left": (0.0, LENGTH_M),
    "near_right": (WIDTH_M, LENGTH_M),
}
SERVICE_ENDS = {
    "service_far_left": (0.0, SERVICE_FAR_Y),
    "service_far_right": (WIDTH_M, SERVICE_FAR_Y),
    "service_near_left": (0.0, SERVICE_NEAR_Y),
    "service_near_right": (WIDTH_M, SERVICE_NEAR_Y),
}
# Where the centre line meets the service lines (the "T") and the net, and
# where the net meets the side walls.
CENTRE_POINTS = {
    "t_far": (WIDTH_M / 2, SERVICE_FAR_Y),
    "t_near": (WIDTH_M / 2, SERVICE_NEAR_Y),
    "net_centre": (WIDTH_M / 2, NET_Y),
    "net_left": (0.0, NET_Y),
    "net_right": (WIDTH_M, NET_Y),
}
KNOWN_POINTS = {**CORNERS, **SERVICE_ENDS, **CENTRE_POINTS}
MIN_POINTS = 4

# Line segments of the court markings, in metres, for drawing and checks.
LINES = {
    "far_baseline": ((0.0, 0.0), (WIDTH_M, 0.0)),
    "near_baseline": ((0.0, LENGTH_M), (WIDTH_M, LENGTH_M)),
    "left_side": ((0.0, 0.0), (0.0, LENGTH_M)),
    "right_side": ((WIDTH_M, 0.0), (WIDTH_M, LENGTH_M)),
    "net": ((0.0, NET_Y), (WIDTH_M, NET_Y)),
    "service_far": ((0.0, SERVICE_FAR_Y), (WIDTH_M, SERVICE_FAR_Y)),
    "service_near": ((0.0, SERVICE_NEAR_Y), (WIDTH_M, SERVICE_NEAR_Y)),
    # The centre service line runs between the two service lines, under the
    # net (it sticks out 20 cm past each service line on a real court).
    "centre": ((WIDTH_M / 2, SERVICE_FAR_Y), (WIDTH_M / 2, SERVICE_NEAR_Y)),
}


@dataclass(frozen=True)
class Homography:
    """Floor metres -> *undistorted* frame pixels (`H`) and back (`inv`).

    Pixels on this side of the lens model are undistorted ones; callers
    that hold raw pixels pass them through `Lens.undistort` first (the
    config's `calibration()` does that for the clicked points).
    """

    H: np.ndarray

    @classmethod
    def fit(cls, points: dict[str, tuple[float, float]]) -> Homography:
        """Fit from named image points (undistorted pixels) of `KNOWN_POINTS`.

        Needs at least four points that are not nearly collinear; with more,
        it is a least-squares fit.
        """
        unknown = [k for k in points if k not in KNOWN_POINTS]
        if unknown:
            raise ValueError(f"unknown calibration point(s): {', '.join(unknown)}")
        if len(points) < MIN_POINTS:
            raise ValueError(f"calibration needs at least {MIN_POINTS} points")
        names = list(points)
        src = np.array([KNOWN_POINTS[k] for k in names], dtype=np.float64)
        dst = np.array([points[k] for k in names], dtype=np.float64)
        if _nearly_collinear(src):
            raise ValueError("calibration points lie on one line")
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None or not np.isfinite(H).all():
            raise ValueError("calibration points are degenerate")
        return cls(H)

    @property
    def inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def to_pixels(self, xy_m: np.ndarray) -> np.ndarray:
        """(n, 2) metres -> (n, 2) pixels."""
        return _apply(self.H, xy_m)

    def to_metres(self, xy_px: np.ndarray) -> np.ndarray:
        """(n, 2) pixels -> (n, 2) metres."""
        return _apply(self.inv, xy_px)

    def reprojection_errors(
        self, points: dict[str, tuple[float, float]]
    ) -> dict[str, float]:
        """Pixel distance between each given image point and where the
        homography puts its court point. The brief's check: service-line
        ends that were not used for fitting within 10 px at 1080p."""
        out = {}
        for name, px in points.items():
            pred = self.to_pixels(np.array([KNOWN_POINTS[name]]))[0]
            out[name] = float(np.hypot(*(pred - np.array(px))))
        return out

    def court_polygon_px(self, margin_m: float = 0.0) -> np.ndarray:
        """The court outline in pixels, grown by `margin_m` on every side,
        as an (4, 2) int32 polygon for `cv2.pointPolygonTest`."""
        m = margin_m
        corners = np.array(
            [
                (-m, -m),
                (WIDTH_M + m, -m),
                (WIDTH_M + m, LENGTH_M + m),
                (-m, LENGTH_M + m),
            ]
        )
        return self.to_pixels(corners).round().astype(np.int32)


def _nearly_collinear(pts: np.ndarray, tol: float = 0.05) -> bool:
    """Whether points lie close to one line, which leaves a homography undetermined."""
    m = pts - pts.mean(axis=0)
    s = np.linalg.svd(m, compute_uv=False)
    return bool(s[1] < tol * s[0])


def _apply(M: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Map (n, 2) points through the 3 x 3 matrix M."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    pts = cv2.perspectiveTransform(xy.reshape(-1, 1, 2), M)
    return pts.reshape(-1, 2)


def draw_lines(
    img: np.ndarray, hom: Homography, lens: Lens, colour, width: int = 1
) -> None:
    """The court's lines through the homography and the lens onto `img`
    (a raw frame): bent as the lens bends them, cut where the lens model
    stops."""
    t = np.linspace(0, 1, 200)[:, None]
    for a, b in LINES.values():
        seg = np.array(a) + (np.array(b) - np.array(a)) * t
        px = lens.distort(hom.to_pixels(seg))
        px = px[np.isfinite(px).all(axis=1)].round().astype(np.int32)
        if len(px) > 1:
            cv2.polylines(
                img, [px.reshape(-1, 1, 2)], False, colour, width, cv2.LINE_AA
            )


def minimap(
    scale: float = 12.0, margin: int = 20, bg=(40, 90, 40), line=(255, 255, 255)
) -> tuple[np.ndarray, Callable[[tuple[float, float]], tuple[int, int]]]:
    """A blank top-down court and a function metres -> minimap pixels."""
    w = int(WIDTH_M * scale) + 2 * margin
    h = int(LENGTH_M * scale) + 2 * margin
    img = np.full((h, w, 3), bg, dtype=np.uint8)

    def to_px(xy_m) -> tuple[int, int]:
        x, y = xy_m
        return round(margin + x * scale), round(margin + y * scale)

    for a, b in LINES.values():
        cv2.line(img, to_px(a), to_px(b), line, 1, cv2.LINE_8)
    return img, to_px
