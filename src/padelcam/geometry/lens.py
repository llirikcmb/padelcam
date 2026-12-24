"""Radial lens distortion: the one-parameter-family division model.

Club cameras are wide-angle, and a wide-angle lens bends straight court
lines into arcs (match A's near service line sags by 60 px over the frame
width). A homography assumes straight lines, so the pipeline works in
*undistorted* pixel coordinates: every raw pixel (a clicked corner, a foot
point, the ball) goes through `Lens.undistort` first, and anything drawn on
the raw frame goes back through `Lens.distort`. No image is ever
remapped: the editor and the debug video draw the court lines through
`Lens.distort` onto the raw frame.

The model (Fitzgibbon's division model) around a distortion centre (the
frame centre unless a calibration fits it) with `f` = frame width as the
normalising scale:

    x_u = x_d / (1 + k1 r^2 + k2 r^4),   r = |x_d| / f,   x_d from the centre

The pipeline fits k1, k2 together with the homography, from the court's
own lines (padelcam.geometry.calib). `Lens.fit` is the lens alone: k1, k2
that make given lines straight after undistortion. A lens with no
distortion is `Lens.none()`, which keeps everything else identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lens:
    """The lens model: division model with k1, k2 around the centre (cx, cy), radii
    scaled by f."""

    k1: float
    k2: float
    cx: float
    cy: float
    f: float

    @classmethod
    def none(cls, frame_size: tuple[int, int]) -> Lens:
        w, h = frame_size
        return cls(0.0, 0.0, w / 2, h / 2, float(w))

    @property
    def is_identity(self) -> bool:
        return self.k1 == 0.0 and self.k2 == 0.0

    def undistort(self, xy: np.ndarray) -> np.ndarray:
        """Raw pixels (n, 2) -> undistorted pixels (n, 2)."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return xy.copy()
        x = (xy[:, 0] - self.cx) / self.f
        y = (xy[:, 1] - self.cy) / self.f
        r2 = x * x + y * y
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([x / d * self.f + self.cx, y / d * self.f + self.cy], axis=1)

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """Undistorted pixels (n, 2) -> raw pixels (n, 2). Points beyond the
        radius where the model stops being monotonic come back as NaN."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return xy.copy()
        rd_t, ru_t = self._table()
        xu = (xy[:, 0] - self.cx) / self.f
        yu = (xy[:, 1] - self.cy) / self.f
        ru = np.hypot(xu, yu)
        rd = np.interp(ru, ru_t, rd_t, right=np.nan)
        s = np.where(ru > 1e-12, rd / np.where(ru > 1e-12, ru, 1.0), 1.0)
        return np.stack([xu * s * self.f + self.cx, yu * s * self.f + self.cy], 1)

    def _table(self) -> tuple[np.ndarray, np.ndarray]:
        """Undistorted radius as a function of distorted radius, cut where
        it stops increasing."""
        rd = np.linspace(0.0, 1.5, 30001)
        den = 1.0 + self.k1 * rd**2 + self.k2 * rd**4
        with np.errstate(divide="ignore", invalid="ignore"):
            ru = rd / den
        ok = np.r_[True, np.diff(ru) > 0] & (den > 0)
        n = len(ok) if ok.all() else int(np.argmin(ok))
        return rd[:n], ru[:n]

    @classmethod
    def fit(
        cls,
        straight: list[np.ndarray],
        frame_size: tuple[int, int],
        k1_range: tuple[float, float] = (-2.5, 0.5),
        k2_range: tuple[float, float] = (-1.0, 1.0),
    ) -> tuple[Lens, float]:
        """Find k1, k2 that make every point set in `straight` (raw pixels
        of one straight floor line each) collinear after undistortion.
        Returns the lens and the RMS orthogonal residual in pixels. A grid
        search, coarse to fine: the cost is cheap and has one basin."""
        w, h = frame_size
        base = {"cx": w / 2, "cy": h / 2, "f": float(w)}
        sets = [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in straight]

        def cost(k1: float, k2: float) -> float:
            lens = cls(k1, k2, **base)
            res = np.concatenate([_line_residuals(lens.undistort(s)) for s in sets])
            return float(np.sqrt(np.mean(res**2)))

        lo1, hi1 = k1_range
        lo2, hi2 = k2_range
        best = (cost(0.0, 0.0), 0.0, 0.0)
        for _ in range(4):
            for k1 in np.linspace(lo1, hi1, 31):
                for k2 in np.linspace(lo2, hi2, 21):
                    c = cost(k1, k2)
                    if c < best[0]:
                        best = (c, float(k1), float(k2))
            span1, span2 = (hi1 - lo1) / 10, (hi2 - lo2) / 10
            lo1, hi1 = best[1] - span1, best[1] + span1
            lo2, hi2 = best[2] - span2, best[2] + span2
        return cls(best[1], best[2], **base), best[0]


def _line_residuals(pts: np.ndarray) -> np.ndarray:
    """Orthogonal distances of points to their total-least-squares line."""
    m = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
    return (pts - m) @ vt[1]


def fit_line(pts: np.ndarray, iters: int = 6, inlier_px: float = 4.0):
    """Robust total-least-squares line through 2-D points: a few rounds of
    fit, drop points further than `inlier_px`, refit. Returns (point on
    the line, unit direction, inlier mask)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    keep = np.ones(len(pts), dtype=bool)
    for _ in range(iters):
        q = pts[keep]
        m = q.mean(axis=0)
        _, _, vt = np.linalg.svd(q - m, full_matrices=False)
        keep = np.abs((pts - m) @ vt[1]) < inlier_px
    q = pts[keep]
    m = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - m, full_matrices=False)
    return m, vt[0], keep


def intersect(a, b) -> np.ndarray:
    """Intersection of two lines given as (point, direction)."""
    m1, d1 = a[0], a[1]
    m2, d2 = b[0], b[1]
    t = np.linalg.solve(np.array([d1, -d2]).T, m2 - m1)
    return m1 + d1 * t[0]
