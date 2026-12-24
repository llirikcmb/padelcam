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
own lines (padelcam.geometry.calib). A lens with no distortion is `Lens.none()`, which keeps everything else identical.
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
