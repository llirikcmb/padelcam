"""The camera in 3D, from the floor calibration alone.

A homography of the floor is K [r1 r2 t] up to scale. With square pixels
and the principal point at the lens centre, K has one unknown, the focal
length f, and the two constraints on r1, r2 (orthogonal, equal length)
each give f^2; their mean is the f used. The pose then comes from
solvePnP on the calibration points. On the three sample cameras the two
estimates of f agree within 10 %, the camera lands 2.2-2.6 m above the
floor just behind the near back glass, and the top of the net projected
at its height falls on the net tape.

Heights are metres up from the floor. The court frame of padelcam.court
(x right, y towards the camera) with z = -height is right-handed, which is
what the projection uses internally.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from padelcam import config, court, lens


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray  # court -> camera rotation (court z = -height)
    t: np.ndarray
    lens: lens.Lens

    @classmethod
    def from_court(cls, cfg: config.CourtConfig) -> Camera:
        ln = cfg.lens_model()
        f = focal_from_homography(cfg.homography().H, ln.cx, ln.cy)
        K = np.array([[f, 0, ln.cx], [0, f, ln.cy], [0, 0, 1.0]])
        names = list(cfg.points)
        obj = np.array([[*court.KNOWN_POINTS[k], 0.0] for k in names])
        img = ln.undistort(np.array([cfg.points[k] for k in names]))
        ok, rv, tv = cv2.solvePnP(obj, img, K, None)
        if not ok:
            raise ValueError("no camera pose for these calibration points")
        R, _ = cv2.Rodrigues(rv)
        return cls(K, R, tv.ravel(), ln)

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def centre(self) -> np.ndarray:
        """Camera position as (x, y, height) in metres."""
        c = -self.R.T @ self.t
        return np.array([c[0], c[1], -c[2]])

    def project(self, xyh: np.ndarray, raw: bool = True) -> np.ndarray:
        """(n, 3) court metres (x, y, height) -> (n, 2) pixels, raw (through
        the lens model) or undistorted. Points behind the camera are NaN."""
        X = to_internal(xyh)
        c = X @ self.R.T + self.t
        uv = c @ self.K.T
        uv = uv[:, :2] / uv[:, 2:3]
        uv[c[:, 2] <= 0] = np.nan
        return self.lens.distort(uv) if raw else uv


def to_internal(xyh: np.ndarray) -> np.ndarray:
    X = np.asarray(xyh, dtype=np.float64).reshape(-1, 3).copy()
    X[:, 2] = -X[:, 2]
    return X


def focal_from_homography(H: np.ndarray, cx: float, cy: float) -> float:
    """f from a plane's homography (square pixels, principal point cx, cy)."""
    T = np.array([[1.0, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    G = T @ H
    h1, h2 = G[:, 0], G[:, 1]
    est = []
    den = h1[2] * h2[2]
    if abs(den) > 1e-12:
        est.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / den)
    den = h1[2] ** 2 - h2[2] ** 2
    if abs(den) > 1e-12:
        est.append(-(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den)
    est = [e for e in est if e > 0]
    if not est:
        raise ValueError("the homography does not fix a focal length")
    return float(np.sqrt(np.mean(est)))
