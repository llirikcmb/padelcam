"""Is a tracklet a ball flying in our court? Depth from gravity.

One camera cannot tell how far away a point is, but a ball in flight
falls at 9.81 m/s^2, and how much its image path bends for that fall
depends on its distance. So a stretch of flight, fitted as a 3D path
(gravity, and air drag with a fixed time constant), says where the ball
is. The ball of the next court, seen through our side glass, lands
metres outside our walls; ours lands inside.

The test runs on windows of WINDOW points along a tracklet (a tracklet
may hold a bounce or a hit, a window rarely does). A window is used only
if the path fits (RMS under MAX_RMS_PX), the ball moved enough in the
image to measure anything, and the fit is not one of the far-away
solutions a nearly straight path allows (those say nothing about the
depth). A fit below the floor is no flight either (the window holds a
hit or a bounce): it counts as outside only if no path inside our court
fits the points as well as a flight should (fit_inside). A tracklet is outside if most of its usable windows are; without
usable windows it is not judged.

Short or nearly straight tracklets give gravity nothing to measure, so a
second test looks at brightness instead: where a line of sight stays in
our court for only a few metres (through the side glass near the
camera), our ball would be close and show large and bright; a faint
blob there is a ball further away, beyond the glass (faint_and_near).

A third test (ghost) catches reflections in the glass the camera films
through. Wherever our ball would have to be near enough to cover a few
pixels, it is opaque and stands out from the floor, glass or roof behind
it by well over a hundred grey levels; a reflection is see-through and
stands out by a few dozen (padelcam.ball.contrast). Real near balls on
matches A and C stand out by 150 or more.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from padelcam.ball.track import Tracklet
from padelcam.geometry.camera import Camera
from padelcam.geometry.court import LENGTH_M, WIDTH_M

G = 9.81
TAU_S = 3.0  # air drag as a linear time constant (a padel ball at ~15 m/s)
WINDOW = 11
STEP = 3
MIN_MOVE_PX = 15.0
MAX_RMS_PX = 2.0
MARGIN_M = 0.3  # past the wall line before a ball counts as outside
FAR_M = 40.0  # fits further than this from the court are not depths
DEPTHS_M = (3.0, 6.0, 10.0, 15.0, 22.0, 32.0)  # starting guesses
UNDER_M = 0.5  # a fit this far below the floor is no flight (a hit or bounce inside)
# faint_and_near, set on match A only: blob mass (heatmap sum at the
# network's 512x288; it depends on the weights) and how far a line of
# sight runs in our court
FAINT_MASS = 9.0
NEAR_M = 8.0
CEILING_M = 10.0
BALL_M = 0.065  # padel ball diameter
NEAR_PX = 5.0  # our ball would look at least this wide: contrast is reliable
SOLID_CONTRAST = 100.0  # grey levels; real near balls on A and C >= 150


def _basis(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Path = p + a(t) v + b(t) g (down), linear drag with TAU_S."""
    e = 1 - np.exp(-t / TAU_S)
    return TAU_S * e, G * TAU_S * (t - TAU_S * e)


def _projection(KR: np.ndarray, Kt: np.ndarray, uv: np.ndarray, a: np.ndarray):
    """Residuals and their Jacobian for points P(x) = q(x) + a v, x = (q,
    v), q a 3-vector made from x[:3] (dq/dx[:3] the identity) and v =
    x[3:]: (image of P - uv) flattened, and its derivative, (2n, 6)."""

    def residuals(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = P @ KR.T + Kt
        z = np.maximum(c[:, 2], 1e-3)
        img = c[:, :2] / z[:, None]
        return (img - uv).ravel(), img, z

    def jacobian(img: np.ndarray, z: np.ndarray) -> np.ndarray:
        # d(c_k / z) / dP = (KR_k - (c_k / z) KR_2) / z, per point
        dP = (KR[None, :2, :] - img[:, :, None] * KR[None, 2:3, :]) / z[:, None, None]
        n = len(img)
        J = np.empty((n, 2, 6))
        J[:, :, :3] = dP
        J[:, :, 3:] = dP * a[:, None, None]
        return J.reshape(2 * n, 6)

    return residuals, jacobian


def fit_path(cam: Camera, t: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, float]:
    """Best 3D path through undistorted image points uv at times t (s):
    (n, 3) positions as (x, y, height) in court metres, and RMS in px."""
    t = t - t[0]
    a, b = _basis(t)
    KR = cam.K @ cam.R
    Kt = cam.K @ cam.t
    down = np.array([0.0, 0.0, 1.0])  # court z points down

    def path(x):
        return x[:3] + np.outer(a, x[3:]) + np.outer(b, down)

    project, jacobian = _projection(KR, Kt, uv, a)

    def residuals(x):
        return project(path(x))[0]

    def jac(x):
        return jacobian(*project(path(x))[1:])

    Kinv = np.linalg.inv(cam.K)
    C = -cam.R.T @ cam.t

    def ray(i):
        d = cam.R.T @ (Kinv @ np.r_[uv[i], 1.0])
        return d / np.linalg.norm(d)

    best = None
    span = max(t[-1], 1e-3)
    for d in DEPTHS_M:
        p0, p1 = C + ray(0) * d, C + ray(-1) * d
        s = least_squares(
            residuals, np.r_[p0, (p1 - p0) / span], jac=jac, method="lm", max_nfev=200
        )
        rms = float(np.sqrt(np.mean(s.fun**2)))
        if best is None or rms < best[0]:
            best = (rms, s.x)
    rms, x = best
    P = path(x)
    P[:, 2] *= -1
    return P, rms


def fit_inside(cam: Camera, t: np.ndarray, uv: np.ndarray) -> float:
    """RMS (px) of the best path through undistorted image points uv at
    times t (s) whose mean stays inside our court: within the walls'
    lines and MARGIN_M, between the floor and CEILING_M."""
    t = t - t[0]
    a, b = _basis(t)
    KR = cam.K @ cam.R
    Kt = cam.K @ cam.t
    down = np.array([0.0, 0.0, 1.0])  # court z points down
    ma, mb = a.mean(), b.mean()

    def path(x):
        p = x[:3] - ma * x[3:] - mb * down  # x[:3] is the mean position
        return p + np.outer(a, x[3:]) + np.outer(b, down)

    project, jacobian = _projection(KR, Kt, uv, a - ma)

    def residuals(x):
        return project(path(x))[0]

    def jac(x):
        return jacobian(*project(path(x))[1:])

    m, vmax = MARGIN_M, 60.0
    lo = np.array([-m, -m, -CEILING_M, -vmax, -vmax, -vmax])
    hi = np.array([WIDTH_M + m, LENGTH_M + m, 0.0, vmax, vmax, vmax])
    C = -cam.R.T @ cam.t
    d = cam.R.T @ (np.linalg.inv(cam.K) @ np.r_[uv.mean(axis=0), 1.0])
    d /= np.linalg.norm(d)
    best = np.inf
    for depth in DEPTHS_M:
        p = np.clip(C + d * depth, lo[:3] + 1e-3, hi[:3] - 1e-3)
        s = least_squares(
            residuals, np.r_[p, 0.0, 0.0, 0.0], jac=jac, bounds=(lo, hi), max_nfev=300
        )
        best = min(best, float(np.sqrt(np.mean(s.fun**2))))
    return best


def outside(cam: Camera, tr: Tracklet, fps: float) -> bool | None:
    """True if the tracklet flies outside our court, False if inside,
    None if it cannot be told."""
    n = len(tr.frames)
    if n < WINDOW:
        return None
    t = np.asarray(tr.frames, dtype=np.float64) / fps
    uv = cam.lens.undistort(np.asarray(tr.xy))
    ins = outs = 0
    for s in range(0, n - WINDOW + 1, STEP):
        sl = slice(s, s + WINDOW)
        if np.ptp(uv[sl], axis=0).max() < MIN_MOVE_PX:
            continue
        P, rms = fit_path(cam, t[sl], uv[sl])
        if rms > MAX_RMS_PX:
            continue
        x, y, h = P.mean(axis=0)
        if (
            abs(x - WIDTH_M / 2) > FAR_M
            or abs(y - LENGTH_M / 2) > FAR_M
            or abs(h) > FAR_M
        ):
            continue
        out = (
            x < -MARGIN_M
            or x > WIDTH_M + MARGIN_M
            or y < -MARGIN_M
            or y > LENGTH_M + MARGIN_M
        )
        if out and h < -UNDER_M:
            out = fit_inside(cam, t[sl], uv[sl]) > MAX_RMS_PX
        outs += bool(out)
        ins += not out
    if ins == outs == 0:
        return None
    return bool(outs > ins)


def faint_and_near(cam: Camera, tr: Tracklet) -> bool:
    """True if the tracklet is too faint for a ball as near as it would
    have to be to be in our court."""
    if not tr.mass or np.median(tr.mass) >= FAINT_MASS:
        return False
    return bool(np.median(cam.reach(np.asarray(tr.xy), CEILING_M)) < NEAR_M)


def ghost(cam: Camera, tr: Tracklet, near_px: float = NEAR_PX) -> bool:
    """True if the tracklet is see-through where our ball would be near
    and large (at least near_px wide): a reflection in the glass, not a
    ball."""
    c = np.asarray(tr.contrast, float)
    known = ~np.isnan(c)
    if known.sum() < 3:
        return False
    xy = np.asarray(tr.xy)[known]
    least = cam.f * BALL_M / np.maximum(cam.reach(xy, CEILING_M), 1e-3)
    return bool(np.median(least) >= near_px and np.median(c[known]) < SOLID_CONTRAST)
