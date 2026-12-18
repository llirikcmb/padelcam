"""Automatic refinement of a court calibration from the court itself.

A rough calibration (a few clicked points, up to about 30 px off) is
enough to know where each court feature should be. `fit` then measures the
features on a clean plate of the court and solves for the lens and the
homography together:

- Clean plate (`clean_plate`): the per-pixel median of frames spread over
  the recording. Players and the ball move, the court does not, so they
  vanish and stop hiding lines.
- Features (`FEATURES`): the painted lines (both service lines, the centre
  line), the floor edges along the walls, where the blue turf meets the
  glass or the wall base, and the bottom edge of the net. For each, the
  image is sampled along short profiles across the predicted position: a
  white line is the brightest run nearest the prediction, a wall edge the
  nearest strong step from blue (inside) to not blue (outside).
- Solve: least squares over k1, k2 (optionally the distortion centre) and
  the 8 free homography entries. The residual of a sample is its distance,
  in undistorted pixels, from the straight image of its court line, so
  curvature pins the lens and position pins the homography. A robust loss
  discounts what the profiles got wrong (a bag on the line, a reflection),
  and the corridor narrows over three rounds as the model improves.

The result is handed back as named points (`KNOWN_POINTS` projected through
the model, those inside the frame) plus the lens, so the editor and the
pipeline see an ordinary calibration. The per-feature RMS is the quality
report; the same measurement on a later frame with the model held fixed
(`measure`) is the drift check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from padelcam import court, video
from padelcam.court import Homography
from padelcam.lens import Lens

# Feature.kind
LINE = "line"  # a painted white line, found as a white run across it
EDGE = "edge"  # where the blue floor meets a wall or the net, found as a step


@dataclass(frozen=True)
class Feature:
    """A court feature to look for: a straight piece of line or edge."""

    kind: str  # LINE or EDGE
    a: tuple[float, float]  # segment in court metres
    b: tuple[float, float]
    inside: tuple[float, float] = (0.0, 0.0)  # unit vector into the court
    weight: float = 1.0  # edges are softer than paint


W, L = court.WIDTH_M, court.LENGTH_M
FEATURES = {
    "service_far": Feature(LINE, (0.0, court.SERVICE_FAR_Y), (W, court.SERVICE_FAR_Y)),
    "service_near": Feature(
        LINE, (0.0, court.SERVICE_NEAR_Y), (W, court.SERVICE_NEAR_Y)
    ),
    "centre": Feature(
        LINE, (W / 2, court.SERVICE_FAR_Y), (W / 2, court.SERVICE_NEAR_Y)
    ),
    "wall_left": Feature(EDGE, (0.0, 0.0), (0.0, L), (1.0, 0.0), 0.5),
    "wall_right": Feature(EDGE, (W, 0.0), (W, L), (-1.0, 0.0), 0.5),
    "wall_far": Feature(EDGE, (0.0, 0.0), (W, 0.0), (0.0, 1.0), 0.5),
    "wall_near": Feature(EDGE, (0.0, L), (W, L), (0.0, -1.0), 0.5),
    # Where the net mesh meets the floor, seen from the camera's side: blue
    # turf in front, the dark mesh behind. The one direct measurement in
    # the middle of the court; without it the net's position is
    # interpolated through the lens model, which the lines leave loose
    # along the court (match A: 5 px, about 0.3 m, at the net). A net that
    # hangs a few centimetres above the floor shifts it by a pixel or two.
    "net": Feature(EDGE, (0.0, court.NET_Y), (W, court.NET_Y), (0.0, 1.0), 0.5),
}
DEFAULT_FEATURES = list(FEATURES)

TRIM_M = 0.4  # keep away from corners, line ends and junctions
# Where painted lines cross: a profile across the service line at the T
# also runs down the centre line, and the merged run is off centre.
JUNCTIONS = np.array([court.CENTRE_POINTS["t_far"], court.CENTRE_POINTS["t_near"]])
SAMPLES = 160  # profiles per feature (before dropping those off frame)
# White line above the local floor, in min(B, G, R) units. A 5 cm line 25 m
# away is under 2 px and blurred into the turf: match C's far service line
# stands only about 45 above the floor, the net tape next to it 120.
LINE_CONTRAST = 25.0
EDGE_STEP = 35.0  # blue-minus-red drop across a wall edge
INSIDE_BLUE = 40.0  # blue-minus-red the turf must have inside the edge
ROUNDS = (40, 20, 10)  # half-width of the search corridor per round, px
LOSS_SCALE = 2.0  # px; residuals beyond this count less and less


def clean_plate(path, n: int = 15, start_s: float = 0.0, end_s: float | None = None):
    """Per-pixel median of `n` frames spread between start and end."""
    info = video.probe(path)
    end = info.duration_s - 1 if end_s is None else end_s
    frames = [video.still(path, t) for t in np.linspace(start_s, end, n)]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


@dataclass
class Samples:
    """Measured raw-pixel positions of court features."""

    xy: np.ndarray  # (n, 2) raw pixels
    feature: np.ndarray  # (n,) index into `names`
    names: list[str]

    @classmethod
    def empty(cls, names: list[str]) -> Samples:
        return cls(np.zeros((0, 2)), np.zeros(0, int), names)


def _predict(feat: Feature, hom: Homography, lens: Lens, n: int):
    """Raw-pixel points along the feature, unit normals (pointing outside
    for edges), and a mask of usable ones."""
    a, b = np.array(feat.a), np.array(feat.b)
    length = float(np.hypot(*(b - a)))
    d = (b - a) / length
    t = np.linspace(TRIM_M, length - TRIM_M, n)[:, None]
    pts = a + t * d
    if feat.kind == LINE:
        dj = np.linalg.norm(pts[:, None, :] - JUNCTIONS[None], axis=2).min(axis=1)
        pts = pts[dj > TRIM_M]
    p = lens.distort(hom.to_pixels(pts))
    p2 = lens.distort(hom.to_pixels(pts + 0.05 * d))
    tan = p2 - p
    nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    if feat.kind == EDGE:
        pin = lens.distort(hom.to_pixels(pts + 0.3 * np.array(feat.inside)))
        flip = np.sum(nrm * (pin - p), axis=1) > 0  # normal points inside: flip
        nrm[flip] *= -1
    ok = np.isfinite(p).all(axis=1) & np.isfinite(nrm).all(axis=1)
    return p, nrm, ok


def _profiles(img: np.ndarray, p: np.ndarray, nrm: np.ndarray, half: int):
    """Image values along the normal through each predicted point, `half` px either
    side."""
    s = np.arange(-half, half + 1, dtype=np.float32)
    mx = (p[:, None, 0] + s[None, :] * nrm[:, None, 0]).astype(np.float32)
    my = (p[:, None, 1] + s[None, :] * nrm[:, None, 1]).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _find_line(prof: np.ndarray, half: int) -> float | None:
    """Offset of the white run nearest the centre of a profile; None when
    there is none, or when a second run is about as near (from a low
    camera the net's top tape lies a few pixels from the far service line,
    and a guess between the two is worse than no sample)."""
    # no smoothing: the clean plate is a median already, and smoothing
    # halves the peak of a line that is only a pixel or two wide
    c = prof - np.median(prof)
    above = c > LINE_CONTRAST
    if not above.any():
        return None
    idx = np.flatnonzero(above)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    s = np.arange(len(prof)) - half
    centres = []
    for r in runs:
        if len(r) > max(8, half):  # a wide bright blob is not a line
            continue
        w = c[r]
        centres.append(float(np.sum(s[r] * w) / np.sum(w)))
    if not centres:
        return None
    centres.sort(key=abs)
    if len(centres) > 1 and abs(centres[1]) < 2 * abs(centres[0]) + 3:
        return None
    return centres[0]


def _find_edge(prof: np.ndarray, half: int) -> float | None:
    """Offset of the blue -> not-blue step nearest the centre; the profile
    runs from inside (negative offsets) to outside."""
    k = 3
    n = len(prof)
    if n < 2 * k + 3:
        return None
    cs = np.r_[0.0, np.cumsum(prof)]
    i = np.arange(k, n - k)
    inside = (cs[i] - cs[i - k]) / k  # prof[i-k .. i-1]
    outside = (cs[i + 1 + k] - cs[i + 1]) / k  # prof[i+1 .. i+k]: step at i
    drop = inside - outside
    cand = (drop > EDGE_STEP) & (inside > INSIDE_BLUE)
    if not cand.any():
        return None
    peaks = [
        j
        for j in np.flatnonzero(cand)
        if (j == 0 or drop[j] >= drop[j - 1])
        and (j == len(drop) - 1 or drop[j] >= drop[j + 1])
    ]
    if not peaks:
        return None
    j = min(peaks, key=lambda j: abs(i[j] - half))
    off = 0.0
    if 0 < j < len(drop) - 1:
        y0, y1, y2 = drop[j - 1], drop[j], drop[j + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            off = 0.5 * (y0 - y2) / den
    return float(i[j] + off - half)


def sample(
    img: np.ndarray,
    hom: Homography,
    lens: Lens,
    half: int,
    names: list[str] | None = None,
) -> Samples:
    """Measure every feature in `names` (all by default) on a BGR image,
    searching `half` px either side of where the model puts it."""
    names = DEFAULT_FEATURES if names is None else names
    h, w = img.shape[:2]
    bgr = img.astype(np.float32)
    white = bgr.min(axis=2)
    blue = bgr[:, :, 0] - bgr[:, :, 2]
    xy, fid = [], []
    for k, name in enumerate(names):
        feat = FEATURES[name]
        p, nrm, ok = _predict(feat, hom, lens, SAMPLES)
        inside = ok & (p[:, 0] >= half) & (p[:, 0] < w - half)
        inside &= (p[:, 1] >= half) & (p[:, 1] < h - half)
        if inside.sum() < 5:
            continue
        p, nrm = p[inside], nrm[inside]
        profs = _profiles(white if feat.kind == LINE else blue, p, nrm, half)
        find = _find_line if feat.kind == LINE else _find_edge
        for pi, ni, prof in zip(p, nrm, profs):
            off = find(prof, half)
            if off is not None:
                xy.append(pi + off * ni)
                fid.append(k)
    if not xy:
        return Samples.empty(names)
    return Samples(np.array(xy), np.array(fid), names)


def _court_lines(names: list[str]) -> np.ndarray:
    """Each named feature's line in court metres, homogeneous."""
    out = []
    for n in names:
        f = FEATURES[n]
        out.append(np.cross([*f.a, 1.0], [*f.b, 1.0]))
    return np.array(out, float)


def residuals(s: Samples, hom: Homography, lens: Lens) -> np.ndarray:
    """Signed distance of each sample from the straight image of its court
    line, in undistorted pixels."""
    if len(s.xy) == 0:
        return np.zeros(0)
    und = lens.undistort(s.xy)
    li = (np.linalg.inv(hom.H).T @ _court_lines(s.names).T).T[s.feature]
    return (li[:, 0] * und[:, 0] + li[:, 1] * und[:, 1] + li[:, 2]) / np.hypot(
        li[:, 0], li[:, 1]
    )


@dataclass
class FitResult:
    """The fitted homography and lens, the samples they were fitted to and a report per
    feature."""

    hom: Homography
    lens: Lens
    samples: Samples
    report: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def rms(self) -> float:
        r = residuals(self.samples, self.hom, self.lens)
        r = r[np.abs(r) < 10]
        return float(np.sqrt(np.mean(r**2))) if len(r) else float("nan")


def report(s: Samples, hom: Homography, lens: Lens, inlier_px: float = 10.0):
    """Per feature: samples found, share within `inlier_px`, RMS of those."""
    r = residuals(s, hom, lens)
    out = {}
    for k, name in enumerate(s.names):
        rk = r[s.feature == k]
        if len(rk) == 0:
            continue
        good = np.abs(rk) < inlier_px
        rms = float(np.sqrt(np.mean(rk[good] ** 2))) if good.any() else float("nan")
        out[name] = {"n": len(rk), "inliers": float(good.mean()), "rms_px": rms}
    return out


def _unpack(theta, frame_size, free_centre):
    """Lens and homography from the solver's parameter vector."""
    w, h = frame_size
    k1, k2 = theta[0], theta[1]
    cx, cy = (w / 2 + theta[2], h / 2 + theta[3]) if free_centre else (w / 2, h / 2)
    H = np.append(theta[4:], 1.0).reshape(3, 3)
    return Lens(k1, k2, cx, cy, float(w)), Homography(H)


def _solve(s: Samples, hom: Homography, lens: Lens, frame_size, fix_lens, free_centre):
    """Least-squares fit of lens and homography to the samples, from the given start."""
    w, h = frame_size
    H0 = hom.H / hom.H[2, 2]
    theta0 = np.r_[lens.k1, lens.k2, lens.cx - w / 2, lens.cy - h / 2, H0.ravel()[:8]]
    weights = np.array([FEATURES[n].weight for n in s.names])[s.feature]

    def fun(theta):
        if fix_lens:
            theta = np.r_[theta0[:4], theta[4:]]
        ln, hm = _unpack(theta, frame_size, free_centre)
        r = residuals(s, hm, ln) * weights
        # Weak priors: each counts like one sample a pixel off when k moves
        # by 0.3 or the centre by 30 px, so they only matter when the lines
        # cannot tell (a short view, a straight lens).
        prior = [theta[0] / 0.3, theta[1] / 0.3, theta[2] / 30.0, theta[3] / 30.0]
        return np.r_[r, prior]

    res = least_squares(fun, theta0, loss="soft_l1", f_scale=LOSS_SCALE, x_scale="jac")
    theta = np.r_[theta0[:4], res.x[4:]] if fix_lens else res.x
    return _unpack(theta, frame_size, free_centre)


def fit(
    img: np.ndarray,
    hom: Homography,
    lens: Lens,
    names: list[str] | None = None,
    fix_lens: bool = False,
    free_centre: bool = False,
    rounds: tuple[int, ...] = ROUNDS,
) -> FitResult:
    """Refine `hom` and `lens` on a clean plate; see the module docstring."""
    frame_size = (img.shape[1], img.shape[0])
    s = Samples.empty(names or DEFAULT_FEATURES)
    for half in rounds:
        s = sample(img, hom, lens, half, names)
        if len(s.xy) < 20:
            raise ValueError(
                f"found only {len(s.xy)} feature samples within {half} px: "
                "the starting calibration is too far off"
            )
        lens, hom = _solve(s, hom, lens, frame_size, fix_lens, free_centre)
    s = sample(img, hom, lens, rounds[-1], names)
    return FitResult(hom, lens, s, report(s, hom, lens))


def points_in_frame(
    hom: Homography, lens: Lens, frame_size: tuple[int, int], margin: float = 2.0
) -> dict[str, tuple[float, float]]:
    """KNOWN_POINTS projected through the model, those inside the frame."""
    w, h = frame_size
    out = {}
    for name, xy in court.KNOWN_POINTS.items():
        x, y = lens.distort(hom.to_pixels(np.array([xy])))[0]
        if np.isfinite(x) and margin <= x <= w - margin and margin <= y <= h - margin:
            out[name] = (round(float(x), 1), round(float(y), 1))
    return out


def draw(img: np.ndarray, res: FitResult) -> np.ndarray:
    """Clean plate with the fitted court lines and the samples, green when
    within 3 px of their line, red otherwise."""
    out = img.copy()
    t = np.linspace(0, 1, 200)[:, None]
    for a, b in court.LINES.values():
        seg = np.array(a) + (np.array(b) - np.array(a)) * t
        px = res.lens.distort(res.hom.to_pixels(seg))
        px = px[np.isfinite(px).all(axis=1)].round().astype(np.int32)
        if len(px) > 1:
            cv2.polylines(
                out, [px.reshape(-1, 1, 2)], False, (0, 255, 255), 1, cv2.LINE_AA
            )
    r = residuals(res.samples, res.hom, res.lens)
    for (x, y), ri in zip(res.samples.xy, r):
        color = (0, 220, 0) if abs(ri) < 3 else (0, 0, 255)
        cv2.circle(out, (round(x), round(y)), 2, color, -1)
    return out
