import numpy as np

from padelcam.ball.events import corners, events, gaps
from padelcam.ball.track import BallPoint

FPS = 25.0


def path(points, n):
    """A track of n frames: {k: (x, y)} seen, the rest unseen."""
    return [BallPoint(*points[k], "seen", 0) if k in points else None for k in range(n)]


def arc(k0, k1, p0, v, g=0.4):
    return {
        k: (p0[0] + v[0] * (k - k0), p0[1] + v[1] * (k - k0) + g * (k - k0) ** 2)
        for k in range(k0, k1)
    }


def test_a_hit_is_a_corner_and_one_arc_is_none():
    a = arc(0, 20, (100.0, 400.0), (6.0, -8.0))
    hit = a[19]
    b = arc(19, 40, hit, (-7.0, -10.0))
    tr = path({**a, **b}, 40)
    ks = corners(tr, FPS)
    assert len(ks) == 1 and abs(ks[0] - 19) <= 1
    assert corners(path(a, 20), FPS) == []
    (e,) = [e for e in events(tr, FPS) if e.kind == "corner"]
    assert e.v_in[0] > 0 > e.v_out[0]


def test_a_hit_hidden_in_a_gap_is_placed_inside_it():
    a = arc(0, 19, (100.0, 400.0), (8.0, -8.0), g=0.0)
    meet = (100.0 + 8 * 20, 400.0 - 8 * 20)  # where both lines meet, at frame 20
    b = {k: (meet[0] - 9.0 * (k - 20), meet[1] + 6.0 * (k - 20)) for k in range(22, 40)}
    tr = path({**a, **b}, 40)
    (e,) = [e for e in gaps(tr, FPS) if e.kind == "gap"]
    assert abs(e.k - 20) <= 1
    assert np.hypot(e.x - meet[0], e.y - meet[1]) < 10


def test_a_ball_only_hidden_in_flight_gives_no_gap_event():
    a = arc(0, 40, (100.0, 400.0), (6.0, -8.0))
    tr = path({k: p for k, p in a.items() if not 15 <= k < 22}, 40)
    assert [e for e in gaps(tr, FPS) if e.kind == "gap"] == []


def test_a_long_gap_ends_one_track_and_starts_another():
    a = arc(0, 10, (100.0, 400.0), (6.0, -8.0))
    b = arc(60, 70, (900.0, 300.0), (-5.0, 3.0))
    kinds = {(e.kind, e.k) for e in gaps(path({**a, **b}, 70), FPS)}
    assert ("end", 9) in kinds and ("start", 60) in kinds
    ends = [e for e in gaps(path({**a, **b}, 70), FPS) if e.kind == "end"]
    assert all(e.v_out is None and e.v_in is not None for e in ends)
