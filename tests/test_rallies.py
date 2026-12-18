import numpy as np

from padelcam import hits, rallies
from padelcam.ball.events import Event
from padelcam.ball.track import BallPoint


def cand(t, near=True):
    p = hits.Player("P1" if near else "P3", (0, 0, 10, 100), near)
    return hits.Candidate(Event(round(t * 25), 0.0, 0.0, None, None), 0, t, p, {})


def test_window_means_over_finite_samples():
    a = np.array([1.0, np.nan, 3.0, 5.0])
    w = rallies.window(a, -1, 0)
    np.testing.assert_allclose(w, [1.0, 1.0, 3.0, 4.0])
    assert np.isnan(rallies.window(a, 1, 1)[3])  # nothing after the end


def test_segments_bridge_short_dips_and_drop_short_stretches():
    t = np.arange(0, 20, 0.25)
    lo = np.full(len(t), -5.0)
    lo[(t >= 2) & (t < 5)] = 2  # a stretch with a dip at 5.0-5.25
    lo[(t >= 5.25) & (t < 8)] = 2
    lo[(t >= 12) & (t < 12.5)] = 2  # too short
    assert rallies.segments(t, lo) == [(2.0, 8.0)]


def test_rallies_take_hits_in_play_and_end_after_the_last():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 16), 2.0, -5.0)
    early, a, b, between = cand(8.5), cand(10.5, False), cand(12.0), cand(25.0)
    (r,) = rallies.assemble([early, a, b, between], t, lo)
    assert r.hits == [early, a, b]  # the serve comes before the players settle
    assert r.start == 8.5 and r.end == 12.0 + rallies.TAIL_S and r.end_by == "last hit"


def test_a_ball_left_at_the_net_ends_the_rally():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 18), 2.0, -5.0)
    a, b, late = cand(10.5), cand(11.5, False), cand(14.0)
    (r,) = rallies.assemble([a, b, late], t, lo, stops=[12.2])
    assert r.hits == [a, b] and r.end_by == "net"
    assert abs(r.end - (12.2 - rallies.NET_EARLY_S)) < 1e-9


def test_net_stop_needs_the_ball_to_stay_at_the_net():
    fps = 25.0
    # straight at the net (metres as pixels), then lying there
    ys = [2 + 0.4 * k for k in range(21)] + [10.0 + 0.01 * k for k in range(15)]
    xs = [5.0 + 0.05 * k for k in range(21)] + [6.0] * 15
    track = [BallPoint(x, y, "seen", 0) for x, y in zip(xs, ys, strict=True)]
    times = [k / fps for k in range(len(track))]
    stops = rallies.net_stops(track, times, lambda xy: xy, fps)
    assert (
        stops and 20 / fps - 0.15 <= stops[0] <= times[-1]
    )  # at it or where it is lost
    # the same ball flying on over the net is no stop
    on = [BallPoint(5.0 + 0.05 * k, 2 + 0.4 * k, "seen", 0) for k in range(40)]
    assert (
        rallies.net_stops(
            on, times + [k / fps for k in range(36, 40)], lambda xy: xy, fps
        )
        == []
    )


def test_features_have_names_and_rows_per_sample():
    n = 40
    K = np.random.default_rng(0).uniform(0, 100, (n, 4, 17, 3)).astype(np.float32)
    B = np.tile(np.array([0, 0, 50, 100], np.float32), (n, 4, 1))
    XY = np.tile(np.array([5.0, 3.0], np.float32), (n, 4, 1))
    p = rallies.Poses(np.arange(n) * 0.25, np.arange(n), K, B, XY, 0.25)
    X, names = rallies.features(p)
    assert X.shape == (n, len(names)) and len(set(names)) == len(names)


def test_score_against_labels(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text(
        "kind,frame,t\nhit,0,10.0\nhit,0,11.0\nend,0,12.5\n"
        "hit,0,20.0\nend,0,21.0\nhit,0,30.0\nend,0,31.0\nhit,0,58.0\n"
    )
    labelled = rallies.truth(f, 5.0, 60.0)
    assert [c for *_, c in labelled] == [False, False, False, True]
    found = [
        rallies.Rally(10.1, 12.1, [], "last hit"),
        rallies.Rally(20.0, 24.0, [], "last hit"),
    ]
    s = rallies.score(found, labelled)
    assert (s.judged, s.missed, s.start_ok, s.end_ok) == (2, 1, 2, 1)


def test_an_edit_cut_ends_a_rally():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 20), 2.0, -5.0)
    pat, a, b, c, d = (
        cand(11.0),
        cand(13.0),
        cand(14.0, False),
        cand(16.5),
        cand(17.5, False),
    )
    first, second = rallies.assemble([pat, a, b, c, d], t, lo, cuts=[16.0])
    assert first.hits == [pat, a, b] and first.end == 15.1
    assert second.hits == [c, d]  # the lead-in does not reach back over the cut


def _serve(near, path, fps=25.0):
    """A server at the box (0, 0)-(10, 100) hitting at frame 0; `path`:
    the ball (x, y) in the frames after, None where unseen."""
    p = hits.Player("P1" if near else "P3", (0, 0, 10, 100), near)
    c = hits.Candidate(Event(0, 5.0, 40.0, None, None), 0, 0.0, p, {"formation": 1.0})
    track = [BallPoint(5.0, 40.0, "seen", 0)] + [
        None if q is None else BallPoint(*q, "seen", 0) for q in path
    ]
    times = [k / fps for k in range(len(track))]
    K = np.zeros((1, 4, 17, 3))
    K[0, 0, [rallies.L_ELBOW, rallies.R_ELBOW]] = [5.0, 45.0, 0.9]  # elbows at y 45
    poses = rallies.Poses(np.array([0.0]), np.array([0]), K, np.zeros((1, 4, 4)),
                          np.zeros((1, 4, 2)), 0.25)  # fmt: skip
    return c, track, times, poses


def test_a_near_serve_rises_above_the_elbows_a_bounce_does_not():
    up = [(5.0 + k, 40.0 - 4 * k) for k in range(1, 25)]  # up in the picture
    assert rallies.serve_flight(*_serve(True, up))
    bounce = [(5.0, 40.0 + 6 * min(k, 12 - k)) for k in range(1, 12)]  # floor and back
    assert not rallies.serve_flight(*_serve(True, bounce))
    # after the bounce the track jumps to something high up: not the ball
    jump = bounce + [(60.0, -60.0 + k) for k in range(10)]
    assert not rallies.serve_flight(*_serve(True, jump))


def test_a_far_serve_gets_away_from_the_server():
    away = [(5.0 + 20 * k, 40.0 + 5 * k) for k in range(1, 25)]
    assert rallies.serve_flight(*_serve(False, away))
    assert not rallies.serve_flight(*_serve(False, [(5.0, 50.0)] * 24))


def test_a_lone_serve_is_a_rally_unless_one_follows_soon():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 20) & (t < 26), 2.0, -5.0)
    rally = [cand(20.5), cand(22.0, False)]
    fault, bounce, lead_up = cand(10.0), cand(14.0), cand(18.5)
    for c in (fault, bounce, lead_up):
        c.features["formation"] = 1.0
    chosen = [fault, bounce, lead_up, *rally]
    found = rallies.assemble(chosen, t, lo)
    out = rallies.lone_serves(found, chosen, lambda c: c is not bounce, stops=[11.0])
    assert [r.hits for r in out] == [[fault], [lead_up, *rally]]
    assert (
        out[0].end_by == "net" and abs(out[0].end - (11.0 - rallies.NET_EARLY_S)) < 1e-9
    )
