import numpy as np

from padelcam import hits, pose, rallies
from padelcam.ball import events
from padelcam.ball.events import Event
from padelcam.ball.track import BallPoint


def cand(t, near=True):
    p = hits.Player("P1" if near else "P3", (0, 0, 10, 100), near)
    return hits.HitCandidate(Event(round(t * 25), 0.0, 0.0, None, None), 0, t, p, {})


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
    assert (
        r.start == 8.5
        and r.end == 12.0 + rallies.TAIL_S
        and r.end_by == rallies.BY_LAST_HIT
    )


def test_a_ball_left_at_the_net_ends_the_rally():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 18), 2.0, -5.0)
    a, b, late = cand(10.5), cand(11.5, False), cand(14.0)
    (r,) = rallies.assemble([a, b, late], t, lo, stops=[12.2])
    assert r.hits == [a, b] and r.end_by == rallies.BY_NET
    assert abs(r.end - (12.2 - rallies.NET_EARLY_S)) < 1e-9


def test_a_serve_after_a_ball_left_at_the_net_starts_the_next_rally():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 25), 2.0, -5.0)
    fault, pat, serve, back = cand(10.5), cand(13.0), cand(15.0), cand(16.5, False)
    serve.features.update(formation=1.0, serve_rise=1.0)
    first, second = rallies.assemble([fault, pat, serve, back], t, lo, stops=[11.5])
    assert first.hits == [fault] and first.end_by == rallies.BY_NET
    assert second.hits == [serve, back] and second.start == 15.0


def test_a_caught_ball_ends_the_rally_and_its_touches_are_dropped():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 25), 2.0, -5.0)
    a, b = cand(10.5), cand(11.5, False)
    at_catch, pat = cand(13.95), cand(14.5)  # the catch itself, a dead-ball touch
    serve, back = cand(17.0), cand(18.5, False)
    serve.features.update(formation=1.0, serve_rise=1.0)
    first, second = rallies.assemble(
        [a, b, at_catch, pat, serve, back], t, lo, catches=[14.0]
    )
    assert first.hits == [a, b] and first.end_by == rallies.BY_CATCH
    assert first.end == 14.0
    assert second.hits == [serve, back]


def test_one_touch_and_caught_is_no_rally():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 10) & (t < 14), 2.0, -5.0)
    assert rallies.assemble([cand(10.5)], t, lo, catches=[11.5]) == []
    serve = cand(10.5)
    serve.features.update(formation=1.0, serve_rise=1.0)
    (r,) = rallies.assemble([serve], t, lo, catches=[11.5])
    assert r.end_by == rallies.BY_CATCH and r.end == 11.5


def test_a_rally_ends_by_the_next_start():
    a = rallies.Rally(10.0, 14.0, [cand(10.0)], rallies.BY_LAST_HIT)
    b = rallies.Rally(13.5, 16.0, [cand(13.5)], rallies.BY_LAST_HIT)
    first, second = rallies.apart([a, b])
    assert first.end == 13.5 and second.end == 16.0


def test_net_stop_needs_the_ball_to_stay_at_the_net():
    fps = 25.0
    # straight at the net (metres as pixels), then lying there
    ys = [2 + 0.4 * k for k in range(21)] + [10.0 + 0.01 * k for k in range(15)]
    xs = [5.0 + 0.05 * k for k in range(21)] + [6.0] * 15
    track = [BallPoint(x, y, True, 0) for x, y in zip(xs, ys, strict=True)]
    times = [k / fps for k in range(len(track))]
    stops = events.net_stops(track, times, lambda xy: xy, fps)
    assert (
        stops and 20 / fps - 0.15 <= stops[0] <= times[-1]
    )  # at it or where it is lost
    # the same ball flying on over the net is no stop
    on = [BallPoint(5.0 + 0.05 * k, 2 + 0.4 * k, True, 0) for k in range(40)]
    assert (
        events.net_stops(
            on, times + [k / fps for k in range(36, 40)], lambda xy: xy, fps
        )
        == []
    )


def test_features_have_names_and_rows_per_sample():
    n = 40
    K = np.random.default_rng(0).uniform(0, 100, (n, 4, 17, 3)).astype(np.float32)
    B = np.tile(np.array([0, 0, 50, 100], np.float32), (n, 4, 1))
    XY = np.tile(np.array([5.0, 3.0], np.float32), (n, 4, 1))
    p = pose.Poses(np.arange(n) * 0.25, np.arange(n), K, B, XY, 0.25)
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
        rallies.Rally(10.1, 12.1, [], rallies.BY_LAST_HIT),
        rallies.Rally(20.0, 24.0, [], rallies.BY_LAST_HIT),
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
    """A server with the box (0, 0)-(10, 100), elbows at y 45, hitting
    at frame 0; `path`: the ball (x, y) in the frames after. Whether
    the ball flew off like a serve."""
    p = hits.Player("P1" if near else "P3", (0, 0, 10, 100), near)
    c = hits.HitCandidate(
        Event(0, 5.0, 40.0, None, None), 0, 0.0, p, {"formation": 1.0}
    )
    kp = np.zeros((17, 3))
    kp[[pose.L_ELBOW, pose.R_ELBOW]] = [5.0, 45.0, 0.9]
    c.pose = {p.name: {0: (kp, 100.0)}}
    track = [BallPoint(5.0, 40.0, True, 0)] + [BallPoint(*q, True, 0) for q in path]
    times = [k / fps for k in range(len(track))]
    reach, rise = hits.serve_flight(c, track, times)
    c.features.update(serve_reach=reach, serve_rise=rise)
    return rallies.served(c)


def test_a_near_serve_rises_above_the_elbows_a_bounce_does_not():
    up = [(5.0 + k, 40.0 - 4 * k) for k in range(1, 25)]  # up in the picture
    assert _serve(True, up)
    bounce = [(5.0, 40.0 + 6 * min(k, 12 - k)) for k in range(1, 12)]  # floor and back
    assert not _serve(True, bounce)
    # after the bounce the track jumps to something high up: not the ball
    jump = bounce + [(60.0, -60.0 + k) for k in range(10)]
    assert not _serve(True, jump)


def test_a_far_serve_gets_away_from_the_server():
    away = [(5.0 + 20 * k, 40.0 + 5 * k) for k in range(1, 25)]
    assert _serve(False, away)
    assert not _serve(False, [(5.0, 50.0)] * 24)


def test_a_lone_serve_is_a_rally_unless_one_follows_soon():
    t = np.arange(0, 40, 0.25)
    lo = np.where((t >= 20) & (t < 26), 2.0, -5.0)
    rally = [cand(20.5), cand(22.0, False)]
    fault, bounce, lead_up = cand(10.0), cand(14.0), cand(18.5)
    for c in (fault, bounce, lead_up):
        c.features["formation"] = 1.0
    chosen = [fault, bounce, lead_up, *rally]
    found = rallies.assemble(chosen, t, lo)
    out = rallies.lone_serves(found, chosen, [11.0], serve=lambda c: c is not bounce)
    assert [r.hits for r in out] == [[fault], [lead_up, *rally]]
    assert out[0].end_by == "net"
    assert abs(out[0].end - (11.0 - rallies.NET_EARLY_S)) < 1e-9


def test_a_rally_opens_after_a_server_stood_behind_the_line():
    """Players stand for a serve from 9.0 s to 12.0 s (P1 behind the
    service line, the receivers deep, P2 5 m from the net: the rules leave
    the partner free); before that they walk about. Touches at 5 and
    6 s are balls passed across between points; the serve at 11.5 s opens
    the rally."""
    n = 80
    t = np.arange(n) * 0.25
    XY = np.tile(
        np.array([[3.0, 15.0], [7.0, 15.0], [3.0, 5.0], [7.0, 5.0]], np.float32),
        (n, 1, 1),
    )
    serve = (t >= 9.0) & (t <= 12.0)
    XY[serve] = [[3.0, 18.0], [7.0, 15.0], [3.0, 2.0], [7.0, 2.0]]
    p = pose.Poses(
        t, np.arange(n), np.zeros((n, 4, 17, 3)), np.zeros((n, 4, 4)), XY, 0.25
    )
    assert rallies.servers(p)[serve, 0].all() and not rallies.servers(p)[~serve].any()
    passed, back, served, ret = (
        cand(5.0),
        cand(6.0, False),
        cand(11.5),
        cand(12.5, False),
    )
    r = rallies.Rally(5.0, 14.0, [passed, back, served, ret], rallies.BY_LAST_HIT)
    (out,) = rallies.after_serve([r], p)
    assert out.hits == [served, ret] and out.start == 11.5
    alone = rallies.Rally(5.0, 7.0, [passed, back], rallies.BY_LAST_HIT)
    assert rallies.after_serve([alone], p) == []
    # within OPEN_LOOK_S of the start of the poses nothing could be seen
    early = rallies.Rally(1.0, 3.0, [cand(1.0)], rallies.BY_LAST_HIT)
    assert rallies.after_serve([early], p) == [early]
