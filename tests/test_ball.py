import numpy as np
import torch

from padelcam.ball import detect, track


class EchoNet(torch.nn.Module):
    """Heatmap j = the red channel of input frame j: tells which frame a
    heatmap came from."""

    def forward(self, x):
        return x[:, 0::3]


def detector():
    d = detect.BallDetector.__new__(detect.BallDetector)
    d.device = torch.device("cpu")
    d.net, d.half, d.threshold, d.stride = EchoNet(), False, 0.5, 1
    d._norm = (torch.zeros(3, 1, 1), torch.ones(3, 1, 1))
    return d


def test_every_frame_gets_its_own_heatmaps():
    for n in (1, 2, 3, 7):
        images = [np.full((90, 160, 3), (0, 0, 10 * k), np.uint8) for k in range(n)]
        hms = list(detector().heatmaps(images))
        assert len(hms) == n
        for k, hm in enumerate(hms):
            assert np.allclose(hm, 1 / (1 + np.exp(-10 * k / 255)), atol=1e-4)


def test_a_stride_runs_fewer_windows_and_still_covers_every_frame():
    for stride in (1, 2, 3):
        for n in (1, 2, 3, 4, 7, 8):
            d = detector()
            d.stride, calls = stride, []
            net = d.net
            d.net = lambda x, net=net, calls=calls: calls.append(1) or net(x)
            images = [np.full((90, 160, 3), (0, 0, 10 * k), np.uint8) for k in range(n)]
            hms = list(d.heatmaps(images))
            assert len(hms) == n
            for k, hm in enumerate(hms):
                assert np.allclose(hm, 1 / (1 + np.exp(-10 * k / 255)), atol=1e-4)
            if stride == 1:
                assert len(calls) == n + 2
            if stride == 3:
                assert len(calls) == -(-n // 3)


def test_blobs_are_weighted_centres():
    hm = np.zeros((288, 512), np.float32)
    hm[100, 200:203] = [0.6, 0.9, 0.6]
    hm[10, 10] = 0.55
    got = sorted(detect.blobs(hm, 0.5), key=lambda b: -b[2])
    assert len(got) == 2
    x, y, mass, peak = got[0]
    assert np.allclose((x, y, peak), (201.0, 100.0, 0.9)) and mass > 2


def flight(n=40, fps=25.0):
    """A lob in pixels: a parabola across the frame."""
    t = np.arange(n) / fps
    return 300 + 600 * t, 700 - 900 * t + 1100 * t**2


def test_the_flight_is_chosen_over_clutter_and_a_lamp():
    xs, ys = flight()
    rng = np.random.default_rng(1)
    cands = []
    for i in range(len(xs)):
        cs = [(1500.0, 80.0, 3.0, 0.9)]  # a lamp, never moves
        if i not in (12, 13, 14):  # hidden behind a player for 3 frames
            cs.append((xs[i], ys[i], 3.0, 0.8))
        if i % 5 == 0:  # flickers elsewhere
            cs.append((rng.uniform(0, 1900), rng.uniform(0, 1000), 1.0, 0.55))
        cands.append(cs)
    pts = track.ball_track(cands, 25.0)
    for i, p in enumerate(pts):
        assert p is not None
        assert abs(p.x - xs[i]) < 3 and abs(p.y - ys[i]) < 3
        assert p.seen == (i not in (12, 13, 14))


def test_a_gap_over_a_bounce_is_left_empty():
    """Down to the floor and up again, the bounce itself unseen: a line
    across it would put the ball above the floor where it never was."""
    cands = []
    for i in range(30):
        x, y = 400.0 + 15 * i, 300.0 + 25 * (15 - abs(i - 15))
        cands.append([] if i in (14, 15, 16) else [(x, y, 3.0, 0.8)])
    pts = track.ball_track(cands, 25.0)
    assert all(pts[i] is None for i in (14, 15, 16))
    assert all(pts[i] is not None for i in (10, 13, 17, 20))


def test_long_gaps_are_not_filled_and_two_flights_do_not_merge():
    xs, ys = flight(20)
    cands = [[(x, y, 3.0, 0.8)] for x, y in zip(xs, ys, strict=True)]
    cands += [[] for _ in range(20)]  # 0.8 s with no ball
    cands += [[(1600 - 20.0 * k, 300.0 + 5 * k, 3.0, 0.8)] for k in range(10)]
    pts = track.ball_track(cands, 25.0)
    assert all(p is None for p in pts[20:40])
    ids = {p.tracklet for p in pts if p is not None}
    assert len(ids) == 2


def test_a_stronger_ball_takes_over_from_a_longer_one():
    """A ball of the next court drifts in view for 60 frames; the served
    ball flies for 20 of them with surer peaks. The long one no longer
    hides the short one: the ball is the served one while it flies."""
    xs, ys = flight(20)
    cands = []
    for i in range(60):
        cs = [(100.0 + 5 * i, 400.0 + 2 * i, 2.0, 0.7)]
        if 20 <= i < 40:
            cs.append((xs[i - 20], ys[i - 20], 3.0, 0.9))
        cands.append(cs)
    pts = track.ball_track(cands, 25.0)
    for i in range(20, 40):
        assert abs(pts[i].x - xs[i - 20]) < 3
    assert abs(pts[5].x - 125.0) < 3 and abs(pts[50].x - 350.0) < 3


def test_the_ball_does_not_jump_to_another_faster_than_it_flies():
    """Ours flies until it is hidden behind a player (frame 20); a weaker
    ball of the next court, far across the picture, starts a frame
    before. Taking it would mean a 900 px jump in a frame."""
    cands = []
    for i in range(30):
        cs = [(1100.0 + 5 * i, 300.0 + 3 * i, 3.0, 0.8)] if i <= 20 else []
        if i >= 19:
            cs.append((300.0 + 3 * (i - 19), 350.0, 1.0, 0.45))
        cands.append(cs)
    pts = track.ball_track(cands, 25.0)
    assert all(abs(pts[i].x - (1100 + 5 * i)) < 3 for i in range(21))
    assert all(p is None for p in pts[21:])


def test_the_ball_does_not_arrive_faster_than_the_faint_one_then_moves(monkeypatch):
    """Ours flies until a player catches it (frame 20). Four frames on, a
    faint thing 300 px off creeps 3 px a frame: a shoe behind the far
    glass. The ball would have had to fly 75 px a frame to get there and
    then stop dead."""
    cands = []
    for i in range(32):
        cs = [(1100.0 + 5 * i, 300.0 + 3 * i, 3.0, 0.8)] if i <= 20 else []
        if 24 <= i < 30:
            cs.append((900.0 + 3 * (i - 24), 150.0, 1.0, 0.5))
        cands.append(cs)
    pts = track.ball_track(cands, 25.0)
    assert all(abs(pts[i].x - (1100 + 5 * i)) < 3 for i in range(21))
    assert all(p is None for p in pts[21:])
    monkeypatch.setattr(track, "ARRIVE_ROUNDS", 0)
    assert track.ball_track(cands, 25.0)[26] is not None


def test_score_counts_found_and_false():
    from padelcam.ball.evaluate import Label, score

    labels = {
        1: Label(100.0, 100.0, 1),  # found
        2: Label(100.0, 100.0, 1),  # reported 30 px off: a miss and a false
        3: Label(None, None, 0),  # a ball where there is none
        4: Label(None, None, 0),  # nothing, rightly
        5: Label(None, None, 2),  # not placeable: left out
        6: Label(50.0, 50.0, 1),  # missed
    }
    pts = {
        1: (104.0, 103.0),
        2: (130.0, 100.0),
        3: (1.0, 1.0),
        4: None,
        5: (9.0, 9.0),
        6: None,
    }
    s = score(pts, labels)
    assert (s.visible, s.found, s.reported, s.false) == (3, 1, 3, 2)
    assert s.median_px == 5.0


def test_carried_still_and_second_balls():
    from padelcam.ball.evaluate import CARRIED, FREE, STILL, Label, score

    labels = {
        1: Label(100.0, 100.0, CARRIED),  # a report on a carried ball is false
        2: Label(100.0, 100.0, STILL),  # on a still one, neither way
        3: Label(100.0, 100.0, STILL),  # but a report elsewhere is false
        4: Label(100.0, 100.0, FREE, 300.0, 300.0, FREE),  # the second ball: found
        5: Label(100.0, 100.0, FREE, 300.0, 300.0, STILL),  # a still second
    }
    pts = {
        1: (100.0, 100.0),
        2: (102.0, 100.0),
        3: (500.0, 100.0),
        4: (300.0, 300.0),
        5: (300.0, 300.0),
    }
    s = score(pts, labels)
    assert (s.visible, s.found, s.reported, s.false) == (2, 1, 3, 2)


def test_every_label_gives_three_windows():
    from padelcam.ball.evaluate import Label
    from padelcam.ball.train import samples

    index = list(range(100, 120, 2))  # ten processed frames, step 2
    labels = {
        104: Label(960.0, 540.0, 1),
        100: Label(None, None, 0),
        110: Label(None, None, 2),
    }
    got = samples(index, labels, (3.75, 3.75))
    at_104 = [s for s in got if s.xy is not None]
    assert sorted((s.start, s.pos) for s in at_104) == [(0, 2), (1, 1), (2, 0)]
    assert at_104[0].xy == (256.0, 144.0)
    assert [(s.start, s.pos) for s in got if s.xy is None] == [(0, 0)]  # 100 is first
