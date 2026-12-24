import numpy as np

from padelcam.ball.foreign import MIN_RALLY_S, Picture, Play, Rules
from padelcam.ball.track import Tracklet
from padelcam.files import Player
from padelcam.geometry.camera import Camera
from padelcam.people.pose import L_WRIST, Poses
from tests.test_camera import synthetic

CAM = Camera.from_court(synthetic())
FPS = 25.0


def at(x, y, z=0.0):
    """Court metres (z up) to picture pixels."""
    return tuple(float(v) for v in CAM.project(np.array([[x, y, z]]))[0])


def poses(n=40, wrist=None):
    """Pose samples every 0.25 s, nobody posed; `wrist`: one player's
    left wrist there throughout, box 100 px tall."""
    t = np.arange(n) * 0.25
    K = np.full((n, 4, 17, 3), np.nan)
    B = np.full((n, 4, 4), np.nan)
    if wrist is not None:
        K[:, 0, L_WRIST] = (*wrist, 0.9)
        B[:, 0] = (wrist[0] - 30, wrist[1] - 50, wrist[0] + 30, wrist[1] + 50)
    return Poses(t, np.arange(n), K, B, np.full((n, 4, 2), np.nan), 0.25)


def rules(stretches=(), players=None, people=None, wrist=None, n=250):
    play = Play(list(stretches), players or {}, poses(wrist=wrist))
    return Rules(
        play, CAM, [i / FPS for i in range(n)], list(range(n)), people or {},
        (1920, 1080),
    )  # fmt: skip


def track(points, start=0, peak=0.4):
    return Tracklet(
        0, list(range(start, start + len(points))), list(points), [peak] * len(points)
    )


def behind_far_glass(start=0, n=8):
    """A small ball beyond the far wall, as the next court's is seen."""
    x0, y0 = at(4.0, -6.0, 1.0)
    return track([(x0 + 3 * k, y0 + 2 * k) for k in range(n)], start)


def test_the_picture_knows_our_court():
    pic = Picture(CAM)
    assert pic.inside(*at(5.0, 15.0)) and pic.near_half(*at(5.0, 15.0))
    assert pic.inside(*at(5.0, 5.0)) and not pic.near_half(*at(5.0, 5.0))
    assert not pic.inside(*at(5.0, -5.0))  # behind the far wall
    assert not pic.inside(*at(-4.0, 12.0))  # beyond a side wall


def test_a_weak_ball_outside_is_dropped_unless_at_our_hand():
    ball = behind_far_glass()
    assert rules(stretches=[(0.0, 10.0)]).weak(ball)
    assert not rules(stretches=[(0.0, 10.0)], wrist=ball.xy[0]).weak(ball)
    strong = behind_far_glass()
    strong.peak = [0.8] * len(strong.peak)
    assert not rules().weak(strong)
    x, y = at(5.0, 15.0)
    on_court = track([(x + 3 * k, y) for k in range(8)])
    assert not rules().weak(on_court)


def test_a_shoe_is_dropped_a_ball_bounced_off_the_foot_is_not():
    people = {f: [(3, 900.0, 600.0, 960.0, 800.0)] for f in range(20)}
    shoe = track([(905.0 + 5 * k, 780.0 + (k % 2)) for k in range(10)])
    assert rules(people=people).feet(shoe)
    kicked = track([(930.0, 790.0 - 30 * k) for k in range(10)])
    assert not rules(people=people).feet(kicked)


def test_a_ball_outside_between_rallies_is_dropped_unless_one_of_ours_has_it():
    ball = behind_far_glass(start=100)  # 4 s in
    assert rules(stretches=[(5.5, 9.0)]).pause(ball)  # a pause
    assert not rules(stretches=[(3.0, 9.0)]).pause(ball)  # a rally
    short = (4.2, 4.2 + MIN_RALLY_S - 0.1)  # a server bouncing the ball
    assert rules(stretches=[short]).pause(ball)
    x, y = ball.xy[-1]
    ours = {
        100 + k: [Player("P3", (x - 20, y - 10, x + 20, y + 90), False)]
        for k in range(8)
    }
    assert not rules(stretches=[(5.5, 9.0)], players=ours).pause(ball)


def test_a_ball_out_of_the_blind_zone_is_kept():
    """A lob from the top edge down into our near half, high over a side
    wall in the picture on the way."""
    x0, y1 = at(6.0, 15.0)
    lob = track([(x0, 10.0 + (y1 - 10.0) * k / 9) for k in range(10)], start=100)
    lob.xy[:5] = [(x0 + 400, y) for _, y in lob.xy[:5]]  # high up, over a side wall
    assert not rules(stretches=[(5.5, 9.0)]).pause(lob)
    lob.xy[0] = (lob.xy[0][0], 300.0)  # not from the top edge: no link seen
    assert rules(stretches=[(5.5, 9.0)]).pause(lob)


def test_a_see_through_ball_at_mid_range_is_a_reflection():
    from tests.test_flight import thrown

    mid = thrown(CAM, (5.0, 12.0, 1.0), (0.0, -1.0, 1.0), n=8)  # ours ~4 px wide
    mid.contrast = [50.0] * 8
    assert rules().see_through(mid)
    mid.contrast = [150.0] * 8
    assert not rules().see_through(mid)
    far = thrown(CAM, (5.0, 4.0, 1.0), (0.0, 1.0, 1.0), n=8)  # under 3 px: not told
    far.contrast = [50.0] * 8
    assert not rules().see_through(far)


def bounced(x, y, start=0, n=11):
    """Down to (x, y) in the picture and back up, 3 px a frame, drifting right."""
    mid = n // 2
    return track([(x + 2 * k, y - 3 * abs(k - mid)) for k in range(n)], start)


def test_a_bounce_beyond_the_far_wall_is_another_courts_ball():
    behind = at(4.0, -4.0)
    assert rules().bounce(bounced(*behind))
    assert not rules().bounce(bounced(*at(4.0, 4.0)))  # on our floor
    top = bounced(*behind)
    top.xy = [(x, 2 * behind[1] - y) for x, y in top.xy]  # the top of an arc
    assert not rules().bounce(top)
    jumped = bounced(*behind)
    jumped.xy[6] = (jumped.xy[6][0] + 40.0, jumped.xy[6][1])  # a step off the path
    assert not rules().bounce(jumped)
    x, y = behind
    ours = {
        k: [Player("P1", (x - 20, y - 60, x + 20, y + 40), False)] for k in range(11)
    }
    assert not rules(players=ours).bounce(bounced(*behind))  # our far player's racket


def test_a_bounce_cut_in_two_by_the_tracker_is_still_a_bounce():
    whole = bounced(*at(4.0, -4.0), start=10)
    falls = track(whole.xy[:6], start=10)
    rises = track(whole.xy[7:], start=17)  # the frame after the turn missing
    rises.id = 1
    r = rules()
    assert not r.bounce(falls) and not r.bounce(rises)  # each alone: no turn
    r = Rules(r.play, CAM, r.times, r.frame_of, {}, r.size, [falls, rises])
    assert r.bounce(falls) and r.bounce(rises)
    late = track(whole.xy[7:], start=30)  # 0.8 s later: not one path
    late.id = 1
    r = Rules(r.play, CAM, r.times, r.frame_of, {}, r.size, [falls, late])
    assert not r.bounce(falls)
