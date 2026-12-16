from padelcam.ball.carried import carried
from padelcam.ball.track import Tracklet


def walk(n=10):
    """A player walking right: box 100 x 200 px, 10 px per frame."""
    return {f: [(7, 500.0 + 10 * f, 300.0, 600.0 + 10 * f, 500.0)] for f in range(n)}


def test_a_ball_moving_with_the_player_is_carried():
    boxes = walk()
    t = Tracklet(0, list(range(10)), [(550.0 + 10 * f, 420.0) for f in range(10)])
    assert carried(t, list(range(10)), boxes) is True


def test_a_ball_flying_past_or_tossed_is_not():
    boxes = walk()
    past = Tracklet(0, list(range(10)), [(400.0 + 40 * f, 350.0) for f in range(10)])
    toss = Tracklet(
        1, list(range(10)), [(560.0 + 10 * f, 420.0 - 30 * f) for f in range(10)]
    )
    assert carried(past, list(range(10)), boxes) is False
    assert carried(toss, list(range(10)), boxes) is False


def test_no_boxes_no_answer():
    t = Tracklet(0, [0, 1, 2, 3], [(1.0, 1.0)] * 4)
    assert carried(t, [100, 101, 102, 103], walk()) is None
