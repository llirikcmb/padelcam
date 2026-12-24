from padelcam.ball.events import END, Event
from padelcam.ball.track import BallPoint
from padelcam.files import Player
from padelcam.play import catches

FPS = 25.0
BOX = (100.0, 100.0, 140.0, 200.0)  # a player 100 px tall


def setup(n_before, after=()):
    """A ball flying in to the player's hands at (130, 150), followed for
    `n_before` frames, lost, then the points `after` (frame, x, y)."""
    track = [None] * 100
    for j in range(n_before):
        track[40 - n_before + 1 + j] = BallPoint(
            130.0 + 10 * (n_before - 1 - j), 150.0, True, 0
        )
    for k, x, y in after:
        track[k] = BallPoint(x, y, True, 0)
    frames = list(range(100))
    positions = {f: [Player("P1", BOX, True)] for f in frames}
    ev = Event(40, 130.0, 150.0, None, None, END)
    return [ev], track, frames, positions


def test_a_ball_followed_in_and_lost_at_the_hands_may_be_a_catch():
    evs, track, frames, pos = setup(15)
    (got,) = catches.candidates(evs, track, frames, pos, FPS, (1920, 1080))
    assert got[1].name == "P1"


def test_a_ball_that_appeared_at_the_player_is_no_catch():
    evs, track, frames, pos = setup(3)  # followed only 0.08 s
    assert catches.candidates(evs, track, frames, pos, FPS, (1920, 1080)) == []


def test_a_ball_that_flies_off_again_is_no_catch():
    evs, track, frames, pos = setup(15, [(50, 400.0, 150.0), (52, 600.0, 150.0)])
    assert catches.candidates(evs, track, frames, pos, FPS, (1920, 1080)) == []


def test_a_ball_lost_at_the_feet_is_no_catch():
    evs, track, frames, pos = setup(15)
    evs = [Event(40, 130.0, 195.0, None, None, END)]
    track[40] = BallPoint(130.0, 195.0, True, 0)
    assert catches.candidates(evs, track, frames, pos, FPS, (1920, 1080)) == []
