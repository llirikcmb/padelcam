import itertools

import numpy as np

from padelcam.media import cuts

RNG = np.random.default_rng(0)
HALL = RNG.integers(60, 200, (270, 480)).astype(np.int16)  # textured, fixed


def scene(people):
    """The hall with dark bodies (x, y, w, h) on it, as a small frame."""
    im = HALL.copy()
    for x, y, w, h in people:
        im[y : y + h, x : x + w] = 10
    return im


def run(images):
    times = [k / 25 for k in range(len(images))]
    shares, spreads = [0.0], [0.0]
    for a, b in itertools.pairwise(images):
        share, spread = cuts.change(a, b)
        shares.append(share)
        spreads.append(spread)
    return cuts.find(times, shares, spreads)


def players(k):
    """Four bodies walking 1 px per frame."""
    return [
        (40 + k, 150, 30, 80),
        (300 + k, 160, 30, 80),
        (200, 60 + k, 14, 35),
        (100, 70, 14, 35),
    ]


def test_a_cut_is_where_bodies_jump():
    play = [scene(players(k)) for k in range(30)]
    moved = [
        scene([(x + 120, y - 40, w, h) for x, y, w, h in players(k)])
        for k in range(30, 60)
    ]
    found = run(play + moved)
    assert found == [30 / 25]


def test_play_and_a_camera_knock_are_not_cuts():
    play = [scene(players(k)) for k in range(60)]
    assert run(play) == []
    # the camera is knocked: the whole hall moves by 3 px for the rest
    knocked = play[:30] + [np.roll(im, 3, axis=1) for im in play[30:]]
    assert run(knocked) == []


def test_frame_starts_maps_cut_times_to_frames():
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    assert cuts.frame_starts(times, [0.4, 0.5, 9.0, 0.0]) == {2, 3}
