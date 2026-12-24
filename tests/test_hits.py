import pickle

import numpy as np
import pytest

from padelcam.ball.events import Event
from padelcam.files import Player
from padelcam.play import hits


def player(name, box, near, y=None):
    return Player(
        name, box, near, (5.0, y if y is not None else (15.0 if near else 5.0))
    )


def cand(t, near, formation=0.0):
    p = player("P1" if near else "P3", (0, 0, 10, 100), near)
    return hits.HitCandidate(
        Event(round(t * 25), 0.0, 0.0, None, None),
        round(t * 50),
        t,
        p,
        {"formation": formation},
    )


def test_the_smallest_box_at_the_ball_comes_first():
    near = player("P1", (500, 300, 700, 900), True)
    far = player("P3", (580, 280, 620, 360), False)
    away = player("P4", (100, 280, 140, 360), False)
    assert hits.at_ball([near, far, away], 600, 330) == [far, near]
    assert hits.hitter([near, far, away], 2000, 330) is None


def test_a_player_out_at_the_side_is_held_outside_the_picture():
    w, fps = 1920, 10.0
    frames = list(range(20))
    out_left = player("P1", (0, 500, 150, 900), True)  # cut by the left edge
    back = player("P1", (5, 520, 210, 940), True)
    inside = player("P2", (900, 500, 1100, 900), True)
    far = player("P3", (0, 200, 40, 300), False)  # far players are not held
    pos = {0: [out_left, inside, far], 15: [back, inside, far]}
    got = hits.fill_edges(pos, frames, fps, w)
    held = [p for p in got[5] if p.name == "P1"]
    assert len(held) == 1 and held[0].off
    x1, y1, x2, y2 = held[0].box
    assert (x1, x2, y2 - y1) == pytest.approx((-0.4 * 420, 0, 420))  # the taller box
    assert y2 == pytest.approx(900 + 40 * 5 / 15)
    assert all(p.name != "P3" for p in got[5])
    assert [p.name for p in hits.at_ball(got[5], 100, 600)] == [
        "P1"
    ]  # a ball at the edge
    # gone at one edge and back at the other, or for too long: not held
    across = {0: [out_left], 15: [player("P1", (1800, 500, 1920, 900), True)]}
    assert set(hits.fill_edges(across, frames, fps, w)) == {0, 15}
    late = {0: [out_left], 150: [back]}
    assert set(hits.fill_edges(late, list(range(151)), fps, w)) == {0, 150}


def test_serving_formation():
    server = player("P1", (0, 0, 1, 1), True, 18.0)
    mate = player("P2", (0, 0, 1, 1), True, 12.0)
    rcv = [
        player("P3", (0, 0, 1, 1), False, 1.0),
        player("P4", (0, 0, 1, 1), False, 2.0),
    ]
    assert hits.serving([server, mate, *rcv], "P1")
    assert not hits.serving([server, mate, *rcv], "P2")  # the partner is at the net
    rcv_at_net = [player("P3", (0, 0, 1, 1), False, 8.0), rcv[1]]
    assert not hits.serving([server, mate, *rcv_at_net], "P1")


def test_decoder_takes_alternating_chains_and_drops_lone_events():
    d = hits.Decoder(bias=-2.0, serve_start=1.0, other_start=3.0, same_side=2.0)
    rally = [
        cand(10.0, True, 1.0),
        cand(11.0, False),
        cand(12.1, True),
        cand(13.0, False),
    ]
    lone = cand(30.0, True)  # a ball knocked back between points
    cs = [*rally, lone]
    lo = np.array([0.0, -1.0, -1.0, -1.0, -0.5])
    assert hits.best_chain(cs, lo, d) == rally


def test_decoder_keeps_events_apart_and_prices_the_same_pair_twice():
    d = hits.Decoder(bias=-2.0, serve_start=0.0, other_start=0.0, same_side=2.0)
    a, close, b = cand(10.0, True), cand(10.2, False), cand(11.0, True)
    assert hits.best_chain([a, close], np.array([1.0, 1.0]), d) in ([a], [close])
    # same pair twice: worth it only if each is worth more than the price
    assert hits.best_chain([a, b], np.array([-1.5, -1.5]), d) in ([a], [b])
    assert hits.best_chain([a, b], np.array([1.0, 1.0]), d) == [a, b]


def test_targets_score_and_round_trip(tmp_path):
    cs = [cand(t, i % 2 == 0) for i, t in enumerate((1.0, 2.0, 3.05, 5.0))]
    for c in cs:
        c.features = {f: 0.5 for f in hits.FEATURES}
    y = hits.targets(cs, [1.1, 3.0, 9.0])
    assert y.tolist() == [1, 0, 1, 0]
    assert hits.score([cs[0], cs[2], cs[3]], [1.1, 3.0, 9.0]) == (2, 3, 3)
    hits.save(tmp_path / "c.jsonl", {"fps": 25.0}, cs)
    header, back = hits.load(tmp_path / "c.jsonl")
    assert header == {"fps": 25.0}
    assert [c.t for c in back] == [c.t for c in cs]
    assert np.allclose(hits.matrix(back), hits.matrix(cs))
    assert [c.hitter.near for c in back] == [c.hitter.near for c in cs]


def test_features_without_a_velocity_before():
    track = [None] * 10
    e = Event(5, 100.0, 100.0, None, (3.0, -4.0), "start")
    p = player("P1", (80, 60, 120, 140), True)
    (c,) = hits.candidates(
        [e],
        track,
        list(range(10)),
        [k / 25 for k in range(10)],
        {5: [p]},
        25.0,
        (1920, 1080),
    )
    f = c.features
    assert f["no_in"] == 1 and f["no_out"] == 0
    assert f["log_speed_in"] == 0 and f["cos"] == 0
    assert abs(f["horiz_out"] - 0.6) < 1e-6
    assert set(f) >= set(hits.FEATURES)


def test_models_files_from_before_padelcam_play_load(tmp_path):
    new = pickle.dumps({"video": (["rel_y"], None, hits.Decoder(bias=-2.0))}, 2)
    old = new.replace(b"cpadelcam.play.hits\nDecoder\n", b"cpadelcam.hits\nDecoder\n")
    assert old != new
    (tmp_path / "hits.pkl").write_bytes(old)
    m = hits.load_models(tmp_path / "hits.pkl")["video"]
    assert m.features == ["rel_y"] and m.decoder == hits.Decoder(bias=-2.0)
