import numpy as np

from padelcam.people import serves
from padelcam.people.detect.base import Track
from padelcam.people.players import Candidate, Foot


def cand(tid, xy):
    return Candidate(
        Track(tid, "person", 0.9, (0, 0, 10, 30), None), Foot((0, 0), xy, ""), True
    )


def frames(script, fps=10):
    """script: list of (t0, t1, {label: (track, (x, y))})."""
    out = []
    for t0, t1, who in script:
        for t in np.arange(t0, t1, 1 / fps):
            out.append(
                (
                    round(float(t), 3),
                    {lab: cand(tid, xy) for lab, (tid, xy) in who.items()},
                )
            )
    return out


# the near pair serves: server behind the service line, partner at the net,
# far receivers deep, one each side
SERVE_NEAR = {
    "P1": (1, (6.0, 18.0)),
    "P2": (2, (3.0, 13.5)),
    "P3": (3, (2.0, 1.5)),
    "P4": (4, (8.0, 1.5)),
}
RALLY = {
    "P1": (1, (5.0, 15.0)),
    "P2": (2, (3.0, 15.0)),
    "P3": (3, (3.0, 5.0)),
    "P4": (4, (7.0, 5.0)),
}


def test_a_still_formation_is_a_serve_and_a_rally_is_not():
    fr = frames([(0, 2, SERVE_NEAR), (2, 6, RALLY)])
    found = serves.detect(fr)
    assert len(found) == 1
    sv = found[0]
    assert sv.near and sv.server == 1 and sv.mate == 2
    assert abs(sv.t - 1.9) < 0.15


def test_receiver_sides_are_their_own():
    # far receivers face the camera: the one at large x is on their left
    sv = serves.detect(frames([(0, 2, SERVE_NEAR), (2, 6, RALLY)]))[0]
    assert (sv.rcv_left, sv.rcv_right) == (4, 3)
    # the far pair serving to the near pair: near receivers' left is small x
    far = {
        "P1": (1, (3.0, 18.5)),
        "P2": (2, (7.0, 18.5)),
        "P3": (3, (6.0, 2.0)),
        "P4": (4, (3.0, 6.5)),
    }
    sv = serves.detect(frames([(0, 2, far), (2, 6, RALLY)]))[0]
    assert not sv.near and sv.server == 3
    assert (sv.rcv_left, sv.rcv_right) == (1, 2)


def test_a_walking_server_is_not_a_serve_yet():
    walk = [
        (t, {**SERVE_NEAR, "P1": (1, (6.0, 16.5 + t))}) for t in np.arange(0, 2, 0.1)
    ]
    fr = [
        (round(float(t), 3), {lab: cand(tid, xy) for lab, (tid, xy) in who.items()})
        for t, who in walk
    ]
    assert serves.detect(fr) == []
