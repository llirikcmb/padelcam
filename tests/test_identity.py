import itertools

import numpy as np

from padelcam.people import appearance, identity
from padelcam.people.detect.base import Track
from padelcam.people.players import Candidate, Foot


def desc(bin_):
    """A descriptor with all shirt mass in one bin and black shorts."""
    d = np.zeros(appearance.DIM, np.float32)
    d[bin_] = 1.0
    d[appearance.PART_DIM + appearance.PART_DIM - 4] = 1.0
    return d


RED, BLUE, GREEN, WHITE = desc(0), desc(24), desc(12), desc(appearance.PART_DIM - 1)
BLACK = desc(appearance.PART_DIM - 4)
NEAR, FAR = 15.0, 5.0


def cand(tid, d, xy=(5.0, 5.0)):
    return Candidate(
        Track(tid, "person", 0.9, (0, 0, 10, 30), d), Foot((0, 0), xy, ""), True
    )


def frames(script, fps=10):
    """script: list of (t0, t1, {label: (track, descriptor[, court y])})."""
    out = []
    for t0, t1, who in script:
        for t in np.arange(t0, t1, 1 / fps):
            out.append(
                (
                    round(float(t), 3),
                    {
                        lab: cand(tid, d, (5.0, *(y or [FAR])))
                        for lab, (tid, d, *y) in who.items()
                    },
                )
            )
    return out


def test_two_players_back_crossed_are_relabelled():
    fr = frames(
        [
            (
                0,
                10,
                {"P1": (1, RED), "P2": (2, BLUE), "P3": (3, GREEN), "P4": (4, WHITE)},
            ),
            # between points both far players were lost and came back crossed
            (
                12,
                20,
                {"P1": (6, BLUE), "P2": (5, RED), "P3": (3, GREEN), "P4": (4, WHITE)},
            ),
        ]
    )
    out, _, rep = identity.resolve(fr)
    assert out[-1]["P1"].track.id == 5 and out[-1]["P2"].track.id == 6
    assert out[0]["P1"].track.id == 1  # the first part keeps its labels
    assert rep.relabelled == 2
    assert {(c[2], c[3], c[4]) for c in rep.changes} == {
        (5, "P2", "P1"),
        (6, "P1", "P2"),
    }


def test_a_glimpse_keeps_the_roster_label():
    fr = frames(
        [
            (0, 10, {"P1": (1, RED), "P2": (2, BLUE)}),
            # a 0.3 s segment that looks like P2 but was labelled P1 by position
            (10.5, 10.8, {"P1": (7, BLUE), "P2": (2, BLUE)}),
            (11, 20, {"P1": (1, RED), "P2": (2, BLUE)}),
        ]
    )
    _, segs, rep = identity.resolve(fr)
    glimpse = next(s for s in segs if s.track == 7)
    assert glimpse.label == "P1" and rep.relabelled == 0


def test_overlapping_segments_never_share_a_label():
    # two red-looking tracks at once: only one can be P1
    fr = frames(
        [
            (0, 10, {"P1": (1, RED), "P2": (2, BLUE)}),
            (10, 20, {"P1": (1, RED), "P2": (3, RED)}),
        ]
    )
    out, _, _ = identity.resolve(fr)
    for f in out:
        ids = [c.track.id for c in f.values()]
        assert len(ids) == len(set(ids))
        assert len(f) == 2


def test_segments_split_on_gaps_and_track_changes():
    fr = frames(
        [
            (0, 5, {"P1": (1, RED)}),
            (5, 7, {}),  # nobody labelled for two seconds
            (7, 9, {"P1": (1, RED)}),
            (9, 10, {"P1": (2, RED)}),
        ]
    )
    segs = identity.segments(fr)
    assert [(s.track, s.roster_label) for s in segs] == [
        (1, "P1"),
        (1, "P1"),
        (2, "P1"),
    ]


def test_a_silent_tracker_swap_is_split_and_fixed():
    # the far pair stands close: ByteTrack swaps their ids at t = 10 without
    # a position jump, so the roster keeps P3 on track 3 and P4 on track 4
    fr = frames(
        [
            (
                0,
                10,
                {"P1": (1, WHITE), "P2": (2, BLUE), "P3": (3, RED), "P4": (4, GREEN)},
            ),
            (
                10,
                20,
                {"P1": (1, WHITE), "P2": (2, BLUE), "P3": (3, GREEN), "P4": (4, RED)},
            ),
        ]
    )
    segs = identity.segments(fr)
    assert sorted(s.track for s in segs) == [1, 2, 3, 3, 4, 4]
    out, _, rep = identity.resolve(fr)
    assert out[-1]["P3"].track.id == 4 and out[-1]["P4"].track.id == 3
    assert out[0]["P3"].track.id == 3
    assert rep.relabelled == 2


def test_anchors_are_four_different_people_seen_together():
    # P3 and P4 swap silently at t = 30; each label's longest segment is
    # the red player, but the moment all four are seen gives four people
    fr = frames(
        [
            (
                0,
                40,
                {"P1": (1, WHITE), "P2": (2, BLUE), "P3": (3, RED), "P4": (4, GREEN)},
            ),
            (
                40,
                50,
                {"P1": (1, WHITE), "P2": (2, BLUE), "P3": (5, GREEN), "P4": (6, RED)},
            ),
            (50, 100, {"P1": (1, WHITE), "P2": (2, BLUE), "P4": (6, RED)}),
        ]
    )
    models = identity.anchor_models(identity.segments(fr))
    p3, p4 = (identity._model(models, lab, 0) for lab in ("P3", "P4"))
    assert appearance.distance(p3, p4) > 0.5


def seg(sid, track, lab, t0, t1, d=None, n=0, fps=10):
    k = round((t1 - t0) * fps) + 1
    s = identity.Segment(sid, track, lab, t0, t1)
    s.frames = list(range(round(t0 * fps), round(t0 * fps) + k))
    s.times = [t0 + i / fps for i in range(k)]
    s.near = [False] * k
    s.clean = [d if i < n else None for i in range(k)]
    s.desc = d if n else None
    s.label = lab
    return s


def test_a_fragment_overlapping_both_sides_of_a_swap_is_dropped():
    # the far pair is labelled the wrong way round until 20 s; a 2.5 s
    # piece of track 2 overlaps the next P3 segment, so it can carry
    # neither far label, and both near labels are busy all along
    segs = [
        seg(0, 1, "P3", 0, 20, RED, 200),
        seg(1, 2, "P4", 0, 19, GREEN, 190),
        seg(2, 2, "P4", 19.5, 22),
        seg(3, 3, "P3", 21, 40, GREEN, 190),
        seg(4, 4, "P4", 22.5, 40, RED, 170),
        seg(5, 5, "P1", 0, 40, WHITE, 400),
        seg(6, 6, "P2", 0, 40, BLUE, 400),
    ]
    models = {"P1": WHITE, "P2": BLUE, "P3": GREEN, "P4": RED}
    identity.label_segments(segs, identity.LabelCosts(segs, models))
    assert [s.label for s in segs] == [
        "P4",
        "P3",
        identity.DROP,
        "P3",
        "P4",
        "P1",
        "P2",
    ]


def test_teams_change_ends_together():
    # P1 and P3 wear the same black shirt. After the change of ends the
    # roster gives P1 to the black player now near, who is P3: colour
    # cannot tell, but P3's partner (red P4) is near too, so P3 it is.
    fr = frames(
        [
            (
                0,
                30,
                {
                    "P1": (1, BLACK, NEAR),
                    "P2": (2, BLUE, NEAR),
                    "P3": (3, BLACK, FAR),
                    "P4": (4, RED, FAR),
                },
            ),
            (30, 37, {}),  # change of ends: off court for a while
            (
                37,
                60,
                {
                    "P1": (13, BLACK, NEAR),
                    "P2": (12, BLUE, FAR),
                    "P3": (11, BLACK, FAR),
                    "P4": (14, RED, NEAR),
                },
            ),
        ]
    )
    segs = identity.segments(fr)
    assert identity.teams(segs) == {"P1": 1, "P2": 1, "P3": 0, "P4": 0}
    out, _, _ = identity.resolve(fr)
    assert out[-1]["P1"].track.id == 11 and out[-1]["P3"].track.id == 13
    assert out[0]["P1"].track.id == 1 and out[0]["P3"].track.id == 3


def xyframes(script, d, fps=10):
    """script: list of (t0, t1, {label: (track, (x, y))}); one shared shirt."""
    out = []
    for t0, t1, who in script:
        for t in np.arange(t0, t1, 1 / fps):
            out.append(
                (
                    round(float(t), 3),
                    {lab: cand(tid, d, xy) for lab, (tid, xy) in who.items()},
                )
            )
    return out


def test_identical_kits_are_told_apart_by_the_receiving_sides():
    # all four wear the same shirt. The far pair serves twice; between the
    # serves the near pair meet, their tracks are lost and the roster gives
    # the new ones the wrong way round as they part. Neither colour nor
    # motion can tell. Each partner receives on their own side all set, so
    # the second serve shows the swap and the labelling undoes it.
    serve1 = {
        "P1": (1, (3.0, 18.5)),
        "P2": (2, (7.0, 18.5)),
        "P3": (3, (6.0, 2.0)),
        "P4": (4, (3.0, 6.5)),
    }
    rally1 = {
        "P1": (1, (3.0, 15.0)),
        "P2": (2, (7.0, 15.0)),
        "P3": (3, (3.0, 5.0)),
        "P4": (4, (7.0, 5.0)),
    }
    meet = {  # the near pair stand together
        "P1": (1, (5.0, 15.0)),
        "P2": (2, (5.2, 15.0)),
        "P3": (3, (3.0, 5.0)),
        "P4": (4, (7.0, 5.0)),
    }
    part = {  # new tracks, labelled the wrong way round
        "P1": (12, (5.2, 15.0)),
        "P2": (11, (5.0, 15.0)),
        "P3": (3, (3.0, 5.0)),
        "P4": (4, (7.0, 5.0)),
    }
    rally2 = {
        "P1": (12, (7.0, 15.0)),  # wrong: track 12 is the right-hand player
        "P2": (11, (3.0, 15.0)),
        "P3": (3, (3.0, 5.0)),
        "P4": (4, (7.0, 5.0)),
    }
    serve2 = {
        "P1": (12, (7.0, 18.5)),
        "P2": (11, (3.0, 18.5)),
        "P3": (3, (4.0, 2.0)),
        "P4": (4, (7.0, 6.5)),
    }
    fr = xyframes(
        [
            (0, 2, serve1),
            (2, 5, rally1),
            (5, 6, meet),
            (6, 6.5, part),
            (6.5, 10, rally2),
            (10, 12, serve2),
            (12, 14, rally2),
        ],
        WHITE,
    )

    def same_person(out):
        # names are arbitrary with identical kits; the left-hand player
        # (tracks 1, then 11) must carry one label throughout
        first = next(lab for lab, c in out[0].items() if c.track.id == 1)
        return out[-1][first].track.id == 11

    out, _, _ = identity.resolve(fr)
    assert same_person(out)
    # and the swap is made where they met, not by a jump across the court
    for lab in identity.LABELS:
        seen = [o[lab] for o in out if lab in o]
        for a, b in itertools.pairwise(seen):
            if a.track.id != b.track.id:
                assert np.hypot(*np.subtract(a.foot.xy_m, b.foot.xy_m)) < 1.0
    unfixed, _, _ = identity.resolve(fr, use_serves=False)
    assert not same_person(unfixed)


def test_a_label_may_jump_across_an_edit_cut():
    # the next point starts with P1 10 m away, on a new track
    fr = frames(
        [
            (0, 10, {"P1": (1, RED, FAR), "P2": (2, BLUE, NEAR)}),
            (10, 20, {"P1": (3, RED, NEAR + 3), "P2": (4, BLUE, FAR - 3)}),
        ]
    )
    out, _, rep = identity.resolve(fr, cuts=[10.0])
    assert out[-1]["P1"].track.id == 3 and out[-1]["P2"].track.id == 4
    assert rep.relabelled == 0
    # without the cut the labelling refuses the teleport: whoever these are,
    # they are not P1 and P2
    out, _, rep = identity.resolve(fr)
    assert not {"P1", "P2"} & set(out[-1])


def placed(s, near, xy):
    """Segment `s` standing on one half (near or far) at court metres xy."""
    s.near = [near] * len(s.frames)
    s.xy = [xy] * len(s.frames)
    return s


def test_costs_look():
    s = seg(0, 1, "P1", 0, 10, RED, 50)
    costs = identity.LabelCosts([s], {"P1": RED, "P2": BLUE})
    assert costs.look(s, "P1") == 0.0  # its own label and its own look
    assert costs.look(s, "P2") > identity.ROSTER_PRIOR  # other label, other look
    drop = identity.DROP_COST + identity.DROP_PER_S * 10
    assert costs.look(s, identity.DROP) == drop


def test_costs_teams():
    a = placed(seg(0, 1, "P1", 0, 10), False, (5.0, 5.0))
    b = placed(seg(1, 2, "P2", 0, 10), True, (5.0, 15.0))
    team = {"P1": 0, "P2": 0, "P3": 1, "P4": 1}
    costs = identity.LabelCosts([a, b], {}, team, fps=10)
    # partners on two halves for ten seconds; opponents there break nothing
    assert costs.teams(b, "P2", frozenset({(0, "P1")})) == identity.TEAM_PER_S * 10.1
    assert costs.teams(b, "P3", frozenset({(0, "P1")})) == 0.0
    assert costs.teams(b, identity.DROP, frozenset({(0, "P1")})) == 0.0


def test_costs_jump():
    before = placed(seg(0, 1, "P1", 0, 10), False, (1.0, 2.0))
    near = placed(seg(1, 2, "P1", 11, 20), False, (2.0, 2.0))
    far = placed(seg(2, 3, "P1", 11, 20), True, (9.0, 18.0))
    costs = identity.LabelCosts([before, near, far], {})
    assert costs.jump(0, near) == 0.0  # a metre in a second: a player can run it
    assert costs.jump(0, far) > identity.JUMP_COST  # across the court in a second
    assert costs.jump(None, far) == 0.0  # where the label was is forgotten
    cut = identity.LabelCosts([before, near, far], {}, cuts=[10.5])
    assert cut.jump(0, far) == 0.0  # an edit cut in between: anywhere


def test_costs_serve():
    team = {"P1": 0, "P2": 0, "P3": 1, "P4": 1}
    costs = identity.LabelCosts([], {}, team)
    roles = {"server": 0, "mate": 1, "rcv_left": 2, "rcv_right": 3}
    on = frozenset({(0, "P1"), (1, "P2"), (2, "P3"), (3, "P4")})
    start = identity.ServeMemory(None, None, (None, None))
    cost, mem = costs.serve(roles, on, start, recent=False)
    assert cost == 0.0 and mem == identity.ServeMemory(0, "P1", (None, "P3"))
    # the receivers swapped sides, and the other partner serves in the game
    swapped = frozenset({(0, "P2"), (1, "P1"), (2, "P4"), (3, "P3")})
    cost, _ = costs.serve(roles, swapped, mem, recent=True)
    assert cost == identity.RECEIVE_COST + identity.SERVE_COST
