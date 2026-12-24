import numpy as np

from padelcam.config import PlayersConfig
from padelcam.geometry import court, lens
from padelcam.people.detect.base import Track
from padelcam.people.players import (
    Geometry,
    HeightModel,
    Roster,
    TrackHeights,
    cut_from_below,
    foot_point,
    on_court,
)

# Broadcast-like view from test_court: whole court visible, no lens.
VIEW = {
    "far_left": (582.8, 317.9),
    "far_right": (1340.8, 314.8),
    "near_left": (224.2, 945.7),
    "near_right": (1705.7, 946.2),
}
HOM = court.Homography.fit(VIEW)
GEO = Geometry(HOM, lens.Lens.none((1920, 1080)), (1080, 1920))
# A person 1.75 m tall is about 0.30 * (foot row - 150) px in this view.
HEIGHTS = HeightModel(a=-45.0, b=0.30)
CFG = PlayersConfig(hold_s=5.0, handover_m=2.0, speed_mps=4.0, min_conf=0.35)


def px(xy_m):
    return HOM.to_pixels(np.array([xy_m]))[0]


def box_at(xy_m, tid, h=None, w=60, bottom=None, conf=0.9) -> Track:
    """A person box whose feet stand at `xy_m`; height from the model
    unless given; `bottom` overrides the box bottom (hidden legs)."""
    fx, fy = px(xy_m)
    h = HEIGHTS.predict(fy) if h is None else h
    y2 = fy if bottom is None else bottom
    return Track(
        tid, "person", conf, (int(fx - w / 2), int(fy - h), int(fx + w / 2), int(y2))
    )


def cands(tracks, geo=GEO, cfg=CFG, t_s=0.0, heights=None):
    return on_court(tracks, geo, cfg, t_s, heights)


def test_on_court_keeps_players_and_drops_spectators():
    tracks = [
        box_at((2.0, 5.0), 1),
        box_at((8.0, 15.0), 2),
        box_at((-1.5, 4.0), 3),  # corridor behind the side glass
        box_at((5.0, 22.0), 4),  # behind the near wall
        box_at((-1.5, 10.5), 5),  # in the opening next to the net post: fine
        box_at((5.0, -0.3), 6),  # seated right behind the far glass
        box_at((10.1, 10.0), 7),  # the right net post
        box_at((5.0, -2.0), 8),  # further back in the stands
    ]
    got = cands(tracks)
    assert [(c.track.id, c.inside) for c in got] == [
        (1, True),
        (2, True),
        (3, False),  # beside the court: followed if labelled, never labelled
        (5, True),
        (6, False),  # just behind the back glass: the same
        (7, False),  # on the net post: the same
    ]  # 4 and 8, well behind the back walls, are not even followed
    assert np.allclose(got[0].xy_m, (2.0, 5.0), atol=0.05)
    assert got[0].foot.hidden == ""
    assert [c.track.id for c in cands([box_at((-6.0, 4.0), 9)])] == []


def test_height_model_fit_ignores_short_boxes():
    rng = np.random.default_rng(1)
    fy = rng.uniform(330, 940, 300)
    h = HEIGHTS.predict(fy) * rng.normal(1.0, 0.03, 300)
    h[:80] *= rng.uniform(0.4, 0.75, 80)  # hidden legs, bent players
    m = HeightModel.fit(fy, h)
    assert m is not None
    assert abs(m.b - HEIGHTS.b) < 0.02 and abs(m.a - HEIGHTS.a) < 12
    assert HeightModel.fit(fy[:10], h[:10]) is None


def test_cut_from_below_names_the_occluder():
    geo = Geometry(HOM, GEO.lens, GEO.frame_hw, HEIGHTS)
    far = box_at((3.0, 6.0), 1)
    near = box_at((3.2, 12.0), 2)  # in front, overlapping the far box's bottom
    near = Track(
        2,
        "person",
        0.9,
        (far.xyxy[0] - 10, far.xyxy[3] - 20, far.xyxy[2] + 10, near.xyxy[3]),
    )
    assert cut_from_below(far, [far, near], geo) == "box"
    assert cut_from_below(near, [far, near], geo) == ""
    low = Geometry(HOM, GEO.lens, (700, 1920), HEIGHTS)
    assert cut_from_below(box_at((5.0, 17.5), 3, bottom=699), [], low) == "frame"
    # a box standing in front of the far one, overlapping it only sideways
    beside = Track(
        5, "person", 0.9, (far.xyxy[2] - 5, far.xyxy[1], far.xyxy[2] + 60, 800)
    )
    assert cut_from_below(far, [far, beside], geo) == ""


def test_hidden_feet_use_the_tracks_own_height():
    geo = Geometry(HOM, GEO.lens, GEO.frame_hw, HEIGHTS)
    true = (3.0, 6.0)
    full = box_at(true, 1)
    heights = TrackHeights(3.0)
    for i in range(6):  # six clean frames teach the height of track 1
        cands([full], geo, t_s=i * 0.1, heights=heights)
    assert heights.get(1, 0.5) == full.height
    # then a near player's box hides the legs
    cut = Track(1, "person", 0.9, (*full.xyxy[:3], full.xyxy[3] - 30))
    near = Track(
        2, "person", 0.9, (cut.xyxy[0] - 10, cut.xyxy[3] - 5, cut.xyxy[2] + 10, 900)
    )
    got = {c.track.id: c for c in cands([cut, near], geo, t_s=0.6, heights=heights)}
    assert got[1].foot.hidden == "box"
    assert np.allclose(got[1].xy_m, true, atol=0.1)
    # without a history the global model is the fallback
    f = foot_point(cut, geo, cut="box", known_height=None)
    assert f.hidden == "box" and np.allclose(f.xy_m, true, atol=0.4)
    # a short box that nothing cuts (a bent player) is left alone
    bent = box_at((3.0, 16.0), 5, h=0.5 * HEIGHTS.predict(px((3.0, 16.0))[1]))
    assert foot_point(bent, geo, cut="", known_height=200.0).hidden == ""


def test_roster_keeps_labels_across_a_track_id_change():
    roster = Roster(CFG)
    first = roster.update(cands([box_at((2, 5), 1), box_at((8, 15), 2)]), 0.0)
    assert {k: c.track.id for k, c in first.items()} == {"P1": 1, "P2": 2}
    # track 2 is lost for a second, comes back as track 7 half a metre away
    roster.update(cands([box_at((2, 5), 1)]), 1.0)
    again = roster.update(cands([box_at((2, 5), 1), box_at((8.4, 15.2), 7)]), 2.0)
    assert again["P2"].track.id == 7
    assert len(roster.log) == 1 and roster.log[0].label == "P2"
    assert roster.log[0].distance_m < 1 and roster.log[0].gap_s == 2.0
    # a track far from any held slot gets a free slot instead
    third = roster.update(
        cands([box_at((2, 5), 1), box_at((8.4, 15.2), 7), box_at((5, 18), 8)]), 3.0
    )
    assert third["P3"].track.id == 8


def test_roster_lets_go_of_a_swapped_track():
    roster = Roster(CFG)
    roster.update(cands([box_at((2, 5), 1), box_at((8, 15), 2)]), 0.0)
    # the tracker swaps ids: track 1 is now on the far player and vice versa
    res = roster.update(cands([box_at((2.1, 5.1), 2), box_at((8.1, 15.1), 1)]), 0.1)
    assert res["P1"].track.id == 2 and res["P2"].track.id == 1
    assert roster.swaps == 2 and len(roster.log) == 2


def test_roster_ignores_ghosts_and_far_newcomers():
    roster = Roster(CFG)
    four = [
        box_at((2, 5), 1),
        box_at((8, 5), 2),
        box_at((2, 15), 3),
        box_at((8, 15), 4),
    ]
    roster.update(cands(four), 0.0)
    # player 1 vanishes; a new track 12 m away at the same moment is not them
    res = roster.update(cands(four[1:] + [box_at((2, 17), 9)]), 0.2)
    assert "P1" not in res and roster.log == []
    # a low-confidence box never takes a slot
    res = roster.update(cands(four[1:] + [box_at((2, 5.2), 10, conf=0.2)]), 0.4)
    assert "P1" not in res
    # the same box with real confidence does
    res = roster.update(cands(four[1:] + [box_at((2, 5.2), 10)]), 0.5)
    assert res["P1"].track.id == 10


def test_roster_follows_a_player_who_steps_out():
    roster = Roster(CFG)
    roster.update(cands([box_at((0.5, 9.0), 1), box_at((8, 15), 2)]), 0.0)
    # player 1 goes out through the opening to fetch a ball
    out = roster.update(cands([box_at((-2.5, 7.0), 1), box_at((8, 15), 2)]), 0.5)
    assert out["P1"].track.id == 1 and not out["P1"].inside
    # someone outside never becomes a player
    res = roster.update(
        cands([box_at((-2.5, 7.0), 1), box_at((8, 15), 2), box_at((-2.0, 5.0), 7)]), 1.0
    )
    assert set(res) == {"P1", "P2"}


def test_roster_reuses_an_expired_slot():
    roster = Roster(PlayersConfig(hold_s=2.0, handover_m=2.0))
    four = [
        box_at((2, 5), 1),
        box_at((8, 5), 2),
        box_at((2, 15), 3),
        box_at((8, 15), 4),
    ]
    roster.update(cands(four), 0.0)
    # player 1 is gone for 10 s (a drink) and comes back far away as track 5
    res = roster.update(cands(four[1:] + [box_at((8, 18), 5)]), 10.0)
    assert res["P1"].track.id == 5
    assert roster.slots[0].handovers == 1


def test_roster_takes_everyone_anew_after_an_edit_cut():
    roster = Roster(CFG)
    four = [
        box_at((2, 5), 1),
        box_at((8, 5), 2),
        box_at((2, 15), 3),
        box_at((8, 15), 4),
    ]
    roster.update(cands(four), 0.0)
    # the next point starts elsewhere; all new tracks, all beyond reach
    after = [
        box_at((5, 3), 5),
        box_at((7, 8), 6),
        box_at((3, 17), 7),
        box_at((6, 12), 8),
    ]
    assert roster.update(cands(after), 0.04) == {}  # without the cut: held
    roster = Roster(CFG)
    roster.update(cands(four), 0.0)
    roster.cut()
    res = roster.update(cands(after), 0.04)
    assert sorted(c.track.id for c in res.values()) == [5, 6, 7, 8]
