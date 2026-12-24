"""The report and the videos' pieces: announcer tiers, rally clips,
distance, the rendered court and the text drawing."""

from pathlib import Path

import numpy as np

from padelcam import config
from padelcam.output import epic, overlay, reel, report, scene
from padelcam.output.recording import Hit, Placed, Rally, Recording

ROOT = Path(__file__).resolve().parents[1]


def _hit(t: float, player: str = "P1", rally: int = 1) -> Hit:
    return Hit(round(t * 30), t, player, True, (100.0, 100.0), rally)


def _recording(rallies, positions=None) -> Recording:
    return Recording(
        name="t",
        video=Path("x.mp4"),
        sound=None,
        court=config.load(ROOT / "configs/court_match_a.json"),
        fps=30.0,
        step=1,
        start=0.0,
        end=100.0,
        rallies=rallies,
        hits=[h for r in rallies for h in r.hits],
        positions=positions or {},
        ball={},
    )


def test_calls_come_every_other_return_from_the_third():
    times = [float(i) for i in range(13)]  # the serve at 0, then 12 returns
    got = [(c.caption, c.t) for c in epic.calls(times)]
    assert got == [
        ("DOUBLE KILL", 3.0),
        ("TRIPLE KILL", 5.0),
        ("MEGA KILL", 7.0),
        ("MONSTER KILL", 9.0),
        ("RAMPAGE", 11.0),
    ]
    assert epic.calls([0.0, 1.0, 2.0]) == []
    assert epic.returns(0) == 0 and epic.returns(1) == 0 and epic.returns(4) == 3


def test_every_call_has_its_voice_line():
    for _, caption, colour in epic.TIERS:
        assert epic.voice(epic.Call(0.0, caption, colour)) is not None, caption


def test_clips_pad_rallies_and_join_overlaps():
    a = Rally(1, 10.0, 15.0, "last hit", [_hit(10.0)])
    b = Rally(2, 16.5, 20.0, "net", [_hit(16.5, rally=2)])
    c = Rally(3, 40.0, 45.0, "last hit", [_hit(40.0, rally=3)])
    clips = reel.clips(_recording([a, b, c]))
    assert [(x.start, x.end) for x in clips] == [(9.0, 21.0), (39.0, 46.0)]


def test_best_takes_most_shots_in_played_order():
    rs = [
        Rally(i, 10.0 * i, 10.0 * i + 5, "last hit", [_hit(10.0 * i, rally=i)] * n)
        for i, n in enumerate([3, 7, 1, 5, 7], 1)
    ]
    assert [r.number for r in reel.best(_recording(rs), 3)] == [2, 4, 5]


def test_distance_skips_jumps_and_rally_changes():
    rows = [(0.0, 0, 0, 1), (1.0, 3, 4, 1), (1.1, 13, 4, 1), (2.0, 0, 0, 2)]
    # 5 m walked; 10 m in 0.1 s is a tracking jump; the last step is another rally
    assert report._distance(rows) == 5.0


def test_player_stats_count_shots_and_rallies():
    r1 = Rally(
        1, 0.0, 2.0, "last hit", [_hit(0.5, "P1"), _hit(1.0, "P2"), _hit(1.5, "P1")]
    )
    r2 = Rally(2, 5.0, 6.0, "last hit", [_hit(5.5, "P2", 2)])
    pos = {f: {"P1": Placed((5.0, 2.0 + f / 30), (0, 0, 1, 1))} for f in range(61)}
    stats = {s.player: s for s in report.player_stats(_recording([r1, r2], pos))}
    assert (stats["P1"].shots, stats["P1"].rallies) == (2, 1)
    assert (stats["P2"].shots, stats["P2"].rallies) == (2, 2)
    assert abs(stats["P1"].distance_m - 2.0) < 0.15  # smoothing trims the ends
    assert stats["P3"].shots == 0 and stats["P3"].distance_m == 0.0


def test_scene_puts_the_net_tape_where_the_calibration_does():
    cfg = config.load(ROOT / "configs/court_match_a.json")
    img = scene.render(cfg)
    assert img.shape == (cfg.frame_size[1], cfg.frame_size[0], 3)
    # the turf is blue at the T of the near service line
    u, v = cfg.points["t_near"]
    assert img[round(v) - 15, round(u) + 25].argmax() == 0


def test_paste_clips_at_the_frame_edges():
    img = np.zeros((50, 80, 3), np.uint8)
    text = overlay.text_image("P1", 30)
    overlay.paste(img, text, 0, 0)
    overlay.paste(img, text, 79, 49)
    overlay.paste(img, text, -500, -500)
    assert img.any()


def test_heatmap_shows_a_players_own_half_across_the_change_of_ends():
    # rally 1 on the near half at the left, rally 2 after the change of ends
    # on the far half at the camera's right: the player's own left again
    near = [(0.1 * i, 2.0, 17.0, 1) for i in range(10)]
    far = [(5 + 0.1 * i, 8.0, 3.0, 2) for i in range(10)]
    far.append((6.0, 8.0, 12.0, 2))  # a step over the net: turned with its rally
    rows = report.own_half(near + far)
    assert rows[:10] == near
    assert all(
        abs(x - 2.0) < 1e-9 and abs(y - 17.0) < 1e-9 for _, x, y, _ in rows[10:20]
    )
    assert rows[20][1:3] == (2.0, 8.0)  # now on the far half: off the map
    img = report.heatmap(rows, (0, 0, 255))
    s, m = report.MAP_PX_PER_M, 10
    assert img.shape[:2] == (
        round(10 * s) + 2 * m,
        round(10 * s) + 2 * m,
    )  # half a court
    hot = img[m + round((17.0 - 10.0) * s), m + round(2.0 * s)]
    cold = img[m + round((17.0 - 10.0) * s), m + round(8.0 * s)]
    assert hot[2] > cold[2] + 100  # all of it at the player's left
