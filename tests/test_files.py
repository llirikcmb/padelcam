import math

from padelcam import files


def test_positions_write_and_read_back(tmp_path):
    out = tmp_path / "positions.jsonl"
    near = files.Position(3, (5.0, 15.123), (10.0, 20.0, 50.0, 200.0), None, True)
    far = files.Position(7, (4.0, 2.0), (300.0, 40.0, 330.0, 120.0), "cut", False)
    files.write_positions(out, [(12, 0.48, {"P1": near, "P3": far})])
    [(frame, t, back)] = files.read_positions(out)
    assert (frame, t) == (12, 0.48)
    assert back["P1"].xy_m == (5.0, 15.12) and back["P3"].hidden == "cut"
    assert not back["P3"].on_court
    players = files.read_players(out)[12]
    assert [(p.name, p.near) for p in players] == [("P1", True), ("P3", False)]


def test_ball_lines_read_back(tmp_path):
    out = tmp_path / "ball.jsonl"
    with open(out, "w") as f:
        f.write(files.ball_header_line({"fps": 25.0}))
        f.write(files.ball_line(4, 0.16, [(1.234, 2.0, 0.5, 0.123456, math.nan)]))
        f.write(files.ball_line(5, 0.2, [(3.0, 4.0, 0.9, 0.8, 40.4)]))
    assert files.read_ball_header(out)["fps"] == 25.0
    header, rows = files.read_ball(out)
    assert header == {"fps": 25.0}
    assert rows == [
        (4, 0.16, [(1.2, 2.0, 0.5, 0.123, None)]),
        (5, 0.2, [(3.0, 4.0, 0.9, 0.8, 40)]),
    ]
