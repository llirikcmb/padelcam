#!/usr/bin/env python3
"""Click the court points on a still and write configs/court_<match>.json.

    uv run tools/court_editor.py data/samples/match_a.mp4 configs/rough/court_match_a.json [--at 600]

The window shows the still and, on the right, a guide: which point to
click next, in words and on a map of the court seen from the camera, and
the keys. Points go from the far end of the court towards the camera.

    left click           place the point the guide asks for
    drag a placed point  move it
    right click, Backsp. undo the last point
    Space (or Tab)       the camera does not see this point: skip it
    R twice              start over
    Enter                save (four points or more, not all on one line)
    Esc twice            quit without saving

Once four points are in, the court lines are drawn from them, so a wrong
click shows as lines that miss the real ones. The lines are drawn through
the lens model of an existing file, or none: with a wide lens they bend
away from the real lines near the edges of the picture, which the next
step (`make fit`) corrects. `--lens K1,K2` sets the radial distortion
(see padelcam.lens); an existing file keeps its lens and points.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padelcam import config, court, lens, overlay, video

# From the far end towards the camera, left to right, as the camera sees the
# court: (name, what to call it, where exactly to click).
POINTS = [
    ("far_left", "Far left corner", "where the far back line meets the left side line"),
    (
        "far_right",
        "Far right corner",
        "where the far back line meets the right side line",
    ),
    (
        "service_far_left",
        "Far service line, left end",
        "where the far service line meets the left side line",
    ),
    ("t_far", "Far T", "where the centre line meets the far service line"),
    (
        "service_far_right",
        "Far service line, right end",
        "where the far service line meets the right side line",
    ),
    ("net_left", "Net, left end", "on the floor under the net, at the left side line"),
    (
        "net_centre",
        "Net, middle",
        "on the floor under the middle of the net, where the centre line runs under it",
    ),
    (
        "net_right",
        "Net, right end",
        "on the floor under the net, at the right side line",
    ),
    (
        "service_near_left",
        "Near service line, left end",
        "where the near service line meets the left side line",
    ),
    ("t_near", "Near T", "where the centre line meets the near service line"),
    (
        "service_near_right",
        "Near service line, right end",
        "where the near service line meets the right side line",
    ),
    (
        "near_left",
        "Near left corner",
        "where the near back line meets the left side line; usually behind the camera, so Space",
    ),
    (
        "near_right",
        "Near right corner",
        "where the near back line meets the right side line; usually behind the camera, so Space",
    ),
]
ORDER = [p[0] for p in POINTS]
TITLE = {p[0]: p[1] for p in POINTS}
WHERE = {p[0]: p[2] for p in POINTS}
WINDOW = "padelcam: court calibration"
SKIPPED = None
CONFIRM_S = 2.5  # R and Esc have to be pressed again within this

# BGR
YELLOW = (0, 215, 255)
GREEN = (100, 210, 100)
GREY = (120, 120, 120)
WHITE = (240, 240, 240)
DIM = (170, 170, 170)
RED = (80, 80, 240)
PANEL_BG = (34, 28, 26)
COURT_BLUE = (92, 52, 20)
LINES_YELLOW = (0, 255, 255)

KEYS = [
    ("Left click", "place the point"),
    ("Drag a point", "move it"),
    ("Right click", "undo the last point"),
    ("Space", "can't see it: skip"),
    ("R twice", "start over"),
    ("Enter", "save"),
    ("Esc twice", "quit, don't save"),
]


@dataclass
class State:
    """Everything the window shows; the mouse and keys change it."""

    slots: list = field(default_factory=list)  # per ORDER: point, SKIPPED or absent
    cursor: tuple[int, int] | None = None
    drag: int | None = None  # slot being moved
    message: str = ""
    message_colour: tuple = DIM
    confirm: str = ""  # key waiting for its second press
    confirm_until: float = 0.0

    def named(self) -> dict:
        return {k: p for k, p in zip(ORDER, self.slots) if p is not SKIPPED}

    def next_name(self) -> str | None:
        return ORDER[len(self.slots)] if len(self.slots) < len(ORDER) else None

    def say(self, text: str, colour=DIM) -> None:
        self.message, self.message_colour = text, colour


def draw_court(
    frame, points: dict, ln: lens.Lens, colour=LINES_YELLOW, width=2
) -> None:
    """Court lines through the lens model; stops quietly if the points do
    not fit a homography yet."""
    try:
        und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in points.items()}
        hom = court.Homography.fit(und)
    except ValueError:
        return
    t = np.linspace(0, 1, 200)[:, None]
    for a, b in court.LINES.values():
        seg = np.array(a) + (np.array(b) - np.array(a)) * t
        px = ln.distort(hom.to_pixels(seg))
        px = px[~np.isnan(px).any(axis=1)].round().astype(np.int32)
        if len(px) > 1:
            cv2.polylines(
                frame, [px.reshape(-1, 1, 2)], False, colour, width, cv2.LINE_AA
            )


def save_problem(points: dict) -> str | None:
    """Why these points cannot be saved yet, or None."""
    if len(points) < court.MIN_POINTS:
        n = court.MIN_POINTS - len(points)
        return f"Need {n} more point{'s' if n > 1 else ''} before saving."
    try:
        court.Homography.fit(points)
    except ValueError as e:
        if "one line" in str(e):
            return (
                "These points are all on one line: add one off it (a T or a net end)."
            )
        return f"Can't fit the court to these points: {e}."
    return None


def text(img, s: str, x: float, y: float, size: int, colour=WHITE, bold=True) -> int:
    """`s` with the font's own origin at (x, y), so lines with and without
    tall letters line up; returns the line height."""
    im = overlay.text_image(s, size, colour, bold=bold)
    h, w = im.shape[:2]
    l, t, _, _ = overlay.font(size, bold).getbbox(s)
    pad = 2  # text_image's padding without glow
    overlay.paste(img, im, x + l - pad + w / 2, y + t - pad + h / 2)
    return round(size * 1.3)


def wrap(s: str, size: int, width: float, bold=True) -> list[str]:
    f = overlay.font(size, bold)
    lines, line = [], ""
    for word in s.split():
        trial = f"{line} {word}".strip()
        if line and f.getlength(trial) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def marker(img, xy, number: int, colour, k: float, ring: bool = False) -> None:
    """A placed point: a dot with its number beside it."""
    x, y = round(xy[0]), round(xy[1])
    r = max(3, round(5 * k))
    if ring:
        cv2.circle(
            img, (x, y), round(16 * k), colour, max(1, round(2 * k)), cv2.LINE_AA
        )
    cv2.circle(img, (x, y), r + 2, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, colour, -1, cv2.LINE_AA)
    tag = overlay.text_image(
        str(number), round(22 * k), colour, stroke=max(1, round(3 * k))
    )
    overlay.paste(img, tag, x + round(16 * k) + tag.shape[1] / 2, y - round(14 * k))


def court_map(panel, x0: int, y0: int, w: int, st: State, k: float, blink: bool) -> int:
    """The court from above, far end at the top, every point numbered: the
    next one blinking yellow, placed ones green, skipped ones grey."""
    s = w / court.WIDTH_M
    h = round(court.LENGTH_M * s)
    cv2.rectangle(panel, (x0, y0), (x0 + w, y0 + h), COURT_BLUE, -1)

    def px(m):
        return round(x0 + m[0] * s), round(y0 + m[1] * s)

    for a, b in court.LINES.values():
        cv2.line(panel, px(a), px(b), WHITE, max(1, round(2 * k)), cv2.LINE_AA)
    nxt = st.next_name()
    for i, name in enumerate(ORDER):
        x, y = px(court.KNOWN_POINTS[name])
        if i < len(st.slots):
            if st.slots[i] is SKIPPED:
                d = round(6 * k)
                cv2.line(panel, (x - d, y - d), (x + d, y + d), GREY, 2, cv2.LINE_AA)
                cv2.line(panel, (x - d, y + d), (x + d, y - d), GREY, 2, cv2.LINE_AA)
                colour = GREY
            else:
                cv2.circle(panel, (x, y), round(7 * k), GREEN, -1, cv2.LINE_AA)
                colour = GREEN
        elif name == nxt:
            cv2.circle(panel, (x, y), round(7 * k), YELLOW, -1, cv2.LINE_AA)
            if blink:
                cv2.circle(panel, (x, y), round(15 * k), YELLOW, 2, cv2.LINE_AA)
            colour = YELLOW
        else:
            cv2.circle(panel, (x, y), round(6 * k), WHITE, 1, cv2.LINE_AA)
            colour = DIM
        # numbers outside the court beside the side lines, above the centre ones
        num = overlay.text_image(str(i + 1), round(18 * k), colour, bold=True)
        side = court.KNOWN_POINTS[name][0]
        if side == 0:
            nx, ny = x - round(20 * k) - num.shape[1] / 2, y
        elif side == court.WIDTH_M:
            nx, ny = x + round(20 * k) + num.shape[1] / 2, y
        else:
            nx, ny = x + round(8 * k) + num.shape[1] / 2, y - round(18 * k)
        overlay.paste(panel, num, nx, ny)
    cv2.line(panel, (x0, y0 + h), (x0 + w, y0 + h), WHITE, 1)
    lbl = overlay.text_image("camera", round(18 * k), DIM, bold=True)
    overlay.paste(panel, lbl, x0 + w / 2, y0 + h + round(18 * k))
    cv2.arrowedLine(
        panel,
        (x0 + w // 2, y0 + h + round(52 * k)),
        (x0 + w // 2, y0 + h + round(32 * k)),
        DIM,
        max(1, round(2 * k)),
        tipLength=0.4,
    )
    return h + round(56 * k)


def loupe(panel, x0: int, y0: int, size: int, frame, cursor, k: float) -> None:
    """The picture around the cursor, three times larger, with a crosshair."""
    cv2.rectangle(panel, (x0 - 1, y0 - 1), (x0 + size, y0 + size), GREY, 1)
    fh, fw = frame.shape[:2]
    if cursor is None or not (0 <= cursor[0] < fw and 0 <= cursor[1] < fh):
        for i, line in enumerate(("move over the", "picture to zoom")):
            text(
                panel,
                line,
                x0 + round(14 * k),
                y0 + size / 2 - round(24 * k) + i * round(26 * k),
                round(18 * k),
                DIM,
            )
        return
    half = size // 6
    pad = cv2.copyMakeBorder(
        frame, half, half, half, half, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    cx, cy = cursor
    crop = pad[cy : cy + 2 * half, cx : cx + 2 * half]
    panel[y0 : y0 + size, x0 : x0 + size] = cv2.resize(
        crop, (size, size), interpolation=cv2.INTER_NEAREST
    )
    c = x0 + size // 2, y0 + size // 2
    g = round(8 * k)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a = (c[0] + dx * g, c[1] + dy * g)
        b = (c[0] + dx * size // 2, c[1] + dy * size // 2)
        cv2.line(panel, a, b, (0, 0, 0), 3)
        cv2.line(panel, a, b, YELLOW, 1)


def render(base, st: State, ln: lens.Lens, now: float | None = None) -> np.ndarray:
    """The still with the points and court lines, and the guide panel."""
    now = time.monotonic() if now is None else now
    h, w = base.shape[:2]
    k = h / 1080
    frame = base.copy()
    pts = st.named()
    if len(pts) >= court.MIN_POINTS:
        draw_court(frame, pts, ln)
    for i, p in enumerate(st.slots):
        if p is not SKIPPED:
            marker(
                frame, p, i + 1, YELLOW if st.drag == i else GREEN, k, ring=st.drag == i
            )
    zoom_src = frame.copy()
    nxt = st.next_name()
    if st.cursor is not None and nxt and st.drag is None and 0 <= st.cursor[0] < w:
        tag = overlay.text_image(
            f"{len(st.slots) + 1}  {TITLE[nxt]}",
            round(24 * k),
            YELLOW,
            stroke=max(1, round(3 * k)),
        )
        overlay.paste(
            frame,
            tag,
            st.cursor[0] + round(20 * k) + tag.shape[1] / 2,
            st.cursor[1] + round(30 * k),
        )

    pw = round(560 * k)
    panel = np.full((h, pw, 3), PANEL_BG, np.uint8)
    m = round(28 * k)
    y = round(24 * k)
    y += text(panel, "Court calibration", m, y, round(34 * k)) + round(6 * k)
    done = len(st.slots)
    skipped = sum(p is SKIPPED for p in st.slots)
    if nxt:
        sub = f"point {done + 1} of {len(ORDER)}"
    else:
        sub = (
            f"{done - skipped} placed, {skipped} skipped"
            if skipped
            else f"all {done} placed"
        )
    y += text(panel, sub, m, y, round(20 * k), DIM) + round(22 * k)

    if nxt:
        y += text(
            panel, f"{done + 1}. {TITLE[nxt]}", m, y, round(30 * k), YELLOW
        ) + round(10 * k)
        for line in wrap(f"Click {WHERE[nxt]}.", round(22 * k), pw - 2 * m):
            y += text(panel, line, m, y, round(22 * k)) + round(4 * k)
    else:
        y += text(panel, "All points done", m, y, round(30 * k), GREEN) + round(10 * k)
        for line in wrap(
            "Check that the yellow lines follow the court, then press Enter.",
            round(22 * k),
            pw - 2 * m,
        ):
            y += text(panel, line, m, y, round(22 * k)) + round(4 * k)
    y = max(y + round(18 * k), round(270 * k))

    map_w = round(200 * k)
    blink = int(now * 2.5) % 2 == 0
    map_h = court_map(panel, m + round(22 * k), y + round(10 * k), map_w, st, k, blink)
    lx = m + map_w + round(84 * k)
    size = pw - lx - m
    text(panel, "zoom x3", lx, y - round(16 * k), round(18 * k), DIM)
    loupe(panel, lx, y + round(14 * k), size, zoom_src, st.cursor, k)
    if len(pts) >= court.MIN_POINTS:
        ly = y + round(14 * k) + size + round(16 * k)
        for line in wrap(
            "Yellow lines: the court from your points. They should lie on the real "
            "lines; with a wide lens they bend away near the edges, the next step fixes that.",
            round(17 * k),
            size,
        ):
            ly += text(panel, line, lx, ly, round(17 * k), DIM) + round(3 * k)
    y += map_h + round(26 * k)

    for key, what in KEYS:
        text(panel, key, m, y, round(20 * k), WHITE)
        text(panel, what, m + round(170 * k), y, round(20 * k), DIM)
        y += round(34 * k)

    if st.confirm and now > st.confirm_until:
        st.confirm = ""
        st.say("")
    msg = st.message
    if not msg:
        problem = save_problem(pts)
        msg = problem or "Enter saves; the next step fits the lines to the court."
        colour = DIM if problem else GREEN
    else:
        colour = st.message_colour
    y = h - round(24 * k) - round(30 * k) * len(wrap(msg, round(21 * k), pw - 2 * m))
    for line in wrap(msg, round(21 * k), pw - 2 * m):
        y += text(panel, line, m, y, round(21 * k), colour) + round(6 * k)
    return np.hstack([frame, panel])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--at", type=float, default=600.0, help="still at this second")
    ap.add_argument("--lens", default=None, help="K1,K2 radial distortion")
    args = ap.parse_args()

    base = video.still(args.video, args.at)
    h, w = base.shape[:2]
    st = State()
    lens_model = config.LensModel()
    if args.out.exists():
        old = config.load(args.out)
        lens_model = old.lens
        st.slots = [old.points.get(k, SKIPPED) for k in ORDER]
        while st.slots and st.slots[-1] is SKIPPED:
            st.slots.pop()
        print(f"loaded {len(old.points)} points from {args.out}")
        st.say(
            f"Loaded {len(old.points)} points from the file: drag to adjust, or R twice to start over."
        )
    if args.lens:
        k1, k2 = (float(v) for v in args.lens.split(","))
        lens_model = config.LensModel(k1=k1, k2=k2)
    ln = lens.Lens(
        lens_model.k1,
        lens_model.k2,
        w / 2 if lens_model.cx is None else lens_model.cx,
        h / 2 if lens_model.cy is None else lens_model.cy,
        float(w),
    )
    grab = max(12, round(18 * h / 1080))  # px around a placed point that start a drag

    def undo() -> None:
        if st.slots:
            gone = st.slots.pop()
            name = ORDER[len(st.slots)]
            st.say(
                f"Undone: {TITLE[name]}" + (" (was skipped)" if gone is SKIPPED else "")
            )
        else:
            st.say("Nothing to undo.")

    def on_mouse(event, x, y, flags, param):
        st.cursor = (x, y)
        inside = 0 <= x < w and 0 <= y < h
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            near = [
                (np.hypot(p[0] - x, p[1] - y), i)
                for i, p in enumerate(st.slots)
                if p is not SKIPPED
            ]
            if near and min(near)[0] <= grab:
                st.drag = min(near)[1]
            elif len(st.slots) < len(ORDER):
                st.slots.append((float(x), float(y)))
                st.say("")
            else:
                st.say(
                    "All points are in: drag one to move it, or right click to undo."
                )
        elif event == cv2.EVENT_MOUSEMOVE and st.drag is not None and inside:
            st.slots[st.drag] = (float(x), float(y))
        elif event == cv2.EVENT_LBUTTONUP and st.drag is not None:
            st.say(f"Moved: {TITLE[ORDER[st.drag]]}")
            st.drag = None
        elif event == cv2.EVENT_RBUTTONDOWN and st.drag is None:
            undo()

    def confirmed(key: str, ask: str) -> bool:
        if st.confirm == key and time.monotonic() <= st.confirm_until:
            st.confirm = ""
            return True
        st.confirm, st.confirm_until = key, time.monotonic() + CONFIRM_S
        st.say(ask, RED)
        return False

    print(
        "Court calibration: click the point the panel on the right asks for.\n"
        "  right click or Backspace undoes, Space skips a point the camera\n"
        "  does not see, drag a point to move it, Enter saves, Esc twice quits."
    )
    # GUI_NORMAL: no Qt toolbar, and the right button reaches us instead of
    # opening Qt's menu.
    cv2.namedWindow(
        WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
    )
    canvas = render(base, st, ln)
    cw = min(canvas.shape[1], 1800)
    cv2.resizeWindow(WINDOW, cw, round(cw * canvas.shape[0] / canvas.shape[1]))
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, render(base, st, ln))
        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            print("window closed: nothing written")
            return 1
        if key in (27, ord("q")):
            if not st.slots or confirmed(
                "esc", "Press Esc again to quit without saving."
            ):
                print("quit: nothing written")
                return 1
        elif key in (8, ord("u")):
            undo()
        elif key in (ord("r"), ord("R")):
            if st.slots and confirmed("r", "Press R again to clear every point."):
                st.slots.clear()
                st.say("Cleared: start again with point 1.")
        elif key in (9, 32):  # Tab, Space
            if len(st.slots) < len(ORDER):
                st.say(f"Skipped: {TITLE[ORDER[len(st.slots)]]}")
                st.slots.append(SKIPPED)
        elif key in (13, 10, ord("w")):
            problem = save_problem(st.named())
            if problem:
                st.say(problem, RED)
            else:
                break
    cv2.destroyAllWindows()

    pts = st.named()
    cfg = config.CourtConfig(
        source=args.video.name,
        frame_size=(w, h),
        points=pts,
        lens=lens_model,
        still_at_s=args.at,
    )
    hom = cfg.homography()
    config.save(cfg, args.out)
    print(f"wrote {args.out}")
    und = {k: tuple(ln.undistort(np.array(p))[0]) for k, p in pts.items()}
    for name, err in hom.reprojection_errors(und).items():
        print(f"  {name:20s} {err:5.1f} px")
    # Reference still next to the config, as cambox does for zones.
    ref = args.out.with_suffix(".jpg")
    shown = base.copy()
    draw_court(shown, pts, ln)
    cv2.imwrite(str(ref), shown)
    print(f"wrote {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
