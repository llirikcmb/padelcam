"""Serve moments from player positions alone (no ball).

Before a serve the four players stand still in a formation the rules
impose: the server behind their service line, the partner near the net,
both receivers deep on the other half, one on each side. Rallies do not
hold that formation still. A serve here is the last frame of a still
formation that lasted at least `STILL_S`.

What a serve says about identity (used by padelcam.people.identity):
- the receiving pair stands on the same sides for a whole set (each
  partner receives on their own side; it is in the rules). Sides are the
  players' own: a far player faces the camera, so their left is the
  camera's right, and comparing in image or court x would demand a swap
  at every change of ends;
- the server is the same player for a whole game.
Both hold whatever the players wear, unlike appearance.

Positions only, so the moment is approximate (it is when the formation
breaks, about the hit) and some serves are missed: a near receiver out of
frame still counts, two missing players do not. The ball will tighten it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padelcam.geometry.court import NET_Y
from padelcam.people.players import Candidate

SERVER_DEPTH_M = 6.3  # server at least this far from the net (service line 6.95)
# the server's partner at most this far from the net (the receiver's
# partner stands nearer the service line)
MATE_DEPTH_M = 4.5
RECEIVER_DEPTH_M = 5.5  # receivers at least this far from the net
RECEIVER_GAP_M = 2.0  # the two receivers at least this far apart across
SERVER_SPEED = 1.0  # m/s, server and partner nearly still ...
MATE_SPEED = 1.5
SPEED_WINDOW_S = 0.4
STILL_S = 0.4  # ... for this long
MIN_GAP_S = 3.0  # two formations closer than this: keep the later


@dataclass
class Serve:
    """A serve and who stands where: server, mate and receivers, as track ids."""

    t: float
    frame: int  # index into the frame list
    near: bool  # the near pair serves
    server: int  # track ids at that frame
    mate: int
    rcv_left: int | None  # receivers by their own left/right; None if not seen
    rcv_right: int | None
    rcv_frame: int | None = None  # the frame the receivers were read in


def _formation[K](pos: dict[K, tuple[float, float]]) -> dict | None:
    """The serve formation the players' positions (player -> court metres:
    label or track id) are in, if any: who serves, who is the mate, who
    receives left and right."""
    best = None
    for near_serves in (True, False):
        srv = [k for k, (_, y) in pos.items() if (y > NET_Y) == near_serves]
        rcv = [k for k, (_, y) in pos.items() if (y > NET_Y) != near_serves]
        if len(srv) != 2 or len(rcv) > 2:
            continue
        d = {k: abs(pos[k][1] - NET_Y) for k in pos}
        s, m = sorted(srv, key=lambda k: -d[k])
        if d[s] < SERVER_DEPTH_M or d[m] > MATE_DEPTH_M:
            continue
        if any(d[k] < RECEIVER_DEPTH_M for k in rcv):
            continue
        # receivers left to right as they see it: a near player faces away
        # from the camera (their left is small x), a far one faces it
        rl = sorted(rcv, key=lambda k: pos[k][0], reverse=near_serves)
        both = len(rl) == 2
        if both and abs(pos[rl[1]][0] - pos[rl[0]][0]) < RECEIVER_GAP_M:
            continue
        score = d[s] - d[m]
        if best is None or score > best[0]:
            best = (
                score,
                {
                    "near": near_serves,
                    "server": s,
                    "mate": m,
                    "rcv_left": rl[0] if both else None,
                    "rcv_right": rl[1] if both else None,
                },
            )
    return best[1] if best else None


def _still_formations(
    frames: list[tuple[float, dict[str, Candidate]]],
) -> list[dict | None]:
    """Per frame, the serve formation the players stand in (see
    `_formation`, roles as track ids) if the server and their partner have
    barely moved over the last SPEED_WINDOW_S, else None."""
    times = np.array([t for t, _ in frames])
    pos = [
        {c.track.id: c.foot.xy_m for c in assigned.values() if c.inside}
        for _, assigned in frames
    ]
    still: list[dict | None] = []
    for i, f in enumerate(_formation(p) for p in pos):
        if f is not None:
            j = int(np.searchsorted(times, times[i] - SPEED_WINDOW_S))
            for role, limit in (("server", SERVER_SPEED), ("mate", MATE_SPEED)):
                tid = f[role]
                if j == i or tid not in pos[j]:
                    f = None
                    break
                step = np.subtract(pos[i][tid], pos[j][tid])
                if np.hypot(*step) / (times[i] - times[j]) > limit:
                    f = None
                    break
        still.append(f)
    return still


def detect(frames: list[tuple[float, dict[str, Candidate]]]) -> list[Serve]:
    """Serves in labelled frames: runs of at least STILL_S of frames in a
    still formation with the same server, each serve at the run's last
    frame. Roles are track ids: the roster's labels may change inside a
    formation, and they are what is being checked."""
    times = np.array([t for t, _ in frames])
    still = _still_formations(frames)
    serves: list[Serve] = []
    i = 0
    while i < len(frames):
        first = still[i]
        if first is None:
            i += 1
            continue
        run = [first]  # the run of still frames with this server: i .. j
        while (
            i + len(run) < len(frames)
            and (nxt := still[i + len(run)]) is not None
            and nxt["server"] == first["server"]
        ):
            run.append(nxt)
        j = i + len(run) - 1
        if times[j] - times[i] >= STILL_S:
            if serves and times[i] - serves[-1].t < MIN_GAP_S:
                serves.pop()
            f = dict(run[-1])
            # receivers from the latest frame of the run that shows both
            k = next((k for k in range(j, i - 1, -1) if run[k - i]["rcv_left"]), None)
            f["rcv_left"] = run[k - i]["rcv_left"] if k is not None else None
            f["rcv_right"] = run[k - i]["rcv_right"] if k is not None else None
            serves.append(Serve(t=float(times[j]), frame=j, rcv_frame=k, **f))
        i = j + 1
    return serves
