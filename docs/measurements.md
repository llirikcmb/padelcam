# Measurements

Numbers behind the defaults. Each entry says what was measured, on which
footage, and what was decided. Match A is the Padel Flow club camera
(1080p60, wide-angle, back wall); the test minute is 900 to 960 s unless
said otherwise, processed at 30 fps (every second frame).

## Court calibration (all matches, 2026-12-14)

`make fit MATCH=...`: rough clicked points (`configs/rough/`), refined on a
clean plate (median of 15 frames over the match) by the joint lens and
homography fit in `padelcam.calib`. RMS in px of each feature against the
fitted model; 100 % of the samples are within 10 px everywhere except
where noted.

| feature | A (club, wide-angle) | B (exhibition, straight) | C (club, wide) |
|---|---|---|---|
| service line, far | 1.04 | 0.31 | 0.22 |
| service line, near | 0.50 | 0.38 | 0.18 |
| centre line | 0.20 | 0.84 | 0.19 |
| wall base, left | 2.22 | 1.74 | 2.10 |
| wall base, right | 1.90 (99 %) | 1.32 | 1.83 |
| wall base, far | 3.19 | 0.50 | 0.51 |
| net bottom | 1.05 | 0.95 | 0.88 (20 samples) |
| overall | 1.78 | 0.91 | 1.11 |
| lens k1, k2 | -1.361, -0.496, centre (986, 563) | -0.001, -0.034 | -0.037, 0.066 |

The brief asks for 10 px on the service and centre lines: all are near or
under 1 px. Drift (`make drift`, a 5-frame clean plate every 10 minutes,
median distance of all features from the fixed model): 0.8 to 1.0 px on A,
0.3 to 0.6 px on B, 0.2 px on C over the whole recordings; no camera moved.
A synthetic test shows a 6 px shift reads as more than 3 px.

What it took:

- The net bottom is a feature. Without it, match A's net was placed 5 px
  (about 0.3 m) off, interpolated through a lens profile the lines leave
  loose along the court; with it every other feature moves by under 1 px.
- No smoothing of line profiles and a low contrast threshold (25): match
  C's far service line, 25 m away, stands only 45 grey levels above the
  turf, while the net's top tape 10 px below it stands 120 above. With a
  threshold of 40 the fit locked the far service line onto the tape.
- A sample is dropped when two white runs are about equally near the
  prediction, instead of guessing.
- The T junctions are skipped: a profile across the service line there
  runs down the centre line and the merged run is off by 6 px.

## Detector size and model (match A, 900 to 960 s, 1800 frames)

Players per frame after the court filter, before any roster logic
(2026-12-03, first version of the players stage):

| detector | imgsz | infer ms/frame | frames with 4 players | frames with 2 |
|---|---|---|---|---|
| yolo11n | 960 | 8.0 | 1401 | 30 |
| yolo11n | 1280 | 10.9 | 1322 | 30 |
| yolo11s | 960 | 10.3 | 1463 | 4 |
| yolo11s | 1280 | 17.0 | 1494 | 9 |

After the roster rework (per-track heights, swap guard, off-court
following), same minute:

| detector | frames with 4 players | P3 (far left, smallest) present | handovers | swaps let go |
|---|---|---|---|---|
| yolo11n 960 | 1463 (81 %) | 85 % | 11 | 7 |
| yolo11s 960 | 1666 (93 %) | 94 % | 12 | 12 |

Decision: yolo11s at 960. The far players are 80 to 100 px tall and the
nano model drops them about twice as often; 3 ms per frame is nothing
against the 60-minutes-in-60-minutes budget (80 fps measured end to end on
the RTX 3050 including decoding). 1280 does not pay.

## Why the players stage looks the way it does (match A)

Found by reading the first minute frame by frame:

- A person in the corridor behind the left glass maps 0.7 to 1.4 m outside
  the side wall. A 1.5 m margin took him as a player; 0.7 m does not. The
  openings next to the net posts get 2 m because players step out there.
- The far-left player spends a quarter of this minute outside the court
  (fetching balls through the opening). Following a labelled player up to
  4 m outside, flagged off court, keeps his label; only an inside candidate
  may receive a label.
- A static false "person" at the left net post (a bag, confidence 0.1 to
  0.3) took a free slot and then two real players swapped labels in a
  chain. Hence `min_conf` 0.35 for new assignments, and a candidate out of
  reach of every held slot waits for an empty slot instead of taking a
  held one.
- ByteTrack swaps ids between the near player at the net and the far
  player behind them about once per minute. Positions make this obvious:
  the slot would jump 12 m between frames. The roster lets go of an alive
  track that jumps beyond reach (2 m + 4 m/s x time) and re-matches by
  position.
- A near player's head hides the far player's legs; the box bottom climbs
  and the foot point maps behind the far wall. The feet are then placed
  from the box top with the track's own median height of the last 3 s
  (about 170 extrapolations per minute). A global "height by row" line
  cannot do this job with a low camera: the head row hardly changes with
  depth (slope 0.78 px of height per row here, horizon at row 318), so a
  cut box looks like a smaller person further away.
- The net is not an occluder: the mesh is see-through, feet are visible
  behind it; a net-band rule fired 500 times a minute and was removed.

## Identity over ten minutes (600 to 1200 s, all matches, 2026-12-14)

`padelcam players` with and without `--no-reid` on the same tracks. Share
relabelled is the label-time the decode changed against the online roster.
Errors are counted on an identity sheet (`tools/identity_sheet.py`): 40
evenly spaced crops per label, 160 per match, judged by eye.

| match | segments | relabelled | left unlabelled | wrong crops, roster | wrong crops, re-ID | label jumps beyond reach, roster / re-ID |
|-------|---------:|-----------:|----------------:|--------------------:|-------------------:|------:|
| A     | 318 | 424 of 2354 s (18 %) | 35 s | far pair crossed for ~7 min | 0 / 160 | 5 / 0 |
| B     | 451 | 696 of 1990 s (35 %) | 38 s | far pair crossed from 11:00; all four after the change of ends | 1 / 160 (a spectator box) | 3 / 0 |
| C     | 263 | 1111 of 2309 s (48 %) | 25 s | labels move between people every minute | 0 / 160 | 2 / 0 |

A label jump beyond reach: between two frames under one label the track
changes and the feet move more than 2 m + 4 m/s x gap (gap up to 5 s),
with no edit cut in between.

What it took, in the order the failures showed up:

- **Segments must be appearance-pure.** ByteTrack swaps the ids of two far
  players standing close without the position jump the roster checks for,
  so one "segment" held two people for 100 s and no labelling of it could
  be right. Segments end at the first missed frame and are split again
  where the mean descriptor of 15 boxes before and after differs by more
  than 0.35.
- **Models from inliers only.** Re-estimating a label's model from every
  segment decoded as it blended the mistakes back in, and the next round
  undid the first one's corrections. Only segments within 0.3 of the
  previous model rebuild it.
- **Anchors from one moment.** Each label's longest segment was the first
  seed; in B the far pair's labels had swapped once, so P3's and P4's
  longest segments were the same red player and the fourth player had no
  model. The seed is now the moment all four labels are seen on four
  different tracks with the most clean boxes: those are four people.
- **Allow "none".** A 2.4 s piece cut across a tracker swap overlapped
  both neighbours; with four labels it could take none of them, and it
  blocked swapping the minute before it. Leaving a segment unlabelled
  costs 1 + 0.5 per second, so only short pieces stand aside (6 to 30 s
  in ten minutes).
- **The padel rule.** Colour histograms cannot tell a dark shirt far away
  from another dark shirt close up (B: black near vs dark green far, both
  about 0.3 from each other's model). Teams come from the anchor moment
  (the two labels on one half); two labels seen at once pay 0.5 per second
  they break "partners share a half, opponents do not". After the change
  of ends in B all four players now carry their labels across.

- **The serve.** Partners cannot be told apart by the team rule, and in B
  the far pair (black and navy) look alike from 15 m: the tracker swapped
  them when they met in the middle before a point (18:31) and again
  (18:59), and colour kept the swap. The rules of the serve do not depend
  on clothes: each partner receives on their own side for a whole set,
  and one player serves a whole game. `padelcam.serves` finds serves from
  positions alone (server behind the service line, partner near the net,
  receivers deep on either side, all still for 0.4 s), and the decoder
  pays 8 for a receiving pair on other sides than at its last receive, or
  for a new server within a game (same pair, under 60 s). The state
  carries the last serving pair and server and each pair's left receiver.
  The fix for B came from one serve, 18:38, whose far receivers stood on
  the wrong sides under the old labels.
- **Sides are the players' own.** A far player faces the camera: their
  left is the camera's right. The first version compared camera x and
  demanded a swap at every change of ends; it relabelled the correct
  minutes to break 18:31 to 18:59 the other way.

- **No teleports.** The user saw two far players' boxes swap across the
  court at 18:28 in B, as one turned round (lost) and the other stood at
  the back glass in front of the crowd. Neither the tracker nor the
  roster did that: the decoder did. The serve at 18:38 rightly asked for
  the pair's labels to be swapped, and with no notion of motion the
  decoder swapped them at the nearest segment boundary, 5 m apart. Now a
  label that starts a segment further from where it was last seen than a
  player could run (2 m + 4 m/s x gap, forgotten after 5 s) pays 10 plus
  1 per metre beyond.
- **Cut where players part.** The real exchange was at 18:31, where the
  two met within a metre and ByteTrack left with their ids swapped inside
  one track, no jump, and far away no colour change either. Segments now
  also end where a track parts from another player it was within 1 m of,
  so the decode has a boundary exactly where a swap is possible.
- **Models per half.** With that boundary available the decode swapped
  the pair at the next meeting (18:59) too, because colour wanted it: the
  navy shirt far away is nearer the black one seen close up (0.24 to 0.31)
  than the navy one close up (0.34 to 0.52), while far navy against far
  black is 0.28 to 0.37 with far black within 0.05 to 0.11 of itself.
  Each label now has a model per half; a pair's model for a half it was
  not seen on at the anchor moment comes from splitting its segments
  there into two colour clusters, named by the decoded majority.
- **Serve rules at different prices.** A far "serve" at 19:20 in B was
  the receivers (the near server stood in the corner, his partner back
  too), so the server rule saw a server change within a game. The
  receiving rule never misfired; it costs 8, the server rule 3, and the
  partner must stand within 4.5 m of the net (measured 3.4 to 4.4 m).

Serves found in ten minutes: A 36, B 23, C 38 (B checked by eye: the near
serves are right, the server holding the ball; about half of B's points
have no serve found, mostly with a near receiver out of frame or the
server walking in until the hit). Missing serves cost nothing; a false one
costs at most one rule's price.

- **Edit cuts.** C is an edited upload: the time between points is cut
  out, nine times in these ten minutes, and the next point starts with
  everyone elsewhere. The motion rule then refused the true labels, and C
  left 99 s unlabelled. `padelcam cuts` finds them from the picture: the
  share of pixels that change by more than 25 grey levels is 1.9 to 4.4 %
  at C's cuts and at most 0.2 % in play in A and B; the mean change,
  which first looked like the measure, is fooled by encoder refreshes (B
  steps every 2 s). A camera knock in A (3.2 % of pixels) is told apart
  by spread: it changes 37 % of a 16 x 9 grid of cells, the cuts 10 to
  19 %. Result: A 0 cuts, B 0, C 9 of the 10 found by eye (the missed one,
  13:06.20, moves only two far players: 0.6 % of the frame). At a cut the
  roster lets go of every track and the decode waives the motion cost and
  starts new segments. C: 99 s unlabelled down to 25 s, and its first
  half-minute, red and white swapped before, is right.

Left over: in B a spectator box taken as a player at 12:17 (court filter,
not identity). The ball will tighten serve times and find the missed ones.
