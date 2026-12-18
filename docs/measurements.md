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

## Ball (2026-12-17)

Hand labels on frames through 5 minutes of each test window (every
frame on D), measured within 10 px. "Found" is the share of labelled visible
frames with a ball reported there; "false" the share of reported balls
with no labelled ball within 10 px. Balls of other courts and balls
carried in a hand are dropped first (`padelcam ball-eval --court
--tracks`); gaps up to 0.3 s are filled along the fitted flight.

| weights | A 25:00-30:00 (514 frames) | C 20:00-25:00 (509) | D 20:00-25:00 (428) |
|---|---|---|---|
| WASB tennis, as published | 61.7 % found, 19.3 % false | 49.9 / 1.2 | |
| fine-tuned on A 20:00-25:00 | 82.3 / 4.5 | 66.8 / 3.4 | |
| fine-tuned on A and C2 (C's venue, the next court) | 85.0 / 4.0 | 84.1 / 4.3 | 88.8 / 24.5 |
| the same, reflection filter (default) | **85.0 / 3.7** | **84.1 / 4.3** | **89.3 / 20.4** |

The brief asks for 80 % found and under 5 % false on A and C: met. D is
the fresh match (a third venue, nothing trained on it). It finds the
ball as well, but 20 % of what it reports is not our ball:

- D films through glass. The detector sees, in that glass, the court
  behind the camera, and through the far glass the match on the next
  court. Of the 98 false reports, 72 are that match's ball, small and
  white above the far baseline, mostly while our ball is out of play.
- The reflection filter came from D 10:00-15:00 (not the test window):
  a blob where our ball would be at least 5 px wide but which stands out
  from the median of the frames 0.2 and 0.4 s around it by less than 100
  grey levels is a reflection (real near balls on A and C stand out by
  150 or more). On D the ghosts on our floor went from 28 to 2 and on the
  right glass from 12 to 3; on A and C it dropped nothing that was
  right.
- Fine-tuning on one venue does not carry to another: A-only weights
  found 67 % on C. One more labelled window from C's venue (C2, a
  different match on the next court) brought C to 84 %.

The detector is WASB (BMVC 2023, MIT licence), re-implemented in
`padelcam.ball.wasb`: three frames at 512 x 288 in, a heatmap per frame
out; each frame is seen in three windows and its heatmaps averaged.
Fine-tuning (`padelcam ball-train configs/ball_train.json`) runs on
288 x 288 crops with a masked focal loss and fits the 4 GB GPU.

## Hits (2026-12-17)

A hit is a racket touch of the ball in play; labelled by hand in four
5-minute windows (A 20:00 and 25:00, C 20:00, D 20:00) with
`tools/hit_labeler.py`. Right when within 0.3 s of a labelled hit.

The candidates are the corners of the ball's path, events in its gaps,
where a track starts or ends, and hits inferred where a reappearing
ball is followed back to a player. Each gets a hitter (the smallest
player box at the ball; the pose decides when players of both halves
are at it) and features: ball motion, wrist and arm swing over three
frames, the serve formation, and the click of the ball when the
recording has sound. Gradient-boosted trees score them; a chain decoder
picks the hits (pairs take turns, a new rally costs more).

| | picture only, recall / precision | picture and sound |
|---|---|---|
| A and C, each window left out of training in turn | 83.7 / 77.2 % | 85.7 / 84.6 % |
| D, frozen models, run once | 81.8 / 59.4 % | 89.6 / 63.9 % |
| A and C, only hits inside found rallies | 82.9 / 85.6 % | 84.1 / 92.1 % |
| D, only hits inside found rallies | 81.8 / 75.0 % | 89.6 / 81.2 % |

Most of D's false hits are between points: players knocking balls to
each other with the racket, and the ball of the match behind the far
glass. Hits outside every rally are dropped, which is where the rally
stage pays for itself. Sound helps (the click of the ball), but many
club cameras record none: it is used when the recording has it, and
every number is given without it too.

Tried and dropped: counting moving balls, player speed, stacking a
second model, ball continuity between chained hits.

## Rallies (2026-12-18)

Rallies labelled in the same windows as the hits (the first hit and
where the ball goes dead). A found rally is matched to the labelled
one it overlaps most; start and end are right within 2.5 s.

How a rally is found: the pose of all four players four times a second
(`padelcam poses`) gives the log-odds that the ball is in play (players
crouch, raise the racket, follow the ball; between points they walk,
straighten up, turn away). A stretch in play, with the hits in it and
up to 2 s before it, is a rally; it ends where the ball stops at the
net, else 1.1 s after the last hit. An edit cut ends a rally. A fault
serve leaves no stretch in play: a lone hit from the serve formation is
a one-serve rally when the ball leaves like a serve (far server: soon
several heights of the player away; near server: up above the elbows on
the unbroken path from the hit).

| | rallies found / labelled | start within 2.5 s | end within 2.5 s |
|---|---|---|---|
| A (10 min), picture only | 38 / 37 | 33 / 33 | 28 / 33 |
| A (10 min), picture and sound | 37 / 37 | 32 / 34 | 30 / 34 |
| C (5 min), picture only | 20 / 22 | 17 / 18 | 18 / 18 |
| C (5 min), picture and sound | 21 / 22 | 18 / 19 | 18 / 19 |
| D (5 min), picture only | 18 / 18 | 14 / 17 | 15 / 17 |
| D (5 min), picture and sound | 18 / 18 | 15 / 17 | 16 / 17 |

A and C: each window left out of training in turn; D: frozen models.
Median errors are 0.03 to 0.08 s at the start and 0.2 to 0.7 s at the
end. No found rally overlaps two labelled ones or the next found one
(the shortest labelled pause is 2.8 s). 1 s was the first tolerance;
an end is fuzzy (a ball into the net may still roll, a ball out is
called a moment later), and what the report needs is rallies that do
not run into each other.

What was tried, in order:

- Ends from the last hit: right whenever the last hit is right. The
  errors were wrong last hits (dead-ball touches, pats between points
  chained on, missed hits splitting a rally). A learned end time and a
  false-hit filter did not help: too few rallies to learn from.
- The in-play stretch from the players' pose fixed split rallies and
  cut hits between points.
- The net stop (the ball breaks its path within 0.7 m of the net and
  stays within 1.5 m of it for 0.5 s) is precise, no false one among
  193 hits in play, but ends only about a fifth of the rallies.
- Edit cuts: C's upload jumps from one point's end to the next serve,
  which glued pats between points onto the serve. Cuts now end rallies
  and stop the pose windows: both boundaries within 2.5 s on A and C
  went from 82 to 86 %.
- Lone serves: with any lone formation hit taken as a serve, A and C
  got up to 6 rallies more, most of them false; the server bounces the ball off the floor
  before serving. The ball's flight tells them apart: it stays at the
  player, below the elbows. After a bounce D's track can jump to a
  reflection high up, so only the unbroken path counts. C got one
  rally back, D one; none false.

Left over: a near server whose ball and racket leave the frame at the
bottom (A 27:01, D 20:02), and rallies whose serve has no candidate or
no hitter (C 22:43, 24:14).

## Speed (A 25:00-30:00, 2026-12-18)

Every stage on 5 minutes of A (1080p at 60 fps, processed at 30 fps),
RTX 3050 laptop GPU (4 GB), 16 CPU threads:

| stage | seconds |
|---|---|
| `track` (players, YOLO11s at 960, appearance) | 148 |
| `ball` (WASB, every processed frame) | 296 |
| `cuts` | 55 |
| `players` | 54 |
| `hit-candidates` (path, pose crops, sound, flight, net stops) | 67 |
| `poses` (all four players, four times a second) | 52 |
| `rallies` | 1 |
| total | 673 |

2.2 times slower than real time; the brief asks for real time. GPU
memory peaked at 363 MB. Decoding the video is not the cost (5 minutes
of 1080p60 read in 22 s); the ball network is, at 23 ms a frame, and
batching windows does not change that (the GPU is busy, not waiting).
`rallies` used to rebuild the ball track (20 to 28 s); the net stops and
the ball's flight after each hit are now stored by `hit-candidates`.
