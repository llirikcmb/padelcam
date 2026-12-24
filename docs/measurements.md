# Measurements

The numbers behind the defaults: what each stage scores now, why its
rules and thresholds are what they are, what was tried and dropped, and
what is left. The matches are listed in the README ("Footage and
licences"). The full history of these measurements, step by step, is in
git: `git show 0b9f82a:docs/measurements.md`.

Hand labels cover 5-minute windows: A 20:00, 25:00 and 40:00, C 20:00,
C2 30:00 and D 20:00 for hits and rallies; A 25:00, C 20:00, D 20:00 and
C2 50:00 for the ball (`data/labels/`). A, C and C2 are scored by models
trained without the window in question; D by frozen models, nothing
tuned on it.

## Court calibration

`make fit`: rough clicked points refined on a clean plate (the median of
15 frames over the match) by a joint lens and homography fit. RMS in px
per feature; every sample within 10 px except where noted.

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

Drift (`make drift`, every 10 minutes): 0.8 to 1.0 px on A, 0.3 to
0.6 px on B, 0.2 px on C; no camera moved. A synthetic 6 px shift reads
over 3 px.

Decisions:

- The net bottom is a feature: without it A's net was 5 px (0.3 m) off.
- Contrast threshold 25, no smoothing of line profiles: C's far service
  line stands only 45 grey levels above the turf; at 40 the fit locked
  onto the net's top tape 10 px away.
- A sample with two white runs about equally near the prediction is
  dropped; T junctions are skipped (the merged run is 6 px off).

## Players

YOLO11s at 960 px: on A's minute 900-960 s it keeps all four players in
93 % of the frames against 81 % for YOLO11n, whose far players (80 to
100 px tall) drop out twice as often. 1280 px does not pay.

Decisions, each from a failure seen on A:

- Court filter: 0.7 m outside the side walls (a person in the corridor
  maps 0.7 to 1.4 m out), 2 m at the openings by the net posts.
- A labelled player is followed up to 4 m outside the court (fetching
  balls); only a candidate inside may take a label.
- `min_conf` 0.35 for new assignments: a bag at the net post (0.1 to
  0.3) took a free slot and set off a chain of swaps.
- A track that jumps beyond reach (2 m + 4 m/s x time) is let go and
  matched again by position: ByteTrack swaps a near and a far player
  about once a minute.
- Feet hidden by a near player: placed from the box top with the track's
  median height over the last 3 s.
- The net is not an occluder (the mesh is see-through).

## Identity

Ten minutes of each match (600 to 1200 s), with and without re-ID. Wrong
crops judged by eye on 160 crops per match (`tools/identity_sheet.py`).

| match | wrong crops, roster only | wrong crops, re-ID | label jumps beyond reach, roster / re-ID |
|---|---|---|---|
| A | far pair crossed for ~7 min | 0 / 160 | 5 / 0 |
| B | far pair crossed from 11:00; all four after the change of ends | 1 / 160 (a spectator box) | 3 / 0 |
| C | labels move between people every minute | 0 / 160 | 2 / 0 |

Decisions (`padelcam.people.identity`), in the order the failures showed up:

- Segments are appearance-pure: they end at a missed frame, where the
  mean descriptor of 15 boxes before and after differs by over 0.35,
  and where a track parts from a player it was within 1 m of (ByteTrack
  swaps two far players there without a jump).
- A label's model is rebuilt only from segments within 0.3 of it;
  rebuilding from all blended mistakes back in.
- Seeds come from the moment all four labels are on four different
  tracks; longest segments seeded the same player twice on B.
- A segment may stay unlabelled at 1 + 0.5 per second.
- Partners share a half, opponents do not: 0.5 per second. Colour alone
  cannot tell a dark shirt far away from another close up.
- Serves (`padelcam.people.serves`, from positions only): a receiving pair on
  other sides than at its last receive costs 8, a new server within a
  game 3; the partner within 4.5 m of the net. Sides are the players'
  own (a far player's left is the camera's right). Serves found in ten
  minutes: A 36, B 23, C 38; missed ones cost nothing.
- No teleports: a label starting further than a player could run
  (2 m + 4 m/s x gap, up to 5 s) costs 10 + 1 per metre.
- A model per half for each label: far navy is closer to near black
  than to near navy.
- Edit cuts (`padelcam cuts`): pixels changing by over 25 grey levels,
  1.9 to 4.4 % at C's cuts and at most 0.2 % in play on A and B; a
  camera knock is told apart by spread (37 % of a 16 x 9 grid against
  10 to 19 %). C: 9 of 10 cuts found; unlabelled time 99 s to 25 s.

Open: swaps per hour not reported; a spectator box taken as a player on B
(12:17, the court filter).

## Ball

Found: share of labelled visible frames with a ball reported within
10 px. False: share of reported balls with no labelled ball within
10 px. Gaps up to 0.3 s are filled along the fitted flight.

| track | A 25:00 | C 20:00 | C2 50:00 | D 20:00 |
|---|---|---|---|---|
| WASB tennis weights, as published | 61.7 / 19.3 | 49.9 / 1.2 | | |
| fine-tuned on A 20:00 | 82.3 / 4.5 | 66.8 / 3.4 | | |
| fine-tuned on A and C2 20:00 | 85.0 / 4.0 | 84.1 / 4.3 | | 88.8 / 24.5 |
| + reflection filter, tracker rules | 86.4 / 3.9 | 83.9 / 4.3 | 88.5 / 18.2 | 87.8 / 16.7 |
| + in-play rules 1 to 3 | 86.2 / 3.7 | 83.7 / 3.8 | 88.3 / 10.1 | 87.4 / 11.4 |
| + see-through, far-wall bounces (now) | **86.2 / 3.7** | **83.7 / 3.8** | **88.3 / 9.0** | **87.4 / 9.7** |

D's earlier rows were scored before two label fixes (D 20:45.2, 20:06.0;
0.4 points at most). Inside rallies plus a second either side, what the
videos show: A 2.6 %, C 2.2 %, D 5.6 % false (2 of D's 16 a ball in a
hand).

Decisions:

- Fine-tuning does not carry across venues: A-only weights found 67 % on
  C; one labelled window from C's venue (C2) brought C to 84 %.
- Reflections: a blob where our ball would be at least 5 px wide that
  stands out from the median of the frames 0.2 and 0.4 s around it by
  under 100 grey levels (our ball: 100 to 170). Set on D 10:00, outside
  its test window. The final track tests down to 3 px: no tracklet on
  A, C or C2 50:00 in the 3 to 5 px band stands out by under 100; below
  3 px our ball does (down to 60 on C).
- Tracker: no move between tracklets faster than 300 px a frame (within
  one, at most 268); a flight fitted below the floor counts as another
  court's only if no path inside ours fits within 2 px. No switch to a
  light tracklet (weight under 1) the ball could only reach faster than
  twice its median speed + 10 px a frame: our ball hidden in a hand went
  over to a shoe or the next court's ball. Without the lightness test A
  fell to 52 % found.
- In-play rules (`padelcam.ball.foreign`, final track only; the hit
  candidates are found before the poses): small, faint and outside, kept
  at one of our players' hands (without that, C lost 3 points: a far
  server's bounces); a shoe; outside between rallies, kept at one of our
  players or coming out of the picture's edge into our near half (a
  lob), in-play stretches under 1.2 s left out (a server bouncing the
  ball). Thresholds set on A, C and C2 50:00.
- Bounces beyond the far wall: our ball never meets the floor above the
  foot of the far wall in the picture. A turn there (3 points down and 3
  up at 25 px/s or more, no step over 500 px/s, 15 px above the foot,
  no player box at it) drops the tracklet, or both tracklets if the
  tracker cut the path at the turn (within 0.16 s). Every case on C2
  50:00 and D was watched: another court's ball.

Tried and dropped:

- The wrist or a player at any point of a tracklet, or its first and
  last three: 12 to 14 more false frames on C2 50:00 (the next court's
  ball passes our far players' hands in the picture).
- Keeping a tracklet that continues the track within 5 px: D +2 false.
- The far-wall test on every side of our floor: it dropped our ball off
  the side walls of the near half.
- The pause rule on stage 7's rallies instead of the in-play stretches
  ±1 s: D found 84.3 %, false not lower (a far server's bounces join the
  serve's tracklet; a missed rally puts its ball in a pause). With the
  serve's tracklet kept: D 86.9 / 10.1.
- More training windows: E 30:00 (A 86.4 / 4.7, C 85.1 / 6.7, D 86.4 /
  20.3) or C2 50:00 (A 88.3 / 5.4, C 83.3 / 5.8, D 86.0 / 16.4); both
  more false on A and C. The A and C2 weights stay.
- A window of three frames every second or third frame: found on A 85.2
  and 84.6 %, false up to 6.9 %.

Open on D: the next court's ball in or just after a rally, too strong
for the small-and-faint rule and too short for the flight test; our ball
in a hand.

## Hits

Right when within 0.3 s of a labelled hit.

| | picture only, recall / precision | picture and sound |
|---|---|---|
| A, C and C2, each window left out in turn | 86.3 / 77.4 % | 89.8 / 80.3 % |
| D, frozen models | 87.0 / 61.5 % | 90.9 / 67.3 % |
| A, C and C2, hits inside found rallies | 85.0 / 88.0 % | 88.4 / 87.8 % |
| D, hits inside found rallies | 87.0 / 72.0 % | 90.9 / 77.8 % |

The tree models move by 1 to 2 points between seeds; a change is judged
on the average of six runs. Timing: median offset 0.00 s, 90 % within
0.07 s. C2 is the hardest window: adding it and A 40:00 moved the scores
more than any change.

Decisions:

- Hits outside every rally are dropped: most of D's false hits are
  balls knocked about between points and the next court's ball.
- Sound (the click on the racket) is used when the recording has it;
  every number is also given without it.
- Hidden hits: a gap whose arcs do not join is followed back to a
  player, whose box may be lost for up to 0.5 s. It must send the ball
  0.14 frame heights away within 1 s, not leave and re-enter at an edge,
  and not come with two more within 1 s (floor bounces before a serve,
  a ball rattling in a corner).
- A near player who steps out at the side is held just outside the
  picture for up to 10 s (box as tall, 0.4 as wide); 11 of 13 hits with
  no box at the ball were such players.

Tried and dropped: counting moving balls, player speed, a second
stacked model, ball continuity between chained hits.

## Rallies

A found rally is matched to the labelled one it overlaps most; start and
end are right within 2.5 s.

| | rallies found / labelled | start within 2.5 s | end within 2.5 s |
|---|---|---|---|
| A (15 min), picture only | 59 / 58 | 53 / 54 | 46 / 54 |
| A (15 min), picture and sound | 59 / 58 | 55 / 55 | 48 / 55 |
| C (5 min), picture only | 20 / 22 | 18 / 18 | 18 / 18 |
| C (5 min), picture and sound | 21 / 22 | 18 / 19 | 18 / 19 |
| C2 (5 min), picture only | 23 / 22 | 20 / 21 | 17 / 21 |
| C2 (5 min), picture and sound | 23 / 22 | 21 / 21 | 17 / 21 |
| D (5 min), picture only | 19 / 18 | 17 / 17 | 15 / 17 |
| D (5 min), picture and sound | 20 / 18 | 18 / 18 | 17 / 18 |

Off by 2 at most per window; the extra rallies are balls knocked about
between points. Median error 0.03 to 0.04 s at the start, 0.6 to 0.9 s
at the end. No found rally overlaps the next. An end is fuzzy: one at a
catch before the next serve is a good end even outside 2.5 s.

Decisions:

- In play from the players' poses (crouch, racket up, following the
  ball) fixed split rallies and cut hits between points.
- A rally ends where the ball stops at the net (within 0.7 m, staying
  within 1.5 m for 0.5 s: no false one in 193 hits, ends a fifth of the
  rallies), at a catch, or 1.1 s after the last hit. A serve after a net
  stop starts the next rally.
- Edit cuts end rallies: start and end within 2.5 s on A and C 82 to
  86 %.
- A lone serve-formation hit is a fault serve only if the ball leaves
  like a serve; otherwise it is the server bouncing the ball.
- Catches: a track ending at a player's hands (0.15 to 0.75 of the box
  down), followed 0.3 s before, not flying off within 1.5 s, a wrist
  within 0.2 box heights. 3 of 7 such ends in labelled rallies were
  catches; the rules keep those 3 and drop the 4 others.
- A rally opens with a serve: hits before the first one with someone
  6.3 m or more from the net and every receiver in view 5.5 m or more,
  in the 2 s before it, are dropped (that stance was there before 117 of
  120 labelled rallies).

Tried and dropped: a learned end time and a false-hit filter (too few
rallies to learn from); asking that the server hit first, or that the
stance break soon after (hits put on the wrong player; the stance holds
3 to 11 s into many rallies).

Open: serves with no candidate or no hitter (C 22:43, 24:14); a fault out
followed at once by the second serve (C2 33:04); a ball passed to the
server when everyone already stands for the serve (D 22:51).

## Speed

5 minutes of A (1080p60, processed at 30 fps), RTX 3050 laptop (4 GB):

| stage | seconds |
|---|---|
| `scan`: people, ball, cuts in one decode | 183 |
| `players` | 26 |
| `hit-candidates` and `poses` side by side | 74 |
| `rallies` | 1 |
| total | 284 (0.95 times real time; 673 on 2026-12-18) |

GPU memory 620 MB at most. `make demo`, with the debug video, the report
and its videos: 474 s.

What made it: WASB with batch norms folded, channels-last and
`torch.compile` (`ball` 287 to 125 s); one decode for three stages (329
to 175 s); identity costs remembered (`players` 57 to 25 s); an exact
Jacobian in the flight fits; people detected 15 times a second with
boxes in between drawn straight (`track` 130 to 73 s; labels agree with
30 a second on 99.2 to 99.8 % of frames); pose crops in half precision
(key points 0.1 px apart).

Not done: detecting the near and far half at their own sizes (about
15 s); pose crops batched per frame (about 25 s, but key points move
2 px and the models would need training again).
