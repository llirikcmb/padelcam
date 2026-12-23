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

## Ball (2026-12-17, tracker and speed 2026-12-21, in-play rules 2026-12-22)

Hand labels on frames through 5 minutes of each test window (every
frame on D), measured within 10 px. "Found" is the share of labelled visible
frames with a ball reported there; "false" the share of reported balls
with no labelled ball within 10 px. Balls of other courts and balls
carried in a hand are dropped first (`padelcam ball-eval --court
--tracks`, and since 2026-12-22 `--positions --poses --cuts` for the
in-play rules); gaps up to 0.3 s are filled along the fitted flight.

| weights | A 25:00-30:00 (514 frames) | C 20:00-25:00 (509) | D 20:00-25:00 (428) |
|---|---|---|---|
| WASB tennis, as published | 61.7 % found, 19.3 % false | 49.9 / 1.2 | |
| fine-tuned on A 20:00-25:00 | 82.3 / 4.5 | 66.8 / 3.4 | |
| fine-tuned on A and C2 (C's venue, the next court) | 85.0 / 4.0 | 84.1 / 4.3 | 88.8 / 24.5 |
| the same, reflection filter | 85.0 / 3.7 | 84.1 / 4.3 | 89.3 / 20.4 |
| the same, no jumps, fits below the floor | 86.6 / 4.3 | 84.1 / 4.3 | 89.5 / 19.4 |
| the same, no teleports to faint tracklets | 86.6 / 4.1 | 83.9 / 3.8 | 88.3 / 16.4 |
| the same, network compiled, players at 15 fps (see Speed) | 86.4 / 3.9 | 83.9 / 4.3 | 87.9 / 16.4 |
| the same, D 20:45.2 relabelled (the next court's ball) | 86.4 / 3.9 | 83.9 / 4.3 | 87.8 / 16.7 |
| the same, in-play rules | 86.2 / 3.7 | 83.7 / 3.8 | 87.4 / 11.6 |
| the same, D 20:06.0 relabelled (our ball, dropped from a hand) | 86.2 / 3.7 | 83.7 / 3.8 | 87.4 / 11.4 |
| the same, reflections caught down to 3 px | 86.2 / 3.7 | 83.7 / 3.8 | 87.4 / 10.3 |
| the same, bounces beyond the far wall (default) | **86.2 / 3.7** | **83.7 / 3.8** | **87.4 / 9.7** |

The brief asks for 80 % found and under 10 % false on A and C: met.
D is the fresh match (a third venue, nothing trained on it). It finds
the ball as well, and 9.7 % of what it reports is not our ball (17 %
before the in-play rules):

- D films through glass. The detector sees, in that glass, the court
  behind the camera, and through the far glass the match on the next
  court. Of the 98 false reports before the filters below, 72 were that match's ball, small and
  white above the far baseline, mostly while our ball is out of play.
- The reflection filter came from D 10:00-15:00 (not the test window):
  a blob where our ball would be at least 5 px wide but which stands out
  from the median of the frames 0.2 and 0.4 s around it by less than 100
  grey levels is a reflection (real near balls on A and C stand out by
  150 or more). On D the ghosts on our floor went from 28 to 2 and on the
  right glass from 12 to 3; on A and C it dropped nothing that was
  right.
- Tracker (2026-12-21), from the review of hits found 0.3 to 0.6 s off
  (C2 34:00): while our ball was hidden behind a player the track went
  over to the next court's ball through the side glass, 860 px away in
  one frame. Within a tracklet the ball moves at most 268 px a frame
  (25 fps); going straight from one tracklet to another faster than
  300 px a frame is now not allowed. And the other-court test threw
  out 11 tracklets of our ball in the three labelled windows: in 7 the
  fitted flight was below the floor (the window held a hit or a
  bounce, no flight). A fit below the floor now counts as outside only
  if no path inside our court fits the points within 2 px. A got 4 of
  them back. Left: a lob straight up from the far half (D 21:07) fits
  2.6 m behind the far wall, like D's next-court balls through the far
  glass, and is still dropped.
- Teleports (2026-12-21), from the review of D's extra rallies: when
  our ball went into a hand or behind a racket, the track went over to
  a faint tracklet behind the far glass (a shoe or the ball of the next
  court) a few frames later, and the hits saw our ball fly off: a hit
  at a pre-serve bounce (D 20:55), a hidden hit (21:00.76) and, to keep
  the pairs taking turns, a hit at the top of a lob (21:00.00). Such a
  tracklet starts with a jump and then all but stands (61 then 3 px a
  frame). The track no longer goes to a tracklet lighter than 1 (a few
  faint peaks) that the ball, last seen up to 1 s before on another,
  would have reached faster than twice its own median speed plus 10 px
  a frame; it is dropped and the choice made again. Without the
  lightness test the rule cut our ball too (A 52 % found): a tracklet's
  last point is often not the ball, so big jumps happen between two
  true tracklets as well. Labelled points of the dropped tracklets:
  almost none are our ball. The catch at D 21:00.64 now ends the track,
  and so the rally.
- In-play rules (2026-12-22, `padelcam.ball.foreign`), from a look at
  D's false reports: of 57 labelled frames with no ball but a ball
  reported, 48 were behind the far glass, 6 on our court and 3 beyond a
  side wall; 43 between rallies; the next court's ball and players, our
  far players' shoes, the scoreboard. Three rules on the final track,
  with what the later stages know (the in-play model from the poses,
  our players' boxes and wrists): a small faint tracklet mostly outside
  our court is dropped unless it starts or ends at one of our players'
  hands; a tracklet at a person's feet that does not move up or down in
  the box is a shoe; between rallies a tracklet mostly outside our court
  is dropped unless it starts or ends at one of our players. Thresholds
  set on A, C and a third window, C2 50:00-55:00 (labelled for it: the
  most flicker of the next court's ball of C2's hour):

  | rules | A | C | C2 50:00 | D |
  |---|---|---|---|---|
  | none | 86.4 / 3.9 | 83.9 / 4.3 | 88.5 / 18.2 | 87.8 / 16.7 |
  | small, faint and outside | 86.2 / 3.9 | 83.9 / 4.3 | 88.3 / 11.3 | 87.4 / 13.1 |
  | all three | 86.2 / 3.7 | 83.7 / 3.8 | 88.3 / 10.1 | 87.4 / 11.6 |

  Without the wrist exception C lost 3 points of found (a far player's
  bounces before the serve). The review of the true balls the rules
  dropped on D gave two exceptions to the pause rule, neither of which
  fires on A, C or C2 50:00: a tracklet that starts at an edge of the
  picture and reaches our near half keeps its link to a player out of
  the picture (a lob from the far half falling into the near corner
  after a point, the ball back from that corner, D 24:25-24:28); and
  in-play stretches shorter than 1.2 s are a server bouncing the ball,
  not a rally (C2 54:04: the next court's ball counted as in play). The
  same review found D 20:45.2 labelled on the next court's ball, now
  relabelled. Tried and left out: the wrist or a player checked at any
  point of a tracklet, or at its first and last three (one more true
  ball on A, 12 to 14 more false frames on C2: the next court's ball
  often passes our far players' hands in the picture); a tracklet that
  continues the track within 5 px kept (C2 +2 found, +1 false; D +2
  false, as it carried the next court's ball on). Left: our ball by our
  far players at the back glass is outside in the picture too, and
  only the wrist tells it apart (C2 54:05, D 23:05: a far server's
  bounces, split into tracklets at the top; the slow ball after a
  point). The rules need the poses, so the hit candidates, found while
  the poses are made, do without them; the report's track takes 0.5 s
  longer.
- Reflections further off (2026-12-22), from the review of what D still
  reports: after a ball into the net at D 20:13 the track followed a
  reflection of the court behind the camera across our near half. The
  reflection test asked only where our ball would be at least 5 px wide;
  there it was 3.8 px, and the blob stood out from the frames around it
  by 52 grey levels where our ball does by 100 to 170. On A, C and C2
  50:00 no tracklet of the final track where our ball would be 3 to 5 px
  wide stands out by less than 100, true or false (under 3 px our ball
  on C does, down to 60); so the final track now applies the test down to
  3 px. Nothing changes on A, C and C2 50:00; on D 5 false frames go,
  nothing found is lost. What D still reports wrongly (49 frames before
  this): 30 the next court's ball outside our court (19 in or just after
  a rally, too strong for the small-and-faint rule and too short for the
  flight test; 14 by our far players at the back glass, where the
  player test lets it through), 8 our ball in a hand (labelled carried),
  5 another object while our ball is seen, the rest shoes, a blob on the
  floor, a ball on the court to the left passing over the scoreboard.
- Bounces beyond the far wall (2026-12-22). Watching the next court's
  balls behind the far glass, they often hit the floor there and bounce
  up: in the picture the ball comes down, turns at its lowest point and
  goes up again, and that turn lies above the foot of our far wall,
  where our ball never meets the floor. Such a tracklet goes whole,
  before the bounce and after, unless one of our players' boxes is at
  the turn (our far players' overheads turn there too). The turn needs
  3 points down and 3 up, at least 25 px/s each way, no step faster
  than 500 px/s around it (on C2 50:00 a tracklet of our ball took in
  one point of another, 68 px off, and turned there), and 15 px or more
  above the wall's foot. Found on C2 50:00 11 times, on D 10; each was
  watched: another court's ball. Nothing changes on A and C; C2 50:00 false 10.1 % to
  9.0 %, D 10.3 % to 9.7 %, nothing found lost. The tracker often cuts
  the path at the turn (one tracklet ends falling, the next starts
  rising within 0.16 s); taken as one path, as the eye sees it, that
  finds 2 more on C2 50:00 and 2 on D (one a ball met by a racket over
  there, not the floor). They are not in the labelled frames: no score
  moves. The
  test was first tried off all sides of our floor: it threw out our
  ball off the side walls of the near half, so only the far wall.
- Tried and not used: the pause rule on the final rallies (stage 7's
  rallies.csv, serve to end) in place of the in-play stretches widened
  by 1 s. A and C do not change, C2 50:00 false 9.0 % to 8.7 %; on D our
  ball is lost in 13 frames (found 87.4 % to 84.3 %), and false does not
  drop. The tracker joins a far server's bounces before the serve to
  the serve itself, so most of that tracklet lies before the rally
  starts; and where stage 7 misses a rally or starts it late, the ball
  of that rally falls in a pause. Half a second either side of each
  rally: D 86.7 % found, 9.5 % false. With the serve kept (a tracklet
  running into a rally's start) and the in-play stretches kept where
  stage 7 found no rally: A and C do not change, C2 50:00 8.7 %; D
  86.9 % found, 10.1 % false, more than now.
- Fine-tuning on one venue does not carry to another: A-only weights
  found 67 % on C. One more labelled window from C's venue (C2, a
  different match on the next court) brought C to 84 %.
- More training windows (2026-12-22, before the D relabelling), not
  kept: E 30:00-35:00 (a fourth venue, the camera low, courts behind
  the far wall) added to A and C2: A 86.4 / 4.7, C 85.1 / 6.7, D
  86.4 / 20.3; the old weights fired on 4 % of E's frames with no ball
  (C2 28 %, D 52 %), so E had few hard cases. C2 50:00-55:00 added
  instead: A 88.3 / 5.4, C 83.3 / 5.8, D 86.0 / 16.4. Both report more
  false balls on A and C; the A and C2 weights stay. The labels are in
  `data/labels/`.

The detector is WASB (BMVC 2023, MIT licence), re-implemented in
`padelcam.ball.wasb`: three frames at 512 x 288 in, a heatmap per frame
out; each frame is seen in three windows and its heatmaps averaged.
Fine-tuning (`padelcam ball-train configs/ball_train.json`) runs on
288 x 288 crops with a masked focal loss and fits the 4 GB GPU.

## Hits (2026-12-17, five windows 2026-12-19, players out at the side, tracker and speed 2026-12-21)

A hit is a racket touch of the ball in play; labelled by hand in six
5-minute windows (A 20:00, 25:00 and 40:00, C 20:00, C2 30:00, D 20:00)
with `tools/hit_labeler.py`. Right when within 0.3 s of a labelled hit.

The candidates are the corners of the ball's path, events in its gaps,
where a track starts or ends, and hidden hits: a ball that reappears
after a gap is followed back along its arc to a player. Each gets a hitter (the smallest
player box at the ball; the pose decides when players of both halves
are at it) and features: ball motion, wrist and arm swing over three
frames, the serve formation, and the click of the ball when the
recording has sound. Gradient-boosted trees score them; a chain decoder
picks the hits (pairs take turns, a new rally costs more).

| | picture only, recall / precision | picture and sound |
|---|---|---|
| A, C and C2, each window left out of training in turn | 86.3 / 77.4 % | 89.8 / 80.3 % |
| D, frozen models | 87.0 / 61.5 % | 90.9 / 67.3 % |
| A, C and C2, only hits inside found rallies | 85.0 / 88.0 % | 88.4 / 87.8 % |
| D, only hits inside found rallies | 87.0 / 72.0 % | 90.9 / 77.8 % |

Most of D's false hits are between points: players knocking balls to
each other with the racket, and the ball of the match behind the far
glass. Hits outside every rally are dropped, which is where the rally
stage pays for itself. Sound helps (the click of the ball), but many
club cameras record none: it is used when the recording has it, and
every number is given without it too.

Hidden hits (2026-12-19). A player hidden behind another (P3 behind P2
at A 25:45.8) or losing their box in the swing hit balls the tracker
bridged over: only a track's start was followed back. Now a gap whose
arcs do not join is too, with a player's box lost for up to 0.5 s
filled in. That found more true hidden hits and many false ones; going
over the 20 false ones that reached a rally, they were a ball bounced
on the floor before a serve or caught, a ball rattling about a corner
or at the net after the point, a lob out of the top of the picture and
a bounce off the glass behind the camera. A hidden hit now has to send
the ball 0.14 frame heights away within 1 s, must not both leave and
re-enter the picture at an edge, and must not come with two more within
1 s. Averaged over five tree seeds, against no follow-back from gaps:
with sound about the same (recall +0.4, precision -0.6 on A, C and C2;
D recall -1.3); picture only recall +0.9 on A, C and C2 and +2.6 on D,
D precision -2.6; three more rally starts right of 112, and fewer
rallies missed (picture 5.4 to 3.8, sound 3.2 to 2.8). Two serves of a
near server whose ball leaves at the bottom of the picture (A 27:01, D
20:02), missed before, are now found. Left: a ball
bounced off the glass behind the camera that comes back at the player,
not at the edge. A ball caught or picked up after the point is now a
sign of the point's end (see Rallies).

Players out at the side (2026-12-21). Of 13 labelled hits with no
player box at the ball, 11 were a near player who had stepped out of
the picture at the left or right edge: the box vanishes at an edge and
comes back at the same edge. Such a player is now held just outside the
picture until they come back (up to 10 s), a box as tall as theirs and
0.4 of it wide, and a ball at that edge is theirs; a feature tells the
trees the box is a stand-in. 6 of the 13 get a hitter. Averaged over
six tree runs (five seeds and the default): hits inside rallies, picture
only, recall 85.4 to 87.1 % at the same precision; with sound 86.9 to
87.3 %; D with sound recall 90.5 to 89.6 %. Rally starts on C one fewer
on average, from a changed first hit after retraining, not from a
player out of the picture; C 23:30 is now started by the hit of a
player out of the picture. One run of the default trees moves more
than the average (D picture only 90.9 to 88.3 %).

Tracker (2026-12-21, see Ball): no jumps to another tracklet faster
than a ball, flights below the floor kept. Averaged over six tree runs:
with sound, hits inside rallies 87.3 to 88.7 % found at about the same
precision; picture only 87.1 to 86.1 %, and D picture only precision
inside rallies 67.0 to 64.9 %; rally starts and ends within 1. The
ball is right more often, the hits barely move.

Teleports (2026-12-21, see Ball): averaged over six tree runs, picture
only, all hits 87.0 / 75.0 to 87.4 / 75.5 %, inside rallies 86.1 / 84.4
to 86.6 / 85.3 %; D precision 53.5 to 62.2 % (inside rallies 64.9 to
72.5 %), D rally starts right 15.2 to 17.0 of 18. With sound about the
same (all hits 89.5 / 80.6 to 89.3 / 80.3 %, inside rallies 88.7 /
87.1 to 88.4 / 87.2 %), D precision 63.4 to 66.2 %. One fewer rally
found on A, picture only (60.8 to 59.5 of 58; missed 2.3 to 2.8). The
table above is one run of the default trees with this and the serve
rule (see Rallies); in that run sound is a little below the earlier one
(89.6 / 81.0 %), within what the tree seeds move.

Speed (2026-12-21, see Speed): players detected at 15 frames a second
instead of 30 (the boxes between drawn in a straight line), the ball
network compiled, pose crops in half precision; models retrained.
Averaged over six tree runs, against the same runs before: picture
only, all hits 87.4 / 75.5 to 86.7 / 76.9 %, inside rallies 86.6 / 85.6
to 85.5 / 87.6 %; D 89.8 / 62.2 to 87.7 / 61.7 % (inside rallies 89.8 /
72.5 to 86.8 / 71.9 %). With sound 89.3 / 80.3 to 89.6 / 80.3 %, inside
rallies 88.2 / 87.2 to 88.0 / 87.3 %; D 89.6 / 66.2 to 90.9 / 68.5 %.
Rally counts, starts and ends move by less than one per window on
average. The table above is one run of the default trees.

Timing (2026-12-21). Of 448 hits found and labelled, the median offset
is 0.00 s and 90 % are within 0.07 s. 6 found hits are 0.3 to 0.6 s off
a labelled hit that is missed; looked at by eye: two are one long touch
of the racket (the label and the found hit both on it, A 23:12, 24:56),
two are a ball sent straight away from the camera over the players'
boxes and a touch that barely bends the path (C2 32:24, 32:26); the
other two are the ball tracker, not the hits (C2 34:00, now found; D
21:07, see Ball).

The two windows added on 2026-12-19 (A 40:00, C2 30:00) moved the
measurement as much as any change: the earlier figures, on A and C
alone, were 83.7 / 77.2 % and 85.7 / 84.6 %; C2 is the hardest window.

Tried and dropped: counting moving balls, player speed, stacking a
second model, ball continuity between chained hits.

## Rallies (2026-12-18, five windows 2026-12-19, catches 2026-12-20, serve and speed 2026-12-21)

Rallies labelled in the same windows as the hits (the first hit and
where the ball goes dead). A found rally is matched to the labelled
one it overlaps most; start and end are right within 2.5 s.

How a rally is found: the pose of all four players four times a second
(`padelcam poses`) gives the log-odds that the ball is in play (players
crouch, raise the racket, follow the ball; between points they walk,
straighten up, turn away). A stretch in play, with the hits in it and
up to 2 s before it, is a rally; it ends where the ball stops at the
net or is caught, else 1.1 s after the last hit. An edit cut ends a
rally. A rally opens with a serve: its hits before the first one with a
server seen in the 2 s before it are dropped (see below). A fault
serve leaves no stretch in play: a lone hit from the serve formation is
a one-serve rally when the ball leaves like a serve (far server: soon
several heights of the player away; near server: up above the elbows on
the unbroken path from the hit).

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

A, C and C2: each window left out of training in turn; D: frozen
models. Per window the count is off by 2 at most (picture only, then
with sound: A 20:00 +2 and +1, A 25:00 0 and +1, A 40:00 -1 and -1, C -2
and -1, C2 +1 and +1, D +1 and +2); the extra ones are balls knocked about
between points. Median errors are 0.03 to 0.04 s at the start and 0.6 to 0.9 s at the
end. No found rally
overlaps the next (a rally ends by the next one's start); one overlaps
two labelled ones: C2 33:04, a fault serve out and the second serve
1.7 s later, the shortest labelled pause. 1 s was the first tolerance;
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

- A fault into the net and the next serve in one stretch in play: the
  rally ended at the net and the rest of the stretch was dropped (A
  27:01 to 27:19, a whole rally). A serve after the net stop now starts
  the next rally; other touches until it are still dropped.

- Catches (2026-12-20): after a point a player catches the ball or
  picks it up. A track that ends at a player's hands (0.15 to 0.75 of
  the box down), was followed for 0.3 s before and does not fly off
  again within 1.5 s is a candidate; the player's pose at that frame
  must have a wrist within 0.2 box heights of the ball. Of 7 such ends
  inside labelled rallies, looked at by eye, 3 were catches; the other
  4 were a ball bouncing low at the feet, a ball flying past the elbow,
  a yellow shoe and a swung racket taken for the ball; the run and the
  wrist keep the 3 and drop the 4. 41 catches in the six windows. A
  catch ends a rally like a net stop; touches until the next serve are
  dropped, and one touch (not a serve) then a catch is a ball passed
  between points, no rally. Effect, against no catches: two false
  rallies fewer on A (both models), hits inside rallies more precise
  (picture 84.4 to 84.9 %, sound 87.6 to 88.1 %), one more start right
  on A (picture), ends closer at A 23:19, C 22:51, 23:06 and 24:59 (2.1
  to 0.5 s). One end on A (picture) goes from 1.9 to 3.3 s late: the
  ball was caught 2.6 s after the last hit, before the next serve. The
  end of a point is fuzzy (a second bounce, a ball out called a moment
  later, the ball caught); an end at the catch, before the next serve,
  is a good end for the report even when it is outside 2.5 s of the
  label. Ends within 2.5 s do not move otherwise: most wrong ends come
  from a missed last hit, which a catch does not fix.

- Serve first (2026-12-21), from D's extra rallies: balls knocked
  across between points (D 22:22: one player turned away, the "server"
  4.9 m from the net, in the middle of the service box) were taken as a
  rally where the pose model said in play. The rules put the server
  behind their service line (6.95 m from the net); the receivers stand
  deep by custom. A rally's hits before the first one with someone
  6.3 m or more from the net and every receiver in view 5.5 m or more,
  in the 2 s before it, are now dropped, and a rally with none goes
  (in the first 2 s of the poses and after an edit cut any hit may open
  one). That stance was there before 117 of the 120 labelled rallies;
  the three without were the window's first seconds, an edit cut with
  two players out of the picture (C 23:30) and the end of D's window.
  The partner's place is not asked: the rules leave it free (the serve
  stance of padelcam.serves, for identity, does ask it, and missed D
  24:55, partner 5.0 m from the net). Asking that the server hit first,
  or that the stance break soon after the first hit, cost real rallies:
  hits are sometimes put on the wrong player, and the stance holds well
  into many rallies (A: 3 to 11 s after the serve). Averaged over six
  tree runs, on A, C and C2: picture only, rallies found A 59.5 to 58.7
  of 58 and C2 23.5 to 22.8 of 22, hits inside rallies 85.3 to 85.6 %
  precise at the same recall; with sound the same rallies, recall
  inside rallies 88.4 to 88.2 % (C 23:30 starts 1.1 s later). D: 22:22
  gone.

Left over: rallies whose serve has no candidate or no hitter (C 22:43,
24:14), a fault out followed at once by the second serve (C2 33:04),
and a ball passed to the server with the racket when everyone already
stands for the serve (D 22:51: the receiver's touch, only who hit tells
it from a serve).

## Speed (A 25:00-30:00, 2026-12-18, faster 2026-12-21)

Every stage on 5 minutes of A (1080p at 60 fps, processed at 30 fps),
RTX 3050 laptop GPU (4 GB), 16 CPU threads, without the debug video
and the report:

| stage | 2026-12-18, seconds | now, seconds |
|---|---|---|
| `track` (players, YOLO11s at 960, appearance) | 148 | |
| `ball` (WASB, every processed frame) | 296 | |
| `cuts` | 55 | |
| `scan`: the three above in one pass | | 183 |
| `players` | 54 | 26 |
| `hit-candidates` (path, pose crops, sound, flight, net stops) | 67 | |
| `poses` (all four players, four times a second) | 52 | |
| the two above side by side | | 74 |
| `rallies` | 1 | 1 |
| total | 673 | 284 |

0.95 times real time; the brief asks for real time at most. GPU memory
peaked at 620 MB (`hit-candidates` and `poses` together). `make demo`,
with the debug video, the report and its two videos, takes 474 s.
What made the difference, measured one step at a time:

| step | effect | output |
|---|---|---|
| WASB with its batch norms folded into the convolutions, channels-last, `torch.compile` | `ball` 287 to 125 s (21.6 to 9.0 ms a window) | heatmaps differ by rounding (peak scores by 0.003 at most); 7 of 6278 candidates on A 25:00 cross the threshold |
| `scan`: one decode, the three stages in threads of their own | 329 to 175 s | the same files, byte for byte |
| identity labelling remembers the costs it has worked out | `players` 57 to 25 s | the same |
| the flight fits (balls of other courts) with an exact Jacobian | the ball track 25 to 7 s a window | the same track on every frame of all six windows |
| people detected on every second frame (15 a second), boxes between drawn in a straight line | `track` alone 130 to 73 s | see below |
| pose crops in half precision | pose crops 80 to 66 s | key points 0.1 px apart (median; 95 % within 0.5 px) |
| `hit-candidates` and `poses` side by side (`make stages`) | 101 to 74 s | the same |

People at 15 a second: the player labels of the six windows agree with
those at 30 on 99.2 to 99.8 % of the frames (labels renamed where a
window names the pair the other way round), except C2 30:00-32:00,
where at 30 a second the near pair swapped for 100 s and at 15 they
did not (checked on crops). Hits and rallies: see Hits.

Tried and dropped: a window of three frames every second or third
frame instead of every frame (the ball found on A 86.4 to 85.2 and
84.6 %, false 3.7 to 4.2 and 6.9 %; on C false 3.8 to 5.5 and 7.0 %);
a leaner arc fit in the ball events (3 s a window, one event on A
25:00 changes). Not done: `scan` keeps the GPU 80 % busy, the people
detector is a fifth of it, so detecting the near and the far half of
the court at their own sizes would save some 15 s; pose crops in
batches of a frame's players would save some 25 s but move the key
points by 2 px (median, letterboxing), which would need the models
trained again.
