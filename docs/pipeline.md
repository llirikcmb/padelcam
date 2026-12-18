# Pipeline

How a recording becomes players, a ball track, hits and rallies: each
stage, its command and what it writes. The numbers behind the choices
are in [measurements.md](measurements.md).

```
recording ──► track ──► players ──┬──► hit-candidates ──► rallies ──► rallies.csv
         ──► cuts ─────┘          │          ▲               ▲          hits with their rally
         ──► ball ────────────────┼──────────┘               │
                                  └──► poses ────────────────┘
```

Every stage reads the previous stage's file, so a later stage can be
tuned without running the GPU stages again. `make <stage> MATCH=match_a
START=1500 DURATION=300` runs a stage on 5 minutes of a match; the files
go to `data/<stage>/<match>_<start>.*`.

## Court calibration

Once per camera: `make calibrate` to click a few court points roughly,
`make fit` to refine them. The fit adjusts a radial lens model and the
homography together against the court's own painted lines, wall edges
and net, measured on a clean plate (the median of frames across the
match, so the players vanish). `make drift` checks the calibration every
10 minutes of the recording. Code: `padelcam.calib`. The calibrations of
the five matches are in `configs/`.

## Players (`track`, `cuts`, `players`)

- `track` (GPU): YOLO11s and ByteTrack, with a colour descriptor of shirt
  and shorts on each confident box.
- `cuts`: edit cuts in uploads where the time between points is cut out;
  players may jump there.
- `players`: a court filter on the foot point (not the box) keeps out
  spectators, benches, net posts and the next court; feet are
  extrapolated when another player or the frame edge hides them; a
  four-slot roster follows the players and logs every handover.
- Identity: offline, the roster's segments are relabelled by an exact
  labelling that keeps overlapping segments apart, lets clear appearance
  override position, keeps labels from teleporting (except across edit
  cuts) and applies the serving and receiving order: one player serves
  a whole game, and each receiver takes the serve on the same side for
  a whole set. Code: `padelcam.players`,
  `appearance`, `identity`, `serves`, `cuts`.

Output: positions in metres per frame, a handover log, and with
`--debug-write` an annotated video.

## Ball (`ball`)

- Detector (GPU): WASB, a heatmap network on three frames at
  512 x 288, fine-tuned on hand labels from two venues; each frame is
  seen in three windows and its heatmaps averaged.
- Tracker: one ball per frame; gaps up to 0.3 s filled along the
  fitted flight.
- Dropped: balls of other courts (a gravity and drag fit against the
  camera pose), balls carried by a player, reflections in the glass.

Code: `padelcam.ball`.

## Hits (`hit-candidates`, `hits`)

- Candidates: corners of the ball's path, events in its gaps, and
  hits inferred where a reappearing ball leads back to a player.
- Hitter: the smallest player box at the ball; the pose decides when
  players of both halves are at it.
- Features: ball motion, wrist and arm swing over three frames (pose
  crops, GPU), the serve formation (server behind the service line,
  partner at the net), and the sound of the ball on the racket when the
  recording has sound.
- Gradient-boosted trees score the candidates; a chain decoder picks
  the hits: the pairs take turns, opening a rally costs more.

`hit-candidates` also stores what `rallies` needs from the ball track:
where the ball stops at the net and how it leaves each hitter. Code:
`padelcam.hits`, `padelcam.audio`.

## Rallies (`poses`, `rallies`)

- `poses` (GPU): every player's pose four times a second.
- In play or not: from the pose of all four players (in a rally they
  crouch, raise the racket, follow the ball; between points they walk,
  straighten up, turn away), scored by gradient-boosted trees.
- A rally: a stretch in play with its hits and those up to 2 s before
  it. It ends where the ball stops at the net, else 1.1 s after the last
  hit; an edit cut ends it too.
- A fault serve leaves no stretch in play: a lone serve counts when the
  ball flies off like a serve, not like a bounce off the floor before
  serving.

`rallies` writes `rallies.csv` (start, end, how it ended, hits) and the
hits with their rally. Code: `padelcam.rallies`.

## Training and measuring

`make models` downloads the trained models. To train them again, from
the hand labels in [data/labels/](../data/labels/README.md); the plans
list the windows:

| model | label with | train | plan |
|---|---|---|---|
| ball detector | `tools/ball_labeler.py`, `tools/ball_review.py` | `padelcam ball-train` (GPU) | `configs/ball_train.json` |
| hit scorer | `tools/hit_labeler.py` | `padelcam hits-train` | `configs/hits_train.json` |
| in-play model | `tools/hit_labeler.py` (rally ends) | `padelcam rallies-train` | `configs/rallies_train.json` |

Measuring: `padelcam ball-eval` scores a ball track against labels;
`padelcam hits` and `padelcam rallies` take `--labels` and print recall,
precision and rally boundaries.
