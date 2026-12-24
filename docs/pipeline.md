# Pipeline

How a recording becomes players, a ball track, hits and rallies, and
then a report and videos: each stage, its command and what it writes. The numbers behind the choices
are in [measurements.md](measurements.md).

```
recording ──► track ──► players ──┬──► hit-candidates ──► rallies ──► report ──► report.html
         ──► cuts ─────┘          │          ▲               ▲                   condensed.mp4
         ──► ball ────────────────┼──────────┘               │                   highlights.mp4
                                  └──► poses ────────────────┘
```

Every stage reads the previous stage's file, so a later stage can be
tuned without running the GPU stages again. `make <stage> MATCH=match_a
START=1500 DURATION=300` runs a stage on 5 minutes of a match; the files
go to `data/<stage>/<match>_<start>.*`. `track`, `ball` and `cuts` also
run as one command, `padelcam scan` (`make scan`): the video is decoded
once and the three stages work on it side by side, each in a thread of
its own, writing the same files they write alone. `make stages` runs
`scan`, `players`, then `hit-candidates` and `poses` side by side, then
`rallies`: 5 minutes of match A in about 285 s on a laptop RTX 3050.
`make analyse MATCH=<name>` runs them and the report on the whole of
`data/samples/<name>.mp4` (START 0, no DURATION). The formats of these
files are written and read in one place, `padelcam.files`.

The code is layered as the stages are; a package imports only the ones
above it in this list, and `config`, `files`, `trees`, shared by all.
Those three sit low themselves: `config` imports only `geometry`,
`files` only `geometry` and `people`, `trees` nothing of ours.

| package | what |
|---|---|
| `padelcam.media` | the recording: frames, sound, edit cuts |
| `padelcam.geometry` | the court, the lens, the camera, the calibration |
| `padelcam.people` | people detected and tracked, the four players, who is who, poses, in play or not |
| `padelcam.ball` | the ball: detector, track, the rules against false balls |
| `padelcam.play` | hits, catches, rallies |
| `padelcam.output` | the stage files read back, the report, the videos |
| `padelcam.cli` | the commands |

## Court calibration

Once per camera: `make calibrate` to click a few court points roughly,
`make fit` to refine them. The fit adjusts a radial lens model and the
homography together against the court's own painted lines, wall edges
and net, measured on a clean plate (the median of frames across the
match, so the players vanish). `make drift` checks the calibration every
10 minutes of the recording. Code: `padelcam.geometry.calib`. The
calibrations of the five matches are in `configs/`.

## Players (`track`, `cuts`, `players`)

- `track` (GPU): YOLO11s and ByteTrack on every second processed frame
  (15 a second), the boxes of the frames between drawn in a straight
  line; a colour descriptor of shirt and shorts on each confident box.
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
  a whole set. Code: `padelcam.people` (`players`, `appearance`,
  `identity`, `serves`), `padelcam.media.cuts`.

Output: positions in metres per frame, a handover log, and with
`--debug-write` an annotated video.

## Ball (`ball`)

- Detector (GPU): WASB, a heatmap network on three frames at
  512 x 288, fine-tuned on hand labels from two venues; each frame is
  seen in three windows and its heatmaps averaged. It runs with its
  batch norms folded into the convolutions and compiled
  (`torch.compile`; a minute or two on a machine's first run, cached
  after), the same heatmaps to rounding in half the time.
- Tracker: one ball per frame; gaps up to 0.3 s filled along the
  fitted flight; it never goes from one tracklet to another faster than
  a ball flies (300 px a frame at 25 fps), nor to a faint tracklet the
  ball would have reached much faster than that tracklet then moves (a
  shoe or a ball behind the far glass, taken while ours was in a hand).
- Dropped: balls of other courts (a gravity and drag fit against the
  camera pose), balls carried by a player, reflections in the glass.
- In the report's track also, once the poses are made: small faint
  balls outside our court not at one of our players' hands, shoes, and
  balls outside our court between rallies not at one of our players,
  reflections further from the camera, and balls bouncing beyond our
  far wall (`padelcam.ball.foreign`).
  The hit candidates do without these.

Code: `padelcam.ball`.

## Hits (`hit-candidates`, `hits`)

- Candidates: corners of the ball's path, events in its gaps, and
  hidden hits: a ball that reappears after a gap is followed back along
  its arc to a player (a box lost for up to 0.5 s is filled in). A
  hidden hit must send the ball away; a ball that stays at the player
  (bounced before a serve, caught, knocking about a corner), one that
  left the picture at an edge and came back at one (a lob, the glass
  behind the camera), and a run of them close together are not hits.
- Hitter: the smallest player box at the ball; the pose decides when
  players of both halves are at it. A near player who stepped out of
  the picture at a side edge and comes back at the same edge is held
  just outside it meanwhile, so a ball hit at that edge has a hitter.
- Features: ball motion, wrist and arm swing over three frames (pose
  crops, GPU), the serve formation (server behind the service line,
  partner at the net), and the sound of the ball on the racket when the
  recording has sound.
- Gradient-boosted trees score the candidates; a chain decoder picks
  the hits: the pairs take turns, opening a rally costs more.

`hit-candidates` also stores what `rallies` needs from the ball track:
where the ball stops at the net, where a player catches it (the track
ends at the player's hands and the pose has a wrist there) and how it
leaves each hitter. Code: `padelcam.play.hits`, `padelcam.play.catches`,
`padelcam.media.audio`.

## Rallies (`poses`, `rallies`)

- `poses` (GPU): every player's pose four times a second (pose crops
  here and in `hit-candidates` run in half precision).
- In play or not: from the pose of all four players (in a rally they
  crouch, raise the racket, follow the ball; between points they walk,
  straighten up, turn away), scored by gradient-boosted trees
  (`padelcam.people.inplay`).
- A rally: a stretch in play with its hits and those up to 2 s before
  it. It ends where the ball stops at the net or a player catches it,
  else 1.1 s after the last hit; an edit cut ends it too, and so does
  the next rally's start. A serve after a ball left at the net or caught
  starts the next rally (a fault into the net and the next serve can
  fall in one stretch in play); touches of the dead ball before it are
  dropped, and one touch then a catch is no rally. A rally opens with a
  serve: its hits before the first with a server behind the service
  line and the receivers deep in the 2 s before it are dropped (balls
  passed across between points), and a rally with none goes.
- A fault serve leaves no stretch in play: a lone serve counts when the
  ball flies off like a serve, not like a bounce off the floor before
  serving.

`rallies` writes `rallies.csv` (start, end, how it ended, hits) and the
hits with their rally. Code: `padelcam.people.inplay`,
`padelcam.play.rallies`.

## Report and videos (`report`)

`report` reads the rallies with their hits, the players' positions, the
ball track, the poses and the calibration, and writes into one folder
per recording:

- `report.html` and `report.json`: the rallies, how much of the time
  the ball was in play, the shots; per player shots, rallies they hit
  in, distance covered while the ball was in play (positions smoothed
  over five frames, steps faster than 9 m/s left out as tracking jumps),
  mean distance from the net, and a heatmap of where they stood; shots
  per rally and the longest rallies with who hit each shot.
- `condensed.mp4`: every rally from 1 s before its first shot to 1 s
  after its end, back to back, with the rally number and its returns
  (shots after the serve) so far in the corner, and the recording's own sound cut to the same
  pieces.
- `highlights.mp4`: the five rallies with the most shots, in the order
  played, each after a title card; player tags and rings at their feet,
  the ball's trail, a flash at every shot, the return counter and
  a minimap.
- `rallies.csv` and `hits.csv`, copied from `rallies`.

Two options give a second highlights reel:

- `--epic`: captions and an announcer at every other return from the
  third (3 Double kill, 5 Triple, 7 Mega, 9 Monster, 11 Rampage, 13
  Unstoppable, 15 Godlike). The voice lines are kept in
  `src/padelcam/assets/epic`: a reference recording of the phrases,
  converted into Kokoro-82M's preset voice `am_onyx` with Chatterbox VC,
  the original's loudness contour put back and the "M-M-M-" stutter
  rebuilt (`scripts/voice_reference.py`, `scripts/epic_voice.py`).
- `--data-view`: everything drawn on the court and hall rendered from
  the calibration through the camera model and lens (floor, lines,
  glass, net) instead of the recording, the players as their pose
  skeletons (pose on every frame shown), and no sound of the recording.
  No pixel of the footage is in it; the README's GIFs are made this way
  (`scripts/readme_gifs.py`).

Text is drawn in Noto Sans (SIL Open Font License, bundled). Code:
`padelcam.output` (`report`, `reel`, `overlay`, `epic`, `scene`,
`recording`).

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
