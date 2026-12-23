# padelcam

Match analysis from one fixed padel-court camera, offline: who the four
players are and where they move, where the ball is, every shot and
every rally, and from that a match report, the match without the dead
time and a highlights reel. A worked case in sports video analytics: a
club's brief ([docs/requirements.md](docs/requirements.md)), solved and
measured against it.

It is built and measured on public YouTube recordings of padel matches,
each filmed by one fixed club camera and named by a letter. The brief
gives two, A to build on and C to accept on; we found more ourselves to
train and test better: C2 (the court next to C's, at the same club) and
D (a club the program never saw, for the final check).

![Highlights in the data view](docs/media/serious.gif)

*A highlight as the program sees it: the court rendered from the
camera calibration, the players as their pose skeletons, the ball's
trail, the return counter and a minimap.*

Work in progress: processing speed is next.

## What it finds

- **Court**: the camera calibrated from the court's own lines, about
  1 px off.
- **Players**: four tracks with positions in metres; identities hold
  across the change of ends.
- **Ball**: its position in every frame where it is visible.
- **Shots**: the moment of each shot (racket meets ball) and who played
  it.
- **Rallies**: the start and end of each rally, from the serve until the
  ball is dead, with its shots. A fault serve is a rally of its own, so
  a point with a second serve has two.

## What you get

One folder per booking:

- `report.html` (and `report.json`): rallies, how much of the time the
  ball was in play, shots; per player shots, distance covered, how far
  from the net they played and a heatmap of where they stood; shots per
  rally and the longest rallies.
- `condensed.mp4`: the booking without the dead time between points;
  5 minutes of match A become 2.
- `highlights.mp4`: the five rallies with the most shots, each after a
  title card, with the players, the ball, the shots and a minimap drawn
  on.
- `rallies.csv`, `hits.csv` for a spreadsheet.

![The match report](docs/media/report.png)

And for fun, epic mode (`--epic`): an arena announcer calls the rally
as the returns add up, every other one from a double kill at the third
to a monster kill at the ninth, in a synthetic voice.

![Epic mode, in the data view](docs/media/epic.gif)

## Results

Measured against hand labels. A, C and C2: five 5-minute windows, each
scored by models trained without it (the ball: two windows). D: a fresh
match at a new venue, nothing tuned on it.

| check | A, C and C2 | D (fresh match) | brief's target |
|---|---|---|---|
| ball found / false | 84-86 % / 4 % | 87 % / 9.7 % | ≥ 80 % / < 10 % |
| shots recall / precision | 88 % / 88 % | 91 % / 78 % | ≥ 85 % / ≥ 85 % |
| rallies found / labelled | 103 / 102 | 20 / 18 | within 1 per 10 min |
| rally start / end within 2.5 s | 99 % / 87 % | 100 % / 94 % | |
| speed | 0.95 × real time | | ≤ real time |

Shots and rallies here use the sound. Without it, and every other check:
[the brief's table](docs/requirements.md#9-acceptance-on-the-stand-in-footage)
and [docs/measurements.md](docs/measurements.md).

## How it works

```
recording ──► track ──► players ──┬──► hit-candidates ──► rallies ──► report ──► report.html
         ──► cuts ─────┘          │          ▲               ▲                   condensed.mp4
         ──► ball ────────────────┼──────────┘               │                   highlights.mp4
                                  └──► poses ────────────────┘
```

| stage | what it does |
|---|---|
| `track`, `players` | people detector and tracker, court filter, identity by clothing colour and the serving and receiving order |
| `cuts` | edit cuts in uploaded videos that skip the time between points |
| `ball` | ball heatmap network (WASB, fine-tuned), tracker, filters for other courts and reflections |
| `hit-candidates` | where the ball changes direction, who is at it, their arm swing, the sound of the ball on the racket |
| `poses` | every player's pose four times a second |
| `rallies` | whether the ball is in play, from the players' poses; the hits and the rallies chosen |
| `report` | the report page and the videos; `--epic` adds the announcer, `--data-view` draws on the rendered court |

Each stage in detail: [docs/pipeline.md](docs/pipeline.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 4 GB.

```bash
make setup   # install, download match A (1.4 GB) and the trained models
make demo    # every stage on 5 minutes of match A, about 8 minutes on an RTX 3050
```

The results land in `data/report/match_a_1500/`:

```
report.html        the match report; report.json has the same numbers
condensed.mp4      every rally back to back
highlights.mp4     the five rallies with the most shots
rallies.csv        rallies: start, end, how it ended, number of shots
hits.csv           shots: time, player, side of the net, ball position, rally
```

`make report MATCH=match_a START=1500 REPORT_ARGS="--epic"` adds
`highlights_epic.mp4`; `--data-view` the same reel on the rendered
court, both together `highlights_epic_data.mp4`.

On your own recording, filmed from one fixed camera behind the court:

```bash
cp my_match.mp4 data/samples/my_match.mp4
make calibrate fit MATCH=my_match   # click court points on a still, then fit them to the lines
make analyse MATCH=my_match         # every stage and the report on the whole recording
```

The results land in `data/report/my_match_0/`, the same files as above.
The recording's own sound is used if it has any.

The same, stage by stage:

```bash
uv sync                          # install
make samples                     # all six recordings (about 4.5 GB); scripts/get_samples.sh match_a for one
make models                      # trained models, each checked against configs/models.sha256
make scan players MATCH=match_a START=1500 DURATION=300   # players, ball, edit cuts in one pass
make hit-candidates poses rallies MATCH=match_a START=1500  # shots and rallies
make report MATCH=match_a START=1500                                # report and videos
```

The downloaded matches are calibrated already (`configs/court_*.json`).
Training the models from
our labels: [docs/pipeline.md](docs/pipeline.md#training-and-measuring).
`make help` lists every target.

## Models

| model | used for | trained on | licence |
|---|---|---|---|
| YOLO11s | players | COCO, as published | AGPL-3.0 |
| YOLO11s-pose | who played the shot, arm swing, ball in play | COCO, as published | AGPL-3.0 |
| WASB (HRNet) | ball | the authors' tennis weights, fine-tuned on 5 labelled minutes each of matches A and C2 | code MIT; weights from the authors' repository |
| shot scorer, in-play model | shots, rallies | our labels: A 20:00, 25:00 and 40:00, C 20:00, C2 30:00, 5 minutes each | ours |

## Footage and licences

| match | what it is | used for |
|---|---|---|
| A | club replay camera, beginners, 54 min | given by the brief: building, tuning, training |
| C | another club, glass walls, 28 min | given by the brief: acceptance |
| B | professional exhibition behind reflecting glass, 57 min | ours: calibration, identity, reflections of the players |
| C2 | the court next to C's, another match, 62 min | ours: labelled minutes to train the ball, shot and rally models for that club |
| D | a third club, 34 min | ours: the final check, as C2 made C's club familiar; nothing tuned on it |
| E | a fourth club, courts in play behind the far wall, 83 min | ours: tried for the ball detector, not used |

- No video or frames are in this repository. `scripts/get_samples.sh`
  downloads public YouTube recordings for local use; their rights stay
  with the uploaders.
- Ball, shot and rally labels are our own, made with the tools in
  `tools/`: [data/labels/](data/labels/README.md).
- The trained models are release files of this repository
  (`make models`). The ball detector is fine-tuned from WASB's tennis
  weights, © 2023 NTT Communications, MIT licence.
- The GIFs and the report picture above contain no footage: the court
  is rendered from the calibration, the players drawn from their poses.
- Text in the videos is Noto Sans (SIL Open Font License,
  `src/padelcam/assets/fonts`). Epic mode's voice lines are a reference
  recording of the phrases converted into Kokoro-82M's preset voice
  `am_onyx` with Chatterbox VC (MIT); how, and with what:
  [src/padelcam/assets/epic](src/padelcam/assets/epic/README.md).
- The code is AGPL-3.0, because it builds on Ultralytics.
