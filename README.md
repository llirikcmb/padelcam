# padelcam

Match analysis from one fixed padel-court camera, offline: who the four
players are and where they move, where the ball is, every shot and
every rally. A worked case in sports video analytics: a club's brief
([docs/requirements.md](docs/requirements.md)), solved and measured
against it.

Work in progress: stroke classes, the match report and processing speed
are next.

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

## Results

Measured against hand labels. A and C: three 5-minute windows, each
scored by models trained without it. D: a fresh match at a new venue,
nothing tuned on it.

| check | A and C | D (fresh match) | brief's target |
|---|---|---|---|
| ball found / false | 84-85 % / 4 % | 89 % / 20 % | ≥ 80 % / < 5 % |
| shots recall / precision | 84 % / 92 % | 90 % / 81 % | ≥ 85 % / ≥ 85 % |
| rallies found / labelled | 58 / 59 | 18 / 18 | within 1 per 10 min |
| rally start / end within 2.5 s | 94 % / 91 % | 88 % / 94 % | |
| speed | 2.2 × real time | | ≤ real time |

Shots and rallies here use the sound. Without it, and every other check:
[the brief's table](docs/requirements.md#9-acceptance-on-the-stand-in-footage)
and [docs/measurements.md](docs/measurements.md).

## How it works

```
recording ──► track ──► players ──┬──► hit-candidates ──► rallies ──► rallies.csv
         ──► cuts ─────┘          │          ▲               ▲
         ──► ball ────────────────┼──────────┘               │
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

Each stage in detail: [docs/pipeline.md](docs/pipeline.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 4 GB.

```bash
make setup   # install, download match A (1.4 GB) and the trained models
make demo    # every stage on 5 minutes of match A, about 15 minutes on an RTX 3050
```

The results land in `data/`:

```
data/rallies/match_a_1500.csv        rallies: start, end, how it ended, number of shots
data/rallies/match_a_1500_hits.csv   shots: time, player, side of the net, ball position, rally
data/debug/match_a_1500.mp4          the video with the court, the players and a minimap
```

The same, stage by stage:

```bash
uv sync                          # install
make samples                     # all five recordings (about 4 GB); scripts/get_samples.sh match_a for one
make models                      # trained models, each checked against configs/models.sha256
make track ball cuts players MATCH=match_a START=1500 DURATION=300   # players, ball, edit cuts
make hit-candidates poses rallies MATCH=match_a START=1500          # shots and rallies
```

The five matches are calibrated already (`configs/court_*.json`); a new
camera takes `make calibrate` and `make fit`. Training the models from
our labels: [docs/pipeline.md](docs/pipeline.md#training-and-measuring).
`make help` lists every target.

## Models

| model | used for | trained on | licence |
|---|---|---|---|
| YOLO11s | players | COCO, as published | AGPL-3.0 |
| YOLO11s-pose | who played the shot, arm swing, ball in play | COCO, as published | AGPL-3.0 |
| WASB (HRNet) | ball | the authors' tennis weights, fine-tuned on 5 labelled minutes each of matches A and C2 | code MIT; weights from the authors' repository |
| shot scorer, in-play model | shots, rallies | our labels: A 20:00, A 25:00, C 20:00, 5 minutes each | ours |

## Footage and licences

- No video or frames are in this repository. `scripts/get_samples.sh`
  downloads public YouTube recordings for local use; their rights stay
  with the uploaders.
- Ball, shot and rally labels are our own, made with the tools in
  `tools/`: [data/labels/](data/labels/README.md).
- The trained models are release files of this repository
  (`make models`). The ball detector is fine-tuned from WASB's tennis
  weights, © 2023 NTT Communications, MIT licence.
- Stroke labels will come from
  [PadelTracker100](https://doi.org/10.5281/zenodo.17020011) (CC BY 4.0,
  NTT and University of Oviedo).
- The code is AGPL-3.0, because it builds on Ultralytics.
