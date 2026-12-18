# padelcam

A worked case in sports video analytics: one padel club's brief for match
reports from a fixed court camera, solved offline and measured against it.

Work in progress. The brief that drives the project, with the footage, the
stroke classes the pilot distinguishes and the acceptance checks:
[docs/requirements.md](docs/requirements.md).

## Quick start

```bash
uv sync
make samples                 # public YouTube recordings into data/samples/
make labels                  # PadelTracker100 labels (CC BY 4.0) into data/padeltracker100/
make calibrate MATCH=match_a # click the court points once per camera
make track ball cuts players MATCH=match_a START=1500 DURATION=300
make hit-candidates poses rallies MATCH=match_a START=1500
```

`padelcam track` runs the detector and tracker once (the GPU stage) and
writes a tracks file; `padelcam players` turns tracks into the four players
with positions in metres, a handover log and an annotated debug video, in
seconds, so the geometry and identity logic can be tuned without
re-running the detector. `padelcam cuts` finds edit cuts (uploads with the
time between points cut out), where players may jump.
`padelcam check` validates a calibration. `padelcam ball` runs the ball
detector (GPU); `padelcam hit-candidates` finds where the ball's path
breaks, who is at it and how they swing (GPU, pose crops); `padelcam
poses` samples every player's pose four times a second (GPU); `padelcam
rallies` decodes the hits and the rallies from those in about a second
and writes `rallies.csv` and the hits with their rally. The models it
needs come from `padelcam ball-train`, `hits-train` and
`rallies-train` on hand labels (`tools/ball_labeler.py`,
`tools/hit_labeler.py`).

## How it works

- Court calibration: a few roughly clicked floor points, then an automatic
  fit of a radial lens model and the homography together, from the court's
  own painted lines, wall edges and net, measured on a clean plate (the
  median of frames across the match, so players vanish). Sub-pixel to a few
  pixels on all three test cameras, with a drift check over the whole
  recording (`padelcam fit-court`, `padelcam drift`, `padelcam.calib`).
- Players: YOLO11 + ByteTrack, then a court filter on the foot point (not
  the box) that keeps spectators, benches, net posts and the neighbouring
  court out, feet extrapolated when another player or the frame edge hides
  them, and a four-slot roster that follows players by position and logs
  every handover (`padelcam.players`).
- Identity: each confident box carries a colour descriptor of shirt and
  shorts, masked against the clean plate; offline, the roster's segments
  are relabelled by an exact dynamic-programming decode that keeps
  overlapping segments apart, lets clear appearance evidence override
  position, keeps labels from teleporting except across edit cuts, and
  applies the rules of the serve (receivers keep their sides, a pair's
  server holds for the game) (`padelcam.appearance`, `padelcam.identity`,
  `padelcam.serves`, `padelcam.cuts`).
- Ball: a WASB heatmap network on three frames at a time, fine-tuned on
  hand labels from two venues; a tracker that picks one ball per frame,
  fills gaps up to 0.3 s along the fitted flight, and drops balls of
  other courts (a gravity and drag fit against the camera pose), balls
  carried by a player, and reflections in the glass (`padelcam.ball`).
- Hits: candidates where the ball's path breaks or a reappearing ball
  leads back to a player; the hitter from the boxes and the pose; ball
  motion, arm swing, the serve formation and, when the recording has
  sound, the click of the ball scored by gradient-boosted trees; a chain
  decoder in which the pairs take turns (`padelcam.hits`,
  `padelcam.audio`).
- Rallies: whether the ball is in play, from the pose of all four
  players; a rally is a stretch in play with its hits, ending where the
  ball stops at the net or soon after the last hit; edit cuts end
  rallies; a fault serve is told from bouncing the ball before serving
  by the ball's flight (`padelcam.rallies`).
- Measured against hand labels on three matches and a fresh fourth one
  (match D) that nothing was tuned on: the brief's table in
  [docs/requirements.md](docs/requirements.md#9-acceptance-on-the-stand-in-footage),
  the design notes and the numbers behind every default in
  [docs/measurements.md](docs/measurements.md).
- Next: stroke classes from the pose, the report and its video, speed
  (5 minutes take 11 now; the brief asks for real time).

## Models

| model | used for | weights | trained on | licence |
|---|---|---|---|---|
| YOLO11s | players | Ultralytics, COCO | as published | AGPL-3.0 |
| YOLO11s-pose | hitter, swing, in-play | Ultralytics, COCO key points | as published | AGPL-3.0 |
| WASB (HRNet) | ball | authors' tennis weights, fine-tuned here | 5 hand-labelled minutes each of match A and match C2 | code MIT; weights from the authors' repository |
| hit scorer | hits | gradient-boosted trees (scikit-learn) | hand-labelled hits in A 20:00, A 25:00, C 20:00 (5 min each) | ours (AGPL-3.0) |
| in-play model | rallies | gradient-boosted trees (scikit-learn) | the same windows' rallies | ours (AGPL-3.0) |

The trained weights and the hand labels stay on the machine, with the
footage (`models/`, `data/labels/`); `ball-train`, `hits-train` and
`rallies-train` rebuild the weights from the labels.

## Footage and licences

No video or frames are stored in this repository. `scripts/get_samples.sh`
downloads public YouTube recordings for local use only (a club replay
camera, a professional exhibition match from a fixed camera, a second club
camera, another match at that club for training, and a third club as the
fresh test match); their rights stay with the uploaders, and nothing from
them is redistributed.
The ball, hit and rally labels are our own, made by hand with the tools in
`tools/`. Stroke labels will come from
[PadelTracker100](https://doi.org/10.5281/zenodo.17020011)
(CC BY 4.0, NTT and University of Oviedo); its own two videos are private
on YouTube as of December 2026, so the labels are used for what needs no
frames. Model licences are in the table above. The code is
AGPL-3.0, because it builds on Ultralytics.
