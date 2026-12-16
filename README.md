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
make track cuts players MATCH=match_a START=900 DURATION=60
```

`padelcam track` runs the detector and tracker once (the GPU stage) and
writes a tracks file; `padelcam players` turns tracks into the four players
with positions in metres, a handover log and an annotated debug video, in
seconds, so the geometry and identity logic can be tuned without
re-running the detector. `padelcam cuts` finds edit cuts (uploads with the
time between points cut out), where players may jump.
`padelcam check` validates a calibration.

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
- Design notes and the numbers behind every default are in
  `docs/measurements.md`.
- Next: ball tracking, rallies, strokes from pose, the report.

## Footage and licences

No video or frames are stored in this repository. `scripts/get_samples.sh`
downloads public YouTube recordings for local use only (a club replay
camera, a professional exhibition match from a fixed camera, a second club
camera, another match at that club for training, and a third club as the
fresh test match); their rights stay with the uploaders, and nothing from
them is redistributed.
Labels come from [PadelTracker100](https://doi.org/10.5281/zenodo.17020011)
(CC BY 4.0, NTT and University of Oviedo); its own two videos are private
on YouTube as of December 2026, so the labels are used for what needs no
frames. Model licences are listed here as models are added. The code is
AGPL-3.0, because it builds on Ultralytics.
