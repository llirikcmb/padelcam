# Task runner for padelcam development. `make help` lists the targets.
.DEFAULT_GOAL := help
SHELL := /bin/sh

help: ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-16s %s\n", $$1, $$2}'

setup: ## install, download match A and the trained models: all that `make demo` needs
	uv sync
	scripts/get_samples.sh match_a
	scripts/get_models.sh

demo: ## every stage on 5 minutes of match A (25:00-30:00); report and videos in data/report/
	$(MAKE) stages MATCH=match_a START=1500 DURATION=300
	$(MAKE) report MATCH=match_a START=1500 DURATION=300

analyse: ## every stage and the report on the whole of data/samples/$(MATCH).mp4 (calibrate and fit first); results in data/report/$(MATCH)_0/
	$(MAKE) stages MATCH=$(MATCH) START=0 DURATION=
	$(MAKE) report MATCH=$(MATCH) START=0 DURATION=

stages: ## every analysis stage on $(MATCH) from START for DURATION seconds (hit candidates and poses side by side)
	$(MAKE) scan players
	$(MAKE) -j2 hit-candidates poses
	$(MAKE) rallies

samples: ## download the match recordings from YouTube into data/samples/ (about 4.5 GB)
	scripts/get_samples.sh

models: ## download the trained models into models/ and check their checksums
	scripts/get_models.sh

MATCH ?= match_a
# match A's replay camera has its distortion centre off the frame centre
FIT_ARGS_match_a = --free-centre
START ?= 900
DURATION ?= 60
probe: ## print duration, fps and size of data/samples/$(MATCH).mp4
	uv run padelcam probe data/samples/$(MATCH).mp4

calibrate: ## click rough court points on a still of $(MATCH), write configs/rough/court_$(MATCH).json
	uv run tools/court_editor.py data/samples/$(MATCH).mp4 configs/rough/court_$(MATCH).json

fit: ## refine the rough points from the court lines, write configs/court_$(MATCH).json and .jpg
	@mkdir -p data/cal
	uv run padelcam fit-court data/samples/$(MATCH).mp4 --court configs/rough/court_$(MATCH).json \
	  --out configs/court_$(MATCH).json --plate data/cal/$(MATCH)_plate.png \
	  --debug configs/court_$(MATCH).jpg $(FIT_ARGS_$(MATCH))

drift: ## court lines every 10 minutes of $(MATCH) against its calibration
	uv run padelcam drift data/samples/$(MATCH).mp4 --court configs/court_$(MATCH).json

scan: ## stages 1-3 in one pass over the video: people, ball candidates, edit cuts (GPU)
	@mkdir -p data/tracks data/ball data/cuts data/cal
	uv run padelcam scan data/samples/$(MATCH).mp4 --tracks data/tracks/$(MATCH)_$(START).jsonl \
	  --ball data/ball/$(MATCH)_$(START).jsonl --cuts data/cuts/$(MATCH)_$(START).json \
	  --start $(START) $(if $(DURATION),--duration $(DURATION)) --plate data/cal/$(MATCH)_plate.png

track: ## stage 1, people, on data/samples/$(MATCH).mp4 from START for DURATION seconds (GPU)
	@mkdir -p data/tracks data/cal
	uv run padelcam track data/samples/$(MATCH).mp4 --out data/tracks/$(MATCH)_$(START).jsonl \
	  --start $(START) $(if $(DURATION),--duration $(DURATION)) --plate data/cal/$(MATCH)_plate.png

ball: ## stage 2, ball candidates, on data/samples/$(MATCH).mp4 from START for DURATION seconds (GPU)
	@mkdir -p data/ball
	uv run padelcam ball data/samples/$(MATCH).mp4 --out data/ball/$(MATCH)_$(START).jsonl \
	  --start $(START) $(if $(DURATION),--duration $(DURATION))

cuts: ## stage 3, edit cuts (jumps in time) in that stretch
	@mkdir -p data/cuts
	uv run padelcam cuts data/samples/$(MATCH).mp4 --out data/cuts/$(MATCH)_$(START).json \
	  --start $(START) $(if $(DURATION),--duration $(DURATION))

players: ## stage 4, players, positions and the debug video for that stretch
	uv run padelcam players data/tracks/$(MATCH)_$(START).jsonl --court configs/court_$(MATCH).json \
	  --cuts data/cuts/$(MATCH)_$(START).json \
	  --positions data/positions/$(MATCH)_$(START).jsonl \
	  --debug-write data/debug/$(MATCH)_$(START).mp4 --video data/samples/$(MATCH).mp4

# the recordings are fetched without sound; scripts/get_samples.sh can add it
AUDIO_match_a = --audio data/samples/match_a.audio.m4a
AUDIO_match_c = --audio data/samples/match_c.audio.m4a
AUDIO_match_c2 = --audio data/samples/match_c2.audio.m4a
AUDIO_match_d = --audio data/samples/match_d.audio.m4a
hit-candidates: ## stage 5, ball path breaks, hitter, pose and sound for that stretch (GPU)
	@mkdir -p data/hits
	uv run padelcam hit-candidates data/ball/$(MATCH)_$(START).jsonl \
	  --tracks data/tracks/$(MATCH)_$(START).jsonl --court configs/court_$(MATCH).json \
	  --positions data/positions/$(MATCH)_$(START).jsonl $(AUDIO_$(MATCH)) \
	  --out data/hits/$(MATCH)_$(START).jsonl

hits: ## the hits of that stretch alone, to measure them (needs models/hits.pkl from `padelcam hits-train`)
	uv run padelcam hits data/hits/$(MATCH)_$(START).jsonl --out data/hits/$(MATCH)_$(START).csv

poses: ## stage 6, every player's pose four times a second through that stretch (GPU)
	@mkdir -p data/poses
	uv run padelcam poses data/positions/$(MATCH)_$(START).jsonl --video data/samples/$(MATCH).mp4 \
	  --out data/poses/$(MATCH)_$(START).npz

rallies: ## stage 7, rallies and their hits (needs models/inplay.pkl from `padelcam rallies-train`)
	uv run padelcam rallies data/hits/$(MATCH)_$(START).jsonl --poses data/poses/$(MATCH)_$(START).npz \
	  --cuts data/cuts/$(MATCH)_$(START).json \
	  --out data/rallies/$(MATCH)_$(START).csv --hits-out data/rallies/$(MATCH)_$(START)_hits.csv

# REPORT_ARGS=--epic, --data-view or both for a second highlights video
REPORT_ARGS ?=
report: ## stage 8, report.html and .json, the condensed match and the highlights of that stretch
	uv run padelcam report data/rallies/$(MATCH)_$(START).csv --hits data/rallies/$(MATCH)_$(START)_hits.csv \
	  --positions data/positions/$(MATCH)_$(START).jsonl --ball data/ball/$(MATCH)_$(START).jsonl \
	  --court configs/court_$(MATCH).json --tracks data/tracks/$(MATCH)_$(START).jsonl \
	  --cuts data/cuts/$(MATCH)_$(START).json --poses data/poses/$(MATCH)_$(START).npz $(AUDIO_$(MATCH)) \
	  --out data/report/$(MATCH)_$(START) $(REPORT_ARGS)

test: ## run the test suite
	uv run pytest -q

lint: ## ruff check, format check and mypy
	uv run ruff check . && uv run ruff format --check . && uv run mypy

.PHONY: help setup demo analyse stages scan samples models probe calibrate fit drift track ball cuts players hit-candidates hits poses rallies report test lint
