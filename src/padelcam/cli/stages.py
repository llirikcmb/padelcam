"""The stages, in the order `make demo` runs them (docs/pipeline.md),
and the report and videos made from them."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from padelcam import config, files
from padelcam.cli.common import end_s, fail, load_play, settings_arg, used, window_args
from padelcam.geometry import calib
from padelcam.media import cuts, video
from padelcam.output import debug, recording, reel, report
from padelcam.people import detect, identity, inplay, players, pose, tracking
from padelcam.play import hits, rallies


def _track_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="tracks .jsonl")
    window_args(p)
    p.add_argument(
        "--plate", type=Path, help="clean plate image (cached here if missing)"
    )
    p.add_argument(
        "--no-appearance", action="store_true", help="skip appearance descriptors"
    )
    settings_arg(p)


def _track(args, frames=None) -> int:
    settings = config.load_settings(args.settings)
    detector = detect.make_detector(settings.detector)
    # the tracker keeps a lost track for as long, in seconds, however often it is fed
    every = settings.people_every
    tcfg = settings.tracker.model_copy(
        update={"track_buffer": round(settings.tracker.track_buffer / every)}
    )
    tracker = detect.make_tracker(tcfg, detector.names)
    info = video.probe(args.video)
    detector.warmup((info.height, info.width))
    plate = None
    if not args.no_appearance:
        if args.plate and args.plate.exists():
            plate = cv2.imread(str(args.plate))
        else:
            plate = calib.clean_plate(args.video)
            if args.plate:
                cv2.imwrite(str(args.plate), plate)
    stats = {"n": 0, "infer": 0.0}
    t0 = time.perf_counter()

    def rows():
        for fr, tracks, ms in tracking.track(
            args.video,
            settings,
            detector,
            tracker,
            args.start,
            end_s(args),
            plate,
            frames,
        ):
            stats["n"] += 1
            stats["infer"] += ms
            yield fr.index, fr.t_s, tracks

    header = {
        "video": str(args.video),
        "frame_size": [info.width, info.height],
        "fps": info.fps,
        "processing_fps": settings.processing_fps,
        "people_every": settings.people_every,
        "detector": settings.detector.model_dump(),
        "tracker": settings.tracker.model_dump(),
        "appearance": plate is not None,
    }
    files.write_tracks(args.out, rows(), header)
    wall = time.perf_counter() - t0
    n = stats["n"]
    print(
        f"{n} frames in {wall:.1f} s ({n / max(wall, 1e-6):.1f} fps), "
        f"inference {stats['infer'] / max(n, 1):.1f} ms/frame -> {args.out}"
    )
    return 0


def _ball_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="ball candidates .jsonl")
    window_args(p)
    p.add_argument("--weights", help="override the settings' ball weights")
    settings_arg(p)


def _ball(args, frames=None) -> int:
    from padelcam.ball import detect as ball_detect  # torch: only for this stage

    settings = config.load_settings(args.settings)
    cfg = settings.ball
    step = max(1, round(video.probe(args.video).fps / settings.processing_fps))
    t0 = time.perf_counter()
    n, seen, fps = ball_detect.run(
        args.video,
        args.out,
        args.weights or cfg.weights,
        cfg.threshold,
        cfg.half,
        step,
        args.start,
        end_s(args),
        cfg.compile,
        frames,
        cfg.stride,
    )
    wall = time.perf_counter() - t0
    print(
        f"{n} frames at {fps:.0f} fps in {wall:.0f} s "
        f"({n / max(wall, 1e-6):.0f} fps); candidates in {seen} -> {args.out}"
    )
    return 0


def _cuts_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, required=True, help="cuts .json")
    window_args(p)


def _cuts(args, frames=None) -> int:
    found = cuts.detect(args.video, args.start, end_s(args), frames)
    cuts.save(args.out, found, args.video, args.start, end_s(args))
    print(f"{len(found)} cuts -> {args.out}")
    for t in found:
        print(f"  {int(t // 60)}:{t % 60:05.2f}")
    return 0


def _scan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", type=Path)
    p.add_argument("--tracks", type=Path, required=True, help="tracks .jsonl")
    p.add_argument("--ball", type=Path, required=True, help="ball candidates .jsonl")
    p.add_argument("--cuts", type=Path, required=True, help="cuts .json")
    window_args(p)
    p.add_argument(
        "--plate", type=Path, help="clean plate image (cached here if missing)"
    )
    p.add_argument(
        "--no-appearance", action="store_true", help="skip appearance descriptors"
    )
    settings_arg(p)


def _scan(args) -> int:
    """`track`, `ball` and `cuts` in one pass over the recording: each
    stage in a thread of its own on the frames it takes, decoded once."""
    settings = config.load_settings(args.settings)
    fps = video.probe(args.video).fps
    step = max(1, round(fps / settings.processing_fps))
    common = {
        "video": args.video,
        "start": args.start,
        "duration": args.duration,
        "settings": args.settings,
    }
    track = argparse.Namespace(
        **common, out=args.tracks, plate=args.plate, no_appearance=args.no_appearance
    )
    ball = argparse.Namespace(**common, out=args.ball, weights=None)
    cut = argparse.Namespace(**common, out=args.cuts)
    for path in (args.tracks, args.ball, args.cuts):
        path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames = video.frames(args.video, start_s=args.start, end_s=end_s(args))
    codes = video.share(
        frames,
        [
            (step, lambda fr: _track(track, fr)),
            (step, lambda fr: _ball(ball, fr)),
            (1, lambda fr: _cuts(cut, fr)),
        ],
    )
    print(f"scan: {time.perf_counter() - t0:.0f} s")
    return max(codes)


def _players_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("tracks", type=Path, help="output of `padelcam track`")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p.add_argument(
        "--positions", type=Path, metavar="JSONL", help="per-frame positions"
    )
    p.add_argument(
        "--debug-write", type=Path, metavar="MP4", help="annotated video, 720p"
    )
    p.add_argument("--video", type=Path, help="the recording, for --debug-write")
    p.add_argument(
        "--no-reid",
        action="store_true",
        help="keep the roster's labels, for comparison",
    )
    settings_arg(p)


def _players(args) -> int:
    if args.debug_write and not args.video:
        return fail("--debug-write needs --video")
    court_cfg = config.load(args.court)
    settings = config.load_settings(args.settings)
    header, rows = files.read_tracks(args.tracks)
    if tuple(header["frame_size"]) != tuple(court_cfg.frame_size):
        return fail(
            f"{args.tracks} is {header['frame_size']}, the calibration was made on "
            f"{court_cfg.frame_size}"
        )
    w, h = court_cfg.frame_size
    geo = players.Geometry(court_cfg.homography(), court_cfg.lens_model(), (h, w))
    cut_times = cuts.load(args.cuts)
    assigned, roster, geo = players.assign(
        [(t, tr) for _, t, tr in rows], geo, settings.players, cut_times
    )
    reid = None
    if header.get("appearance") and not args.no_reid:
        assigned, _, reid = identity.resolve(
            [(t, a) for (_, t, _), a in zip(rows, assigned)], cuts=cut_times
        )
    if args.positions:
        files.write_positions(args.positions, players.positions(rows, assigned))

    counts: dict[int, int] = {}
    hidden = {players.CUT_BY_FRAME: 0, players.CUT_BY_PERSON: 0}
    for a in assigned:
        counts[len(a)] = counts.get(len(a), 0) + 1
        for c in a.values():
            if c.foot.hidden:
                hidden[c.foot.hidden] += 1
    hm = geo.heights
    span = rows[-1][1] - rows[0][1] if len(rows) > 1 else 0
    print(
        f"{len(rows)} frames, {span:.0f} s; players per frame "
        f"{dict(sorted(counts.items()))}; feet extrapolated: frame edge "
        f"{hidden[players.CUT_BY_FRAME]}, "
        f"behind a player {hidden[players.CUT_BY_PERSON]}"
    )
    if hm:
        print(
            f"height model: {hm.a:.1f} + {hm.b:.3f} * row px ({hm.samples} boxes), "
            f"horizon row {-hm.a / hm.b:.0f}"
        )
    if reid is not None:
        print(
            f"re-id: {reid.segments} segments, {reid.relabelled} relabelled "
            f"({reid.relabelled_s:.0f} of {reid.total_s:.0f} s), "
            f"{reid.dropped_s:.0f} s left unlabelled"
        )
        for t0, t1, tid, old, new, d_old, d_new in reid.changes:
            print(
                f"  {t0:8.2f}-{t1:8.2f}s #{tid} {old} -> {new or 'none'}"
                f"  (distance {d_old:.2f} -> {d_new:.2f})"
            )
    elif not header.get("appearance"):
        print("re-id: off (tracks have no appearance descriptors)")
    if cut_times:
        print(f"edit cuts: {len(cut_times)}")
    per_hour = len(roster.log) / max(span / 3600, 1e-6)
    print(
        f"handovers: {len(roster.log)} ({per_hour:.0f}/h), "
        f"tracker swaps let go: {roster.swaps}"
    )
    for ho in roster.log:
        print(
            f"  {ho.t_s:8.2f}s {ho.label} #{ho.from_track} -> #{ho.to_track}"
            f"  {ho.distance_m:4.1f} m after {ho.gap_s:4.1f} s"
        )
    if args.debug_write:
        debug.write_video(args.debug_write, args.video, rows, assigned, geo, header)
    return 0


def _hit_candidates_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("ball", type=Path, help="output of `padelcam ball`")
    p.add_argument("--tracks", type=Path, required=True, help="`padelcam track` output")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument(
        "--positions",
        type=Path,
        required=True,
        help="`padelcam players --positions` output",
    )
    p.add_argument("--out", type=Path, required=True, help="candidates .jsonl")
    p.add_argument(
        "--video", type=Path, help="the recording (default: the ball file's)"
    )
    p.add_argument("--audio", type=Path, help="its sound, if not in the video file")
    p.add_argument("--no-audio", action="store_true", help="picture only")
    settings_arg(p)


def _hit_candidates(args) -> int:
    settings = config.load_settings(args.settings)
    vid = args.video or Path(files.read_ball_header(args.ball)["video"])
    sound = None if args.no_audio else (args.audio or vid)
    header, cands, took = hits.build(
        args.ball,
        args.court,
        args.tracks,
        args.positions,
        vid,
        settings.hits.pose_weights,
        sound,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits.save(args.out, header, cands)
    lag = header["audio"]["delay_s"] if header["audio"] else None
    print(
        f"{len(cands)} candidates, {sum(c.hitter is not None for c in cands)} at a player; "
        f"path {took['path']:.0f} s, pose {took['pose']:.0f} s, "
        + (f"sound {lag:+.2f} s late" if lag is not None else "no sound")
        + f" -> {args.out}"
    )
    return 0


def _poses_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("positions", type=Path, help="`padelcam players --positions` output")
    p.add_argument("--video", type=Path, required=True, help="the recording")
    p.add_argument("--out", type=Path, required=True, help="poses .npz")
    settings_arg(p)


def _poses(args) -> int:
    settings = config.load_settings(args.settings)
    t0 = time.perf_counter()
    p = pose.sample(
        args.positions, args.video, settings.hits.pose_weights, settings.rallies.step_s
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    p.save(args.out)
    posed = float(np.isfinite(p.K[..., 0, 0]).mean()) if len(p.t) else 0.0
    print(
        f"{len(p.t)} samples every {p.step_s} s, {100 * posed:.0f} % of players posed, "
        f"{time.perf_counter() - t0:.0f} s -> {args.out}"
    )
    return 0


def _rallies_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("candidates", type=Path, help="output of `padelcam hit-candidates`")
    p.add_argument("--poses", type=Path, required=True, help="`padelcam poses` output")
    p.add_argument(
        "--cuts", type=Path, metavar="JSON", help="output of `padelcam cuts`"
    )
    p.add_argument("--out", type=Path, help="rallies .csv")
    p.add_argument("--hits-out", type=Path, help="hits .csv, with their rally")
    p.add_argument("--no-audio", action="store_true", help="ignore the sound")
    p.add_argument("--labels", type=Path, help="hit_labeler .csv: score against it")
    settings_arg(p)


def _rallies(args) -> int:
    settings = config.load_settings(args.settings)
    header, cands = hits.load(args.candidates)
    if "net_stops" not in header:
        return fail(
            f"{args.candidates} has no net stops: run `padelcam hit-candidates` again"
        )
    chosen, with_sound = hits.choose(cands, header, settings.hits.model, args.no_audio)
    try:
        found = rallies.find(
            chosen,
            pose.Poses.load(args.poses),
            inplay.Model.load(settings.rallies.model),
            header["net_stops"],
            cuts.load(args.cuts),
            header.get("catches", []),
        )
    except ValueError as e:
        return fail(f"{args.poses}: {e}")
    kept = [c for r in found for c in r.hits]
    print(
        f"{len(found)} rallies "
        f"({sum(r.end_by == rallies.BY_NET for r in found)} end at the net, "
        f"{sum(r.end_by == rallies.BY_CATCH for r in found)} at a catch, "
        f"{sum(len(r.hits) == 1 for r in found)} of one serve), "
        f"{len(kept)} of {len(chosen)} hits in them ({used(with_sound)})"
    )
    if args.out:
        rallies.write_csv(args.out, found)
        print(f"  -> {args.out}")
    if args.hits_out:
        rally_of = {id(c): i for i, r in enumerate(found, 1) for c in r.hits}
        hits.write_csv(args.hits_out, kept, rally_of)
        print(f"  -> {args.hits_out}")
    if args.labels and cands:
        s = rallies.score(found, rallies.truth(args.labels, cands[0].t, cands[-1].t))
        print(
            f"  vs {args.labels}: {s.found} rallies found, {s.labelled} labelled; "
            f"of {s.judged + s.missed} wholly in the stretch {s.missed} missed, "
            f"start within {rallies.END_TOL_S} s {s.start_ok}/{s.judged}, "
            f"end {s.end_ok}/{s.judged}"
        )
        print(f"  hits in rallies, {hits.score_text(kept, args.labels)}")
    return 0


def _report_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("rallies", type=Path, help="rallies .csv of `padelcam rallies`")
    p.add_argument("--hits", type=Path, required=True, help="its hits .csv")
    p.add_argument(
        "--positions",
        type=Path,
        required=True,
        help="`padelcam players --positions` output",
    )
    p.add_argument("--ball", type=Path, required=True, help="`padelcam ball` output")
    p.add_argument("--court", type=Path, required=True, help="court_<match>.json")
    p.add_argument("--tracks", type=Path, required=True, help="`padelcam track` output")
    p.add_argument("--cuts", type=Path, metavar="JSON", help="`padelcam cuts` output")
    p.add_argument(
        "--poses",
        type=Path,
        help="`padelcam poses` output: drop more balls of other courts",
    )
    p.add_argument(
        "--video", type=Path, help="the recording (default: the ball file's)"
    )
    p.add_argument("--audio", type=Path, help="its sound, if not in the video file")
    p.add_argument("--out", type=Path, required=True, help="folder for everything")
    p.add_argument("--top", type=int, default=5, help="rallies in the highlights")
    p.add_argument("--no-video", action="store_true", help="the report alone")
    p.add_argument(
        "--epic", action="store_true", help="also highlights with the announcer"
    )
    p.add_argument(
        "--data-view",
        action="store_true",
        help="also highlights on the rendered court, no pixel of the footage",
    )
    settings_arg(p)


def _report(args) -> int:
    settings = config.load_settings(args.settings)
    b = recording.load(
        args.rallies,
        args.hits,
        args.positions,
        args.ball,
        args.court,
        args.tracks,
        args.cuts,
        args.video,
        args.audio,
        play=load_play(args.positions, args.poses, args.cuts, settings),
    )
    data = report.write(b, args.out)
    print(
        f"{data['rallies']} rallies, ball in play {data['in_play_share'] * 100:.0f}% "
        f"of the time, {data['shots']} shots"
    )
    shutil.copyfile(args.rallies, args.out / "rallies.csv")
    shutil.copyfile(args.hits, args.out / "hits.csv")
    print(f"  -> {args.out / 'report.html'}, report.json, rallies.csv, hits.csv")
    if args.no_video:
        return 0
    s = reel.condensed(b, args.out / "condensed.mp4")
    print(f"  -> {args.out / 'condensed.mp4'} ({s:.0f} s of {b.end - b.start:.0f} s)")
    variants = [(False, False)]
    if args.epic or args.data_view:
        variants.append((args.epic, args.data_view))
    for epic, data_view in variants:
        name = "highlights" + ("_epic" if epic else "") + ("_data" if data_view else "")
        out = args.out / f"{name}.mp4"
        s = reel.highlights(
            b, out, args.top, epic, data_view, settings.hits.pose_weights
        )
        print(f"  -> {out} ({s:.0f} s)")
    return 0


COMMANDS = {
    "track": (_track_args, _track),
    "ball": (_ball_args, _ball),
    "cuts": (_cuts_args, _cuts),
    "scan": (_scan_args, _scan),
    "players": (_players_args, _players),
    "hit-candidates": (_hit_candidates_args, _hit_candidates),
    "poses": (_poses_args, _poses),
    "rallies": (_rallies_args, _rallies),
    "report": (_report_args, _report),
}
