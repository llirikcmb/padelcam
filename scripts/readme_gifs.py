"""The README's GIF, in the data view: the court rendered from the
calibration, the players as their pose skeletons, the ball, the shots.
No pixel of the recording is in it, so it can be shown in the repo.

Needs `make demo` (match A, 25:00-30:00) first.

    uv run python scripts/readme_gifs.py
"""

import subprocess
import tempfile
from pathlib import Path

from padelcam import config
from padelcam.media import video
from padelcam.output import epic, recording, reel
from padelcam.people.inplay import Play

ROOT = Path(__file__).resolve().parents[1]
STEM = "match_a_1500"
OUT = ROOT / "docs/media"
# (file, rally, from, to (s of the recording), epic)
CLIPS = (("serious.gif", 8, 1627.4, 1634.4, False),)
WIDTH, FPS = 640, 15
GIF_FILTER = (
    "fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
    "[a]palettegen=max_colors=128:stats_mode=diff[p];"
    "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
)


def main() -> None:
    d = ROOT / "data"
    settings = config.load_settings(ROOT / "configs/settings.json")
    b = recording.load(
        d / f"rallies/{STEM}.csv",
        d / f"rallies/{STEM}_hits.csv",
        d / f"positions/{STEM}.jsonl",
        d / f"ball/{STEM}.jsonl",
        ROOT / "configs/court_match_a.json",
        d / f"tracks/{STEM}.jsonl",
        d / f"cuts/{STEM}.json",
        sound=None,
        play=Play.load(
            d / f"positions/{STEM}.jsonl",
            d / f"poses/{STEM}.npz",
            ROOT / settings.rallies.model,
            d / f"cuts/{STEM}.json",
        ),
    )
    painter = reel.Painter(b, data_view=True, pose_weights=settings.hits.pose_weights)
    rallies = {r.number: r for r in b.rallies}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, number, start, end, epic_mode in CLIPS:
        r = rallies[number]
        calls = epic.calls([h.t for h in r.hits]) if epic_mode else None
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "clip.mp4"
            w = reel.Writer(mp4, b.fps)
            for fr in video.frames(b.video, step=b.step, start_s=start, end_s=end):
                w.write(painter.frame(fr.image, fr.index, fr.t_s, r, calls))
            w.close(None)
            gif = OUT / name
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(mp4),
                    "-vf",
                    GIF_FILTER.format(fps=FPS, width=WIDTH),
                    str(gif),
                ],
                check=True,
            )
        print(f"{gif.relative_to(ROOT)}: {gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
