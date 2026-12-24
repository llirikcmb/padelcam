# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["chatterbox-tts", "demucs", "soundfile", "numpy", "setuptools<81"]
# ///
"""Make epic mode's announcer lines (padelcam.output.epic) from a reference
recording of the phrases, in a synthetic voice.

For each line: cut it from the reference recording; for some, keep the
voice alone (Demucs, MIT) to lose the recording's echo; convert it into
the voice of scripts/voice_reference.py (Chatterbox VC, MIT, which also
marks its output with Resemble's inaudible Perth watermark); give it back
the loudness contour of the original, which the conversion flattens;
build a fast "M-M-M-" stutter where asked (the conversion smears fast
repeats, so one clean syllable is converted and repeated); then a lower
pitch, an arena echo, and peak normalisation. Results go to
src/padelcam/assets/epic, and the pipeline only reads them.

    uv run scripts/voice_reference.py data/voice/onyx_ref.wav
    uv run scripts/epic_voice.py REFERENCE --voice data/voice/onyx_ref.wav

The cut times fit the reference recording the stored lines were made
from; another recording needs its own. Chatterbox samples at random:
the seed fixes a run, but the stored lines came from earlier runs and
were chosen by ear, so a new run sounds alike, not the same.
"""

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src/padelcam/assets/epic"
SR = 24000
ARENA = (
    "asetrate=24000*0.88,aresample=24000,atempo=1.02,"
    "aecho=0.8:0.6:90|180:0.25|0.12,aecho=0.8:0.7:40|70|110:0.18|0.12|0.08"
)
PEAK_DB = -1.0


@dataclass(frozen=True)
class Line:
    """Where a line is in the reference recording and how it is made."""

    start: float  # seconds
    end: float
    separate: bool = False  # the voice alone, without the echo
    stutter: tuple[int, int] | None = None  # repeats of the first syllable, ms apart
    seed: int = 0
    fade_out: float = 0.08


LINES = {
    "double_kill": Line(1.62, 3.25, separate=True),
    "triple_kill": Line(3.62, 5.30, separate=True),
    "mega_kill": Line(18.46, 20.70),  # its own stutter survives the conversion
    "monster_kill": Line(23.59, 25.80, stutter=(8, 98)),  # from the last M
    "rampage": Line(7.72, 9.85),
    "unstoppable": Line(14.42, 15.95, separate=True, seed=3, fade_out=0.1),
    "godlike": Line(21.28, 22.65, separate=True),
}


def ffmpeg(args: list[str], data: np.ndarray | None = None) -> np.ndarray:
    """Run ffmpeg on raw mono float samples at SR (or a file in args);
    raw mono float samples at SR out."""
    cmd = ["ffmpeg", "-v", "error"]
    if data is not None:
        cmd += ["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-"]
    cmd += args + ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = None if data is None else data.astype(np.float32).tobytes()
    r = subprocess.run(cmd, input=raw, capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).copy()


def separate_voice(path: Path) -> np.ndarray:
    """The voice of the whole recording without its echo, mono at SR."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs_ft").eval()
    sr = model.samplerate
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr),
         "-f", "f32le", "-"],
        capture_output=True, check=True,
    )  # fmt: skip
    x = torch.from_numpy(np.frombuffer(r.stdout, np.float32).reshape(-1, 2).T.copy())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        out = apply_model(model, x[None], device=device, shifts=2, overlap=0.5)[0]
    voice = out[model.sources.index("vocals")].mean(0).cpu().numpy()
    return ffmpeg(["-af", f"aresample={SR}"], voice) if sr != SR else voice


def cut(x: np.ndarray, line: Line) -> np.ndarray:
    part = x[int(line.start * SR) : int(line.end * SR)].copy()
    k_in, k_out = int(0.005 * SR), int(line.fade_out * SR)
    part[:k_in] *= np.linspace(0, 1, k_in)
    part[-k_out:] *= np.linspace(1, 0, k_out)
    return part


def envelope(x: np.ndarray, win: int = 240) -> np.ndarray:
    return np.sqrt(np.convolve(x * x, np.ones(win) / win, "same")) + 1e-5


def contour(converted: np.ndarray, original: np.ndarray) -> np.ndarray:
    """The converted line with the original's loudness contour: up to
    +12 dB where the original is louder, down to -6 dB, smoothed 20 ms."""
    n = min(len(converted), len(original))
    a, b = envelope(original[:n]), envelope(converted[:n])
    gain = np.clip((a / a.max()) / (b / b.max()), 0.5, 4.0)
    gain = np.convolve(gain, np.ones(480) / 480, "same")
    return converted[:n] * gain


def stutter(x: np.ndarray, repeats: int, period_ms: int) -> np.ndarray:
    """The first syllable of x, cut to 70 % of the period, `repeats`
    times, then x."""
    per = int(SR * period_ms / 1000)
    unit = x[: int(per * 0.7)].copy()
    k = int(0.005 * SR)
    unit[:k] *= np.linspace(0, 1, k)
    unit[-k:] *= np.linspace(1, 0, k)
    one = np.concatenate([unit, np.zeros(per - len(unit), np.float32)])
    return np.concatenate([one] * repeats + [x])


def arena(x: np.ndarray) -> np.ndarray:
    y = ffmpeg(["-af", ARENA], x)
    return y / np.abs(y).max() * 10 ** (PEAK_DB / 20)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("reference", type=Path, help="the recording of the phrases")
    ap.add_argument(
        "--voice", type=Path, required=True, help="voice_reference.py output"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", nargs="*", help="just these lines")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from chatterbox.vc import ChatterboxVC

    lines = {k: v for k, v in LINES.items() if not args.only or k in args.only}
    whole = ffmpeg(["-i", str(args.reference), "-vn"])
    voice = (
        separate_voice(args.reference)
        if any(v.separate for v in lines.values())
        else None
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vc = ChatterboxVC.from_pretrained(device)
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "_line.wav"
    for slug, line in lines.items():
        original = cut(voice if line.separate else whole, line)
        sf.write(tmp, original, SR)
        torch.manual_seed(line.seed)
        converted = vc.generate(audio=str(tmp), target_voice_path=str(args.voice))
        converted = converted.squeeze(0).cpu().numpy()
        if vc.sr != SR:
            converted = ffmpeg(["-af", f"aresample={SR}"], converted)
        x = contour(converted, original)
        if line.stutter:
            x = stutter(x, *line.stutter)
        out = args.out / f"{slug}.ogg"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1",
             "-i", "-", "-ar", "48000", "-c:a", "libopus", "-b:a", "64k", str(out)],
            input=arena(x).astype(np.float32).tobytes(), check=True,
        )  # fmt: skip
        print(f"{slug}: {len(x) / SR:.2f} s -> {out}")
    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
