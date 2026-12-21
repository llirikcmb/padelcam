# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["kokoro>=0.9.4", "soundfile", "numpy", "torch<2.12"]
# ///
"""The voice of epic mode's announcer: ten seconds of Kokoro-82M (Apache
2.0) speaking in its preset voice am_onyx. scripts/epic_voice.py turns
the announcer's lines into this voice.

    uv run scripts/voice_reference.py [data/voice/onyx_ref.wav]
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

TEXT = (
    "Welcome to the arena. Tonight the players are ready, the crowd is loud, "
    "and every point matters. Watch the ball, follow the rally, and see who "
    "will take the next game!"
)


def main() -> None:
    from kokoro import KPipeline

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/voice/onyx_ref.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    parts = [np.asarray(r.audio) for r in tts(TEXT, voice="am_onyx", speed=0.95)]
    sf.write(out, np.concatenate(parts), 24000)
    print(out)


if __name__ == "__main__":
    main()
