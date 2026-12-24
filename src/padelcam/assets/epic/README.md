# Epic mode voice lines

The announcer's lines for `--epic` (padelcam.output.epic), one file per call:
double, triple, mega and monster kill, rampage, unstoppable, godlike.

How they were made, all locally:

1. A guide take of the seven phrases, for the intonation (not in this
   repository), is cut into lines; for some, the voice alone is kept
   with [Demucs](https://github.com/adefossez/demucs) (MIT) to lose the
   room's echo.
2. Each line is converted into a synthetic voice with
   [Chatterbox VC](https://github.com/resemble-ai/chatterbox) (MIT): the
   target is ten seconds of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
   (Apache 2.0) in its preset voice `am_onyx`. Chatterbox marks its output
   with Resemble AI's inaudible Perth watermark.
3. The guide take's loudness contour is put back (the conversion
   flattens the punch of the opening), the fast "M-M-M-" of monster kill
   is built from one converted syllable, and the lines get a lower pitch
   and an arena echo.

Several variants of each line were made and the stored ones chosen by
ear. To make them again:

    uv run scripts/voice_reference.py data/voice/onyx_ref.wav
    uv run scripts/epic_voice.py GUIDE --voice data/voice/onyx_ref.wav
