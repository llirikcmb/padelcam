#!/usr/bin/env sh
# Download the match recordings the pilot is built and measured on
# into data/samples/. All three are public YouTube videos filmed from a fixed
# camera behind and above the court; they stay on this machine and are not
# redistributed (see README, "Footage and licences").
#
#   match_a  Padel Flow, "Watch Beginner Padel Players Face Off | Full Game"
#            club replay camera, strong wide-angle distortion, 1080p60, 54 min
#   match_b  SCI-MX Padel Series Manchester, Tapia/Chingotto vs Garrido/Aguirre,
#            exhibition, one fixed camera behind the back glass (reflections),
#            professionals, 1080p25, 57 min
#   match_c  Explore Padel, "Intermediate LvL 2+ | Full Match"
#            another club, wide-angle camera, 1080p25, 28 min
#   match_c2 Explore Padel, "Crazy Match | Intermediate LvL 3.5+ | Full Match"
#            C's venue, the next court, camera high as in C, 1080p25, 62 min;
#            training material for adapting to that venue, never measured on
#   match_d  Explore Padel, "Intermediate LvL 3+ | New Partner | Full Match"
#            a third venue, transparent walls, matches on the next courts,
#            1080p25, 34 min; the fresh match C' for the final numbers
#   match_e  Padel Match Point, "Padel Match level 3 | Game Padel Center |
#            full match", another club, camera further back from the glass,
#            courts in play behind the far wall, 83 min; training material
#            for balls behind the far glass, never measured on
#
# `EXTRA=1` also fetches two reserves: the second SCI-MX exhibition
# (Augsburger/Lebron vs Garrido/Yanguas, 30 min) and the FIP World
# Championships 2024 final broadcast (replays and close-ups, 2 h), for the
# optional main-view filter.
#
# Names as arguments fetch only those (`scripts/get_samples.sh match_a`).
#
# Video only, H.264 when YouTube offers it, so OpenCV decodes it with the
# stock FFmpeg; the sound of the matches hits are measured on goes to a
# separate <name>.audio.m4a (the hit model can use the click of the ball).
# When YouTube asks to sign in ("confirm you're not a bot"), pass yt-dlp
# your own browser's cookies: `YTDLP_ARGS="--cookies-from-browser firefox"`.
# Without a JavaScript runtime yt-dlp sees few formats ("Requested format is
# not available"): install `yt-dlp[default]` and add `--js-runtimes node`
# (deno is used without the flag).
# Needs yt-dlp: `uv tool install yt-dlp` or any recent version on PATH. A
# file that is already complete is skipped.
set -eu

cd "$(dirname "$0")/.."
DEST="${SAMPLES_DIR:-data/samples}"
mkdir -p "$DEST"

if command -v yt-dlp >/dev/null 2>&1; then
    YTDLP=yt-dlp
else
    YTDLP="uvx yt-dlp"
fi

ONLY=" $* "
want() {
    [ "$ONLY" = "  " ] || case $ONLY in *" $1 "*) true ;; *) false ;; esac
}

get() {
    name=$1
    want "$name" || return 0
    id=$2
    out="$DEST/$name.mp4"
    if [ -f "$out" ] && [ ! -f "$out.part" ]; then
        echo "skip  $out"
        return
    fi
    echo "get   $name (youtube $id)"
    $YTDLP --no-warnings --no-playlist ${YTDLP_ARGS:-} \
        -f "bv*[height<=1080][vcodec^=avc1][ext=mp4]/bv*[height<=1080][ext=mp4]/bv*[height<=1080]" \
        --merge-output-format mp4 \
        -o "$out" "https://www.youtube.com/watch?v=$id"
}

get_audio() {
    name=$1
    want "$name" || return 0
    id=$2
    out="$DEST/$name.audio.m4a"
    if [ -f "$out" ] && [ ! -f "$out.part" ]; then
        echo "skip  $out"
        return
    fi
    echo "get   $name sound (youtube $id)"
    $YTDLP --no-warnings --no-playlist ${YTDLP_ARGS:-} -f "bestaudio[ext=m4a]" \
        -o "$out" "https://www.youtube.com/watch?v=$id"
}

get match_a CkVep4rP2dI
get match_b Qg4o87Yvw8M
get match_c sW1huGNKY8U
get match_c2 afAFDLU3v9s
get match_d Jy5_QcwCf8U
get match_e q82J5AsH3mc
get_audio match_a CkVep4rP2dI
get_audio match_c sW1huGNKY8U
get_audio match_c2 afAFDLU3v9s
get_audio match_d Jy5_QcwCf8U
get_audio match_e q82J5AsH3mc
if [ "${EXTRA:-0}" = "1" ]; then
    get extra_scimx2 vBysqImXIGM
    get extra_fip2024_broadcast cYE-wOiUwpA
fi
echo "samples in $DEST"
