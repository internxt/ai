#!/usr/bin/env bash
#
# transcribe.sh: transcribe an audio in Spanish with whisper.cpp.
#
# Usage:  ./transcribe.sh AUDIO MODEL
#
#   AUDIO  any format ffmpeg understands (mp3, m4a, ogg, wav...)
#   MODEL  base, small, small-q5_0, small-q8_0 or the path to a .bin file
#
# The text is saved in transcripts/NAME_MODEL.txt. If you repeat the same audio
# with the same model, the new .txt replaces the old one.
#
# To change the number of CPU threads (4 by default):
#   THREADS=2 ./transcribe.sh AUDIO MODEL

set -euo pipefail   # stop as soon as something fails
export LC_ALL=C     # decimals with a dot, to be able to compute with them

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHISPER="$ROOT/whisper.cpp"
CLI="$WHISPER/build/bin/whisper-cli"
THREADS="${THREADS:-4}"

if [ $# -ne 2 ]; then
    echo "Usage: $0 AUDIO MODEL" >&2
    echo "Available models:" >&2
    for m in "$WHISPER"/models/ggml-*.bin; do
        m="$(basename "$m" .bin)"
        echo "  ${m#ggml-}" >&2
    done
    exit 1
fi

AUDIO="$1"
MODEL="$2"

# --- Checks -----------------------------------------------------------------
if [ ! -f "$AUDIO" ]; then
    echo "Error: audio not found: $AUDIO" >&2
    exit 1
fi
# The model can be a short name (small) or the path to a .bin
if [ ! -f "$MODEL" ]; then
    MODEL="$WHISPER/models/ggml-$MODEL.bin"
fi
if [ ! -f "$MODEL" ]; then
    echo "Error: model not found: $2" >&2
    echo "Run $0 on its own to see the available ones." >&2
    exit 1
fi
if [ ! -x "$CLI" ]; then
    echo "Error: whisper-cli is missing. whisper.cpp has to be built." >&2
    exit 1
fi
if ! command -v ffprobe >/dev/null; then
    echo "Error: ffmpeg is missing. Install it with: brew install ffmpeg" >&2
    exit 1
fi

AUDIO="$(cd "$(dirname "$AUDIO")" && pwd)/$(basename "$AUDIO")"
NAME="$(basename "$AUDIO")"
NAME="${NAME%.*}"
MODEL_NAME="$(basename "$MODEL" .bin)"
MODEL_NAME="${MODEL_NAME#ggml-}"
OUTPUT="$ROOT/transcripts/${NAME}_${MODEL_NAME}.txt"

# Temporary folder, deleted on exit even if something fails
mkdir -p "$ROOT/transcripts"
TMP="$(mktemp -d "$ROOT/transcripts/.tmp.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# --- 1. Convert, only if needed ---------------------------------------------
# ffprobe describes the audio: container, codec, sample rate and channels
CONTAINER="$(ffprobe -v error -show_entries format=format_name -of csv=p=0 "$AUDIO")"
STREAM="$(ffprobe -v error -select_streams a:0 \
    -show_entries stream=codec_name,sample_rate,channels -of csv=p=0 "$AUDIO")"

if [ -z "$STREAM" ]; then
    echo "Error: the file has no audio: $AUDIO" >&2
    exit 1
fi

if [ "$CONTAINER" = "wav" ] && [ "$STREAM" = "pcm_s16le,16000,1" ]; then
    echo "The audio is already a 16 kHz mono 16-bit WAV: no need to convert."
    WAV="$AUDIO"
else
    echo "Converting to 16 kHz mono 16-bit WAV..."
    WAV="$TMP/audio.wav"
    "$ROOT/convert.sh" "$AUDIO" "$WAV" >/dev/null
fi

DURATION="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WAV")"

# --- 2. Transcribe ----------------------------------------------------------
echo "Transcribing with $MODEL_NAME ($THREADS threads)..."
echo

# -l es    the audio is in Spanish
# -otxt    save the text in a .txt
# -of      name of the .txt, without the extension
# "time" measures how long it takes; technical messages go to a temporary log
exec 3>&1
TIMEFORMAT=%R
if ! ELAPSED="$( { time "$CLI" -m "$MODEL" -f "$WAV" -l es -t "$THREADS" \
        -otxt -of "$TMP/text" >&3 2>"$TMP/whisper.log"; } 2>&1 )" \
        || [ ! -f "$TMP/text.txt" ]; then
    echo "Error: whisper-cli failed. Last lines of its log:" >&2
    tail -n 15 "$TMP/whisper.log" >&2
    exit 1
fi
mv -f "$TMP/text.txt" "$OUTPUT"

# --- 3. Summary -------------------------------------------------------------
echo
echo "Text saved in: $OUTPUT"
awk -v d="$DURATION" -v t="$ELAPSED" 'BEGIN {
    printf "Audio length:  %.1f s\n", d
    printf "Whisper time:  %.1f s", t
    if (t > 0) printf "  (%.1f times faster than the audio)", d / t
    printf "\n"
}'
