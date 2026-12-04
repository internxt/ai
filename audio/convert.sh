#!/usr/bin/env bash
#
# convert.sh: turn any audio into a 16 kHz, mono, 16-bit WAV,
# the format Whisper works with.
#
# Usage:  ./convert.sh AUDIO [OUTPUT.wav]
#
# Without an output path, the file is saved in the "converted" folder.

set -euo pipefail   # stop as soon as something fails

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: $0 AUDIO [OUTPUT.wav]" >&2
    exit 1
fi

INPUT="$1"
if [ ! -f "$INPUT" ]; then
    echo "Error: file not found: $INPUT" >&2
    exit 1
fi
if ! command -v ffmpeg >/dev/null; then
    echo "Error: ffmpeg is missing. Install it with: brew install ffmpeg" >&2
    exit 1
fi

# Full path, so that names with spaces or odd symbols work
INPUT="$(cd "$(dirname "$INPUT")" && pwd)/$(basename "$INPUT")"

if [ $# -eq 2 ]; then
    OUTPUT="$2"
else
    NAME="$(basename "$INPUT")"
    OUTPUT="$ROOT/converted/${NAME%.*}.wav"
    mkdir -p "$ROOT/converted"
fi

# Nothing is overwritten, so the original file is never at risk
if [ -e "$OUTPUT" ]; then
    echo "Error: $OUTPUT already exists" >&2
    echo "Delete it or choose another output name." >&2
    exit 1
fi

# -vn            ignore the video or cover art, if any
# -ar 16000      16,000 samples per second
# -ac 1          a single channel (mono)
# -c:a pcm_s16le 16 bits per sample, uncompressed
ffmpeg -nostdin -hide_banner -loglevel error \
    -i "$INPUT" -vn -ar 16000 -ac 1 -c:a pcm_s16le -f wav "$OUTPUT"

echo "Converted: $OUTPUT"
