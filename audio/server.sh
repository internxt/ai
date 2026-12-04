#!/usr/bin/env bash
#
# server.sh: open the page app_demo/audio.html with the transcriber running.
#
# Usage:  ./server.sh [MODEL]
#
#   MODEL  base-q5_0 (default), base-q8_0, base, small-q5_0, small-q8_0 or small
#
# Stop it with Ctrl+C. It can only be used from this computer.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHISPER="$ROOT/whisper.cpp"
SERVER="$WHISPER/build/bin/whisper-server"
MODEL_NAME="${1:-base-q5_0}"
MODEL="$WHISPER/models/ggml-$MODEL_NAME.bin"
THREADS="${THREADS:-4}"
PORT=8040   # if you change it, change it in app_demo/audio.html too
URL="http://127.0.0.1:$PORT"

# --- Checks -----------------------------------------------------------------
if [ ! -f "$MODEL" ]; then
    echo "Error: model not found: $MODEL_NAME" >&2
    exit 1
fi
if [ ! -x "$SERVER" ]; then
    echo "Error: whisper-server is missing. whisper.cpp has to be built." >&2
    exit 1
fi
if ! command -v ffmpeg >/dev/null; then
    echo "Error: ffmpeg is missing. Install it with: brew install ffmpeg" >&2
    exit 1
fi
if curl -s -o /dev/null "$URL/"; then
    echo "Error: port $PORT is already in use." >&2
    echo "The server may already be open in another terminal: $URL/audio.html" >&2
    exit 1
fi

# Received audio goes through a temporary folder that is deleted on exit
mkdir -p "$ROOT/transcripts"
TMP="$(mktemp -d "$ROOT/transcripts/.tmp.XXXXXX")"
PID=""
trap '[ -z "$PID" ] || kill "$PID" 2>/dev/null || true; rm -rf "$TMP"' EXIT

# --- Start ------------------------------------------------------------------
# --public   folder with the web page
# --convert  convert with ffmpeg whatever the browser sends
# -bs 5      same search as transcribe.sh, so that the text matches
echo "Loading $MODEL_NAME..."
"$SERVER" -m "$MODEL" -l es -t "$THREADS" -bs 5 \
    --host 127.0.0.1 --port "$PORT" \
    --public "$ROOT/app_demo" --convert --tmp-dir "$TMP" \
    >"$TMP/whisper.log" 2>&1 &
PID=$!

# Wait until the model is loaded
until curl -sf -o /dev/null "$URL/health"; do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Error: the server did not start. Last lines of its log:" >&2
        tail -n 15 "$TMP/whisper.log" >&2
        exit 1
    fi
    sleep 0.2
done

echo "Ready. Open this page: $URL/audio.html"
echo "To stop: Ctrl+C"

# When run from a terminal, open the browser directly
if [ -t 1 ] && command -v open >/dev/null; then
    open "$URL/audio.html"
fi

wait "$PID"
