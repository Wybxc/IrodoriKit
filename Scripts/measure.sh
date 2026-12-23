#!/bin/bash
# Collect system-wide power outside the inference process.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: Scripts/measure.sh OUTPUT_PREFIX [irodori-bench options]" >&2
    exit 2
fi
prefix=$1
shift
bin=${IRODORI_BUILD_DIR:-.build/xcode}/Build/Products/Release/irodori-bench
monitor=${MACMON:-macmon}
command -v "$monitor" >/dev/null || { echo "Install macmon or set MACMON to its executable path" >&2; exit 1; }
if [[ ! -x $bin ]]; then
    echo "Build the benchmark with Scripts/build.sh irodori-bench" >&2
    exit 1
fi
mkdir -p "$(dirname "$prefix")"
"$monitor" pipe -i 100 > "$prefix.power" &
pid=$!
stop() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap stop EXIT
sleep 3
kill -0 "$pid"
MLX_ENABLE_TF32=0 "$bin" "$@" > "$prefix.jsonl"
sleep 1
stop
trap - EXIT
python3 Scripts/analyze.py "$prefix.jsonl" --power "$prefix.power" --csv "$prefix.csv"
