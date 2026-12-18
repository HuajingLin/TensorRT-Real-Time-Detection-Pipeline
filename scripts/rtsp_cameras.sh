#!/usr/bin/env bash
# Simulate N live RTSP cameras on this machine.
#   bash scripts/rtsp_cameras.sh 4 test.mp4     -> rtsp://localhost:8554/cam0 ... cam3
#   bash scripts/rtsp_cameras.sh stop            -> stop server and streams
#
# MediaMTX is a small RTSP server. ffmpeg publishes the video to it in a loop,
# in real time (-re), copying the H.264 stream without re-encoding (-c copy),
# exactly what an IP camera sends.
set -euo pipefail

if [ "${1:-}" = "stop" ]; then
  pkill -f "ffmpeg -hide_banner -re" || true
  pkill -x mediamtx || true
  echo "stopped"
  exit 0
fi

N=${1:-4}
VIDEO=${2:-test.mp4}
mkdir -p rtsp && cd rtsp

if [ ! -x mediamtx ]; then
  URL=$(curl -s https://api.github.com/repos/bluenviron/mediamtx/releases/latest \
        | grep -o '"browser_download_url": *"[^"]*linux_amd64.tar.gz"' | head -n 1 | cut -d'"' -f4)
  echo "downloading $URL"
  curl -sL "$URL" | tar xz
fi

pgrep -x mediamtx > /dev/null || { ./mediamtx > mediamtx.log 2>&1 & sleep 1; }
cd ..

for i in $(seq 0 $((N - 1))); do
  ffmpeg -hide_banner -re -stream_loop -1 -fflags +genpts -i "$VIDEO" -c copy -f rtsp \
         -rtsp_transport tcp "rtsp://localhost:8554/cam$i" > "rtsp/cam$i.log" 2>&1 &
done
sleep 2
echo "$N cameras publishing:"
for i in $(seq 0 $((N - 1))); do echo "  rtsp://localhost:8554/cam$i"; done
echo "stop with: bash scripts/rtsp_cameras.sh stop"
