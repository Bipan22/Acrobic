#!/usr/bin/env bash
# Download the pinned ffmpeg build into tools/ffmpeg-bin, verify its sha256, print its version line.
# Network step: bounded time, retries; a mismatch or 404 fails loudly (update tools/ffmpeg.lock).
set -euo pipefail
cd "$(dirname "$0")"
source <(grep -E '^(URL|SHA256)=' ffmpeg.lock)
mkdir -p ffmpeg-bin
if [ -x ffmpeg-bin/ffmpeg ] && [ -x ffmpeg-bin/ffprobe ] && [ "$(cat ffmpeg-bin/.sha256 2>/dev/null)" = "$SHA256" ]; then
  echo "ffmpeg already present ($SHA256)"; ffmpeg-bin/ffmpeg -version | head -1; exit 0
fi
tmp=$(mktemp -d)
curl -fL --retry 4 --retry-delay 5 --connect-timeout 20 --max-time 240 -o "$tmp/ff.tar.xz" "$URL" \
  || { echo "::error title=ffmpeg::download failed: $URL (pin may be gone; update tools/ffmpeg.lock)"; exit 1; }
echo "$SHA256  $tmp/ff.tar.xz" | sha256sum -c - \
  || { echo "::error title=ffmpeg::sha256 mismatch for the pinned ffmpeg build"; exit 1; }
tar -xJf "$tmp/ff.tar.xz" -C "$tmp"
cp "$tmp"/ffmpeg-*/bin/ffmpeg "$tmp"/ffmpeg-*/bin/ffprobe ffmpeg-bin/
echo "$SHA256" > ffmpeg-bin/.sha256
rm -rf "$tmp"
ffmpeg-bin/ffmpeg -version | head -1
