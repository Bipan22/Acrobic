#!/bin/bash
# v2: unpack the job's own files (flow clips, local stills/music) from release job-<slug> into $JOB_DIR, if that release
# exists. A job that only uses URL sources needs no release at all.
set -euo pipefail
SLUG=$1; mkdir -p /tmp/dl
if ! gh release view "job-$SLUG" -R "$GITHUB_REPOSITORY" >/dev/null 2>&1; then echo "no release job-$SLUG (URL sources only)"; exit 0; fi
if ! gh release view "job-$SLUG" -R "$GITHUB_REPOSITORY" --json assets --jq '.assets[].name' | grep -q '^assets'; then echo "release job-$SLUG has no assets*.tar"; exit 0; fi
for i in 1 2 3 4 5; do
  gh release download "job-$SLUG" -R "$GITHUB_REPOSITORY" -p 'assets*.tar' -D /tmp/dl --clobber && break
  echo "::warning::asset download attempt $i failed"; sleep $((i * 5))
  [ $i = 5 ] && { echo "::error::cannot download release job-$SLUG assets"; exit 1; }
done
for t in /tmp/dl/assets*.tar; do tar xf "$t" -C "$JOB_DIR"; done
find "$JOB_DIR" -maxdepth 2 -type f | head -50
