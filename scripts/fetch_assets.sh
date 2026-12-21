#!/bin/bash
# Fetch a job's input assets from release job-<slug> (retried) and unpack into $JOB_DIR.
set -euo pipefail
SLUG=$1; mkdir -p /tmp/dl
for i in 1 2 3 4 5; do
  gh release download "job-$SLUG" -R "$GITHUB_REPOSITORY" -p 'assets*.tar' -D /tmp/dl --clobber && break
  echo "::warning::asset download attempt $i failed"; sleep $((i * 5))
  [ $i = 5 ] && { echo "::error::cannot download release job-$SLUG assets"; exit 1; }
done
for t in /tmp/dl/assets*.tar; do tar xf "$t" -C "$JOB_DIR"; done
du -sh "$JOB_DIR"
