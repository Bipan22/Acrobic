#!/bin/bash
# Use the engine version the job pins (job.json "engine": "1.0.0") so old jobs rebuild identically.
# Overlays engine/, fonts/, requirements.lock and pins.json from tag engine-v<ver> when it differs from engine/VERSION.
set -euo pipefail
WANT=$(python3 -c "import json;print(json.load(open('jobs/$1/job.json')).get('engine',''))")
HAVE=$(cat engine/VERSION)
if [ -z "$WANT" ] || [ "$WANT" = "$HAVE" ]; then echo "engine $HAVE"; exit 0; fi
git fetch --depth=1 origin "refs/tags/engine-v$WANT:refs/tags/engine-v$WANT"
git checkout "engine-v$WANT" -- engine fonts requirements.lock pins.json
echo "engine pinned to $WANT (main has $HAVE)"
