#!/bin/bash
# Retrying, checksum-verified download.  usage: fetch.sh URL OUT [SHA256]
set -euo pipefail
url=$1; out=$2; sha=${3:-}
for i in 1 2 3 4 5; do
  if curl -fsSL --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 20 -o "$out.part" "$url"; then
    if [ -z "$sha" ] || echo "$sha  $out.part" | sha256sum -c --quiet -; then mv "$out.part" "$out"; exit 0; fi
    echo "::warning::checksum mismatch for $url (attempt $i)"
  else echo "::warning::download failed $url (attempt $i)"; fi
  sleep $((i * 5))
done
echo "::error::could not fetch $url"; exit 1
