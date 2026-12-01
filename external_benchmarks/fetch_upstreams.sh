#!/usr/bin/env bash
# Restore the gitignored third-party systems at the exact revisions the paper evaluated.
# Reads MANIFEST.json (same directory). Usage: bash external_benchmarks/fetch_upstreams.sh
set -euo pipefail
cd "$(dirname "$0")"

clone_pin() {  # name url commit
  local name="$1" url="$2" commit="$3"
  if [ -d "$name/.git" ]; then
    echo "$name: already present ($(git -C "$name" rev-parse --short HEAD))"
  else
    git clone "$url" "$name"
  fi
  git -C "$name" fetch --quiet origin "$commit" 2>/dev/null || true
  git -C "$name" checkout --quiet "$commit"
  echo "$name pinned at $commit"
}

clone_pin HippoRAG           https://github.com/OSU-NLP-Group/HippoRAG.git          d437bfb1805278b81e20c82357ed3f7d90f14901
clone_pin Temporal-GraphRAG  https://github.com/hanjiale/Temporal-GraphRAG.git      58a57e0bc173064fa0ad7ccf595cf6e266523619
clone_pin VersionRAG         https://github.com/danielhuwiler/versionrag.git        2a2cbe8f285557f99dc7a79d6df7134e1e3eccff

echo "done. ECT-QA data ships inside Temporal-GraphRAG (ect-qa/)."
