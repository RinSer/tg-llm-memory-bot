#!/bin/zsh
# Removes the com.apple.quarantine attribute macOS sets on a file
# downloaded via a browser (e.g. a GitHub Release) -- that flag is what
# makes Gatekeeper block/warn on first launch. Run this once per
# downloaded binary; no code signing needed. See README.md's "macOS
# Gatekeeper" section.
#
# Expects a tg-llm-memory-bot_darwin_* binary (as named by the release
# workflow, e.g. tg-llm-memory-bot_darwin_arm64) to sit next to this
# script -- download both from the same GitHub Release into the same
# folder.
dir="$(dirname "$0")"
setopt null_glob
bins=("$dir"/tg-llm-memory-bot_darwin_*(N))

if (( ${#bins[@]} == 0 )); then
  echo "No tg-llm-memory-bot_darwin_* binary found next to this script in $dir" >&2
  exit 1
elif (( ${#bins[@]} > 1 )); then
  echo "Multiple binaries found -- run manually: xattr -d com.apple.quarantine <path>" >&2
  printf '%s\n' "${bins[@]}" >&2
  exit 1
fi

xattr -d com.apple.quarantine "${bins[1]}"
echo "Cleared quarantine on ${bins[1]}"
