#!/bin/bash
# Inserts a new "## [<version>] - <date>" section into CHANGELOG.md, listing
# every commit since the previous version tag. Run from the repo root with
# the tag that was just pushed, e.g.:
#
#   scripts/update-changelog.sh v1.1.0
#
# Used by .github/workflows/release.yml right after a version tag triggers
# a release build; safe to run manually too. Requires full tag history
# (a shallow clone may not see the previous tag -- `git fetch --tags
# --unshallow` first if needed).
set -euo pipefail

VERSION="${1:?usage: update-changelog.sh vX.Y.Z}"
CHANGELOG="$(dirname "$0")/../CHANGELOG.md"

if [ ! -f "$CHANGELOG" ]; then
  echo "error: $CHANGELOG not found" >&2
  exit 1
fi

DATE="$(date -u +%Y-%m-%d)"

# The most recently created tag other than the one we're releasing now --
# --sort=-creatordate first, then take the first that isn't $VERSION.
PREV_TAG="$(git tag --sort=-creatordate | grep -F -x -v "$VERSION" | head -n1 || true)"

if [ -n "$PREV_TAG" ]; then
  RANGE="$PREV_TAG..$VERSION"
else
  RANGE="$VERSION"
fi

ENTRIES="$(git log "$RANGE" --pretty=format:'- %s' --no-merges)"
if [ -z "$ENTRIES" ]; then
  ENTRIES="- (no changes recorded)"
fi

# Heading omits the leading "v" (Keep a Changelog convention: [1.1.0], not
# [v1.1.0]) -- git commands above still use the real tag name.
DISPLAY_VERSION="${VERSION#v}"

# Insert the new section right before the first existing "## [" heading, so
# it always lands above whatever was there before regardless of how much
# introductory text precedes it.
FIRST_HEADING_LINE="$(grep -n '^## \[' "$CHANGELOG" | head -n1 | cut -d: -f1 || true)"
if [ -z "$FIRST_HEADING_LINE" ]; then
  # No existing version sections at all -- append to the end.
  FIRST_HEADING_LINE=$(($(wc -l < "$CHANGELOG") + 1))
fi

TMP="$(mktemp)"
{
  head -n "$((FIRST_HEADING_LINE - 1))" "$CHANGELOG"
  echo "## [$DISPLAY_VERSION] - $DATE"
  echo
  echo "$ENTRIES"
  echo
  tail -n "+${FIRST_HEADING_LINE}" "$CHANGELOG"
} > "$TMP"
mv "$TMP" "$CHANGELOG"

echo "Added $VERSION ($([ -n "$PREV_TAG" ] && echo "since $PREV_TAG" || echo "full history")) to $CHANGELOG"
