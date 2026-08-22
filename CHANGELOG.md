# Changelog

All notable changes to this project are documented here, newest first.

Version entries below `[1.0.0]` are generated automatically: pushing a version tag (e.g. `v1.1.0`) runs the release workflow ([.github/workflows/release.yml](.github/workflows/release.yml)), which lists every commit since the previous tag via [scripts/update-changelog.sh](scripts/update-changelog.sh), inserts it here as a new section, and commits the result back to `master`. The `[1.0.0]` entry below predates that automation and was written by hand.

## [1.1.0] - 2026-08-22

- Initial message logging fix
- Version bump in CHANGELOG on tag release
- Default models switched to qwen3.8
- Logging fix
- File caption text reading fix + release preparations
- Long-typing fail bug fix + documents processing and web search tooling added

## [1.0.0] - 2026-07-26

Initial GA release.

- Per-user sessions with independent message history, each switchable between OpenAI and local Ollama models without losing history.
- Global (cross-session) memory: a background worker summarizes conversation into embedded facts and injects the most relevant ones into future turns.
- Manual global-memory compaction (`/compact`) once a user's fact store grows large.
- Live-streamed replies with a "thinking" placeholder, smoothed for a more interactive feel.
- Ollama `keep_alive` tuning to avoid model reload latency between messages.
