# tg-llm-memory-bot

A locally-run Telegram bot server for talking to LLMs, with persistent conversation memory.

Each authorized user can run multiple named **sessions**, each with its own message history and its own LLM provider/model. A session's provider and model can be switched at any time without losing its history, since history is stored as plain text, not tied to any provider SDK type. Memory is split into two tiers, keyed only by Telegram user ID:

- **Session memory**: a per-session, windowed message history stored in SQLite (last N messages; N is configurable). Summarizing what falls out of the window instead of dropping it is a planned follow-up, not yet implemented.
- **Global memory**: a cross-session, long-term memory shared across all of a user's sessions. A background worker per user summarizes conversation into concise **facts**, embeds each with a dedicated embedding model, and stores it as a vector in the `global_memory` SQLite table. On each chat turn, the user's message is embedded and the most similar facts (above a similarity threshold) are injected as a system message — so the model gets relevant long-term context without resending whole transcripts. See "Global memory" below for how it's triggered, configured, and compacted.

## Environment variables

Configure these either as real environment variables or by adding a `.env` file in the project root — `.env` is loaded on startup if present, but it's entirely optional (e.g. a built binary deployed standalone can just have its environment set directly instead).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `TG_BOT_API_TOKEN` | yes | — | Telegram bot token from [@BotFather](https://t.me/BotFather). |
| `OPENAI_API_TOKEN` | yes | — | OpenAI API key. Required at startup even if you only ever use Ollama, since a session can be switched to OpenAI via `/model` at any time. |
| `OLLAMA_BASE_URL` | no | `http://localhost:11434` | Base URL of a running Ollama server. |
| `OLLAMA_KEEP_ALIVE` | no | `-1s` | Sent as Ollama's `keep_alive` on every request — how long the model stays loaded in memory/VRAM after a request. Must be a Go duration string with a unit (e.g. `5m`, `1h`) — a bare `-1` fails with "missing unit in duration" (Ollama parses it via Go's `time.ParseDuration`; only a raw JSON number, which this client can't send, accepts a unitless value). A negative duration like `-1s` keeps it loaded indefinitely (no reload latency on the next message, at the cost of holding VRAM even when idle); Ollama's own default if you unset this is `5m`. |
| `SESSION_HISTORY_LIMIT` | no | `20` | Max number of past messages sent as context per session (see "Session memory" above). |
| `DB_PATH` | no | `bot.db` | Path to the SQLite database file. |
| `LLM_REQUEST_TIMEOUT` | no | `10m` | Hard bound on a single generation call, end to end. A Go duration string (e.g. `5m`, `90s`). |
| `LLM_STALL_TIMEOUT` | no | `90s` | How long the live-updating placeholder will wait with zero new chunks arriving before concluding the connection died and cancelling generation, rather than leaving the chat frozen indefinitely. A Go duration string. |
| `EMBEDDING_PROVIDER` | no | `ollama` | Provider for the embedding model (`ollama` or `openai`). |
| `EMBEDDING_MODEL` | no | `embeddinggemma` | Embedding model used for global memory. **Fixed per database** — see "Global memory" below. |
| `GLOBAL_MEMORY_MESSAGE_THRESHOLD` | no | `20` | Summarize a session into global memory once this many new (un-summarized) messages accumulate. |
| `GLOBAL_MEMORY_MIN_SIMILARITY` | no | `0.4` | Cosine-similarity floor a fact must clear to be injected into a chat. The real relevance filter; token cost scales with how many facts actually match. Model-dependent — tune by watching real retrievals against your embedding model. |
| `GLOBAL_MEMORY_TOP_K` | no | `25` | Safety ceiling on facts injected per turn (only bounds the rare case where many clear the threshold at once). |
| `GLOBAL_MEMORY_MAX_ROWS` | no | `10000` | Hard cap on a user's stored facts; the `/compact` target is half this. Reaching it pauses (never drops) new summarization until `/compact` runs. |
| `LOG_FILES` | no | `1` | Set to `0` to disable file logging entirely (terminal only). Same as `-no-log-files`. |
| `LOG_DIR` | no | `.` | Directory for the active `bot.log`/`bot.err.log` files; a `logs/` subfolder is created under it for rotated backups. Same as `-log-dir`. |
| `LOG_LEVEL` | no | `info` | `debug` additionally logs full prompts, tool arguments, and chunk-level traces — see "Logging" below. Same as `-log-level`. |
| `LOG_MAX_MB` | no | `25` | Rotate a log file once it reaches this size, in megabytes. Same as `-log-max-mb`. |
| `SEARXNG_BASE_URL` | no | — | Base URL of a [SearXNG](https://docs.searxng.org/) instance, enabling the `web_search` tool for tool-capable models. Unset means that tool simply isn't offered; `fetch_url` and `read_file` are unaffected either way. **The instance must have JSON output enabled** (`search: formats: [html, json]` in its `settings.yml`) — it's off by default, and the tool reports a clear error naming this fix if it gets a 403. |
| `ATTACHMENTS_DIR` | no | `attachments` | Directory where uploaded files' bytes are stored on disk (under `<dir>/<user_id>/`) for the `read_file` tool. Only metadata (name, MIME type, size, path) lives in SQLite. |

Additionally, edit `allowedUserIDs` in [auth/auth.go](auth/auth.go) to add the Telegram user IDs allowed to use the bot — this is hardcoded rather than configured, since the bot is meant for a fixed, known set of users. Everyone else is silently ignored.

## Logging

By default the bot writes two rotating log files next to the binary — `bot.log` (everything at info level and below: startup, session/model switches, global-memory saves, and at `LOG_LEVEL=debug`, full prompts sent to the model, streamed replies, and memory-saving detail) and `bot.err.log` (every warning and error, including everything the stdlib `log` calls throughout the codebase already produce, and every Telegram API failure) — plus a `logs/` subfolder holding rotated copies once a file passes `LOG_MAX_MB` (`bot-<timestamp>.log`, `bot.err-<timestamp>.log`; the last 5 of each are kept). With file logging on, output goes to the files **only** — nothing is echoed to the terminal, so a long-running bot doesn't fill up whatever console it's started from. Run with `-no-log-files` if you want terminal output instead (see below).

Each of the four `LOG_*` env vars above has an equivalent CLI flag — `-no-log-files`, `-log-dir`, `-log-level`, `-log-max-mb` — which takes precedence if passed:

```bash
go run . -log-level=debug           # verbose: full dialogue and tool traces in bot.log
go run . -no-log-files              # terminal only, no files written
go run . -log-dir=/var/log/bot      # active files + logs/ subfolder under a different directory
```

Message **content** (the actual text of prompts and replies) is only written to `bot.log` at `LOG_LEVEL=debug` — at the default `info` level, these files record what happened (turns, tool calls, memory saves) but not the conversation text itself. Either way, `bot.log`/`bot.err.log`/`logs/` are gitignored and contain data you may not want to share — don't commit them.

## Building

The SQLite driver (`modernc.org/sqlite`) is pure Go, so cross-compiling needs no C toolchain — just set `GOOS`/`GOARCH`.

**Windows** (PowerShell, native build):
```powershell
go build -o tg-llm-memory-bot.exe .
```

**macOS, Apple Silicon** (M1 and later) — from Windows or macOS:
```powershell
$env:GOOS='darwin'; $env:GOARCH='arm64'; $env:CGO_ENABLED='0'; go build -o tg-llm-memory-bot .
```
```bash
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -o tg-llm-memory-bot .
```

**macOS, Intel**:
```powershell
$env:GOOS='darwin'; $env:GOARCH='amd64'; $env:CGO_ENABLED='0'; go build -o tg-llm-memory-bot .
```
```bash
GOOS=darwin GOARCH=amd64 CGO_ENABLED=0 go build -o tg-llm-memory-bot .
```

**Linux** (amd64):
```powershell
$env:GOOS='linux'; $env:GOARCH='amd64'; $env:CGO_ENABLED='0'; go build -o tg-llm-memory-bot .
```
```bash
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o tg-llm-memory-bot .
```

Each produces a single self-contained binary for that platform — copy it over and run it directly, no Go install needed on the target machine. `.env` and `allowedUserIDs` (see above) still apply wherever it runs.

Note: `go build ./...` (used for verifying the whole module compiles, e.g. in CI) matches multiple packages and therefore discards its output rather than writing a binary — use `go build .` (targeting just the root `main` package) as shown above to actually get an executable.

### Automated releases

Pushing a version tag builds the binaries and publishes them as a GitHub Release automatically, via [.github/workflows/release.yml](.github/workflows/release.yml):

```bash
git tag v1.0.0
git push origin v1.0.0
```

The workflow runs the test suite, cross-compiles for Windows (amd64) and macOS (Apple Silicon + Intel) on a single Linux runner (possible because the build is pure-Go, `CGO_ENABLED=0`), and attaches the binaries plus a `SHA256SUMS.txt` to the release. To add more targets (e.g. Linux), extend the `for target in ...` list in the workflow. It also updates [CHANGELOG.md](CHANGELOG.md) automatically: after a successful release, it lists every commit since the previous tag via [scripts/update-changelog.sh](scripts/update-changelog.sh), inserts that as a new version section, and commits it to `master` — nothing to do by hand beyond pushing the tag.

### macOS Gatekeeper

A binary downloaded from a GitHub Release (or AirDrop, Messages, email — anything that isn't a plain local-network/USB copy) gets a `com.apple.quarantine` attribute from the browser, and that's what makes Gatekeeper block or warn on first launch — not the binary being unsigned. There's no free way to make a downloaded binary fully Gatekeeper-trusted on *another* Mac the way commercial software is: that requires code-signing with an Apple Developer ID and notarizing every build, which needs a paid ($99/year) Apple Developer Program membership. Ad-hoc signing (free, and something Go's toolchain already applies automatically to Apple Silicon builds, since arm64 macOS requires every executable to carry at least some signature to run at all) only satisfies Gatekeeper on the machine that built it — it doesn't transfer trust to a different Mac.

The free fix for the actual problem (the quarantine flag) is to remove it after downloading:

```bash
xattr -d com.apple.quarantine ./tg-llm-memory-bot_darwin_arm64   # or _amd64 on an Intel Mac
```

or right-click the binary → Open the first time, which does the same thing without Terminal. Either only needs doing once per downloaded file. [scripts/allow-macos.sh](scripts/allow-macos.sh) is attached to every release alongside the binaries — download it into the same folder and run `./allow-macos.sh` once; it finds whichever `tg-llm-memory-bot_darwin_*` binary is next to it.

## Stack

- **Go**, [go-telegram/bot](https://github.com/go-telegram/bot) for the Telegram Bot API.
- **[langchaingo](https://github.com/tmc/langchaingo)** for LLM access — OpenAI and local Ollama models behind a single provider-agnostic interface (`llm.Provider.Generate`).
- **SQLite** via `modernc.org/sqlite` (pure Go, no CGO) for all persistence — sessions, message history, and (eventually) global memory.

## Project layout

- `llm/` — provider-agnostic `Message`/`Provider` types; `openai.go` (hardcoded model whitelist) and `ollama.go` (models listed live from the local server's `/api/tags`, i.e. whatever you've actually pulled). HTTP clients have a bounded connect timeout but no overall request timeout, since a legitimate generation can run for minutes — see `LLM_REQUEST_TIMEOUT`/`LLM_STALL_TIMEOUT` above for how that's bounded instead. `ollama_chat.go` is a native `/api/chat` client used only for tool-calling turns (langchaingo's Ollama client has no tool support); `capabilities.go` detects tool/vision support per provider/model.
- `store/` — SQLite schema and repositories for sessions, messages, and uploaded-file metadata (`attachment.go`).
- `session/` — `Manager` ties storage and an LLM provider together per request; also serializes replies per user, enforces `LLM_REQUEST_TIMEOUT`, and (`toolloop.go`) drives a tool-capable model through tool-call rounds.
- `tools/` — the `web_search`/`fetch_url`/`read_file` tools described in "Tools" below, plus the SSRF guard (`ssrf.go`) and a format-dispatching document-text extractor (`tools/extract/`, covering plain text, `.docx`/`.pptx`/`.xlsx` natively and `.pdf`/`.xls`/`.ppt` via three small dependencies).
- `telegram/` — everything that talks to the Telegram Bot API: splitting a reply that exceeds Telegram's 4096-character limit (`Split`), sending/editing with retry-on-429 and no silently-discarded errors (`Sender`), and the live-updating placeholder shown while a reply streams in (`Stream`).
- `logging/` — the rotating `bot.log`/`bot.err.log` files described in "Logging" below (`RotatingFile`, `Setup`).
- `auth/` — hardcoded Telegram user ID allow-list, enforced as bot middleware.
- `main.go` — Telegram wiring: commands and inline-keyboard handlers, built on top of `telegram.Sender`, plus handling file uploads for `read_file`.

## Running it

1. Have [Ollama](https://ollama.com) running locally if you want to use it (the default provider for new sessions, since it's free) — pull at least one model, e.g. `ollama pull llama3.2`.
2. Set up `.env` and `allowedUserIDs` as described in "Environment variables" above.
3. `go run .`, or build a binary as described in "Building" and run that.

## Bot commands

- `/start` — Telegram's default first command, sent automatically the first time a user opens the bot (or typed manually any time after). Greets the user and shows the same provider-then-model picker as `/model`.
- `/new [title]` — start a new session (becomes the active one). Without a title, it's named with the current timestamp.
- `/sessions` — list your sessions as buttons (`*` marks the active one); tap one to switch to it.
- `/model` — pick a provider then a model via inline buttons; applies to the active session only.
- `/summarymodel` — pick the LLM used to summarize conversation into global memory (per user, shared across sessions).
- `/save` — summarize the active session's recent messages into global memory right now, without waiting for the message threshold.
- `/compact` — consolidate global memory when it has grown large (see below). Warns and asks for confirmation first.

Anything else is treated as a message to the active session's model. Text starting with `/` that doesn't match a command above is rejected rather than sent to the model.

While a reply is generating, the bot posts a placeholder message that shows the streamed text-so-far (with a trailing cursor), updated roughly once a second, then replaces it with the final reply — so long generations don't look unresponsive. Edits are batched on a timer rather than sent per-token, since Telegram throttles rapid edits to the same message. A reply longer than Telegram's 4096-character limit is split across multiple messages rather than failing silently; if the connection to the model dies mid-generation, `LLM_STALL_TIMEOUT` (default 90s of no new output) cancels it and reports a clear error instead of leaving the chat frozen.

## Tools

Any model whose provider/model combination reports tool-calling support is offered three tools, transparently — nothing to enable beyond `SEARXNG_BASE_URL` for the first one:

- **`web_search`** — searches the web via a [SearXNG](https://docs.searxng.org/) instance (see `SEARXNG_BASE_URL` above). Only registered when that env var is set.
- **`fetch_url`** — fetches a page by URL and returns its readable text. Guarded against SSRF: it refuses non-`http(s)` schemes and any URL that resolves to a loopback, private, link-local, or cloud-metadata address, and re-checks every redirect hop against the same rule (so a public-looking URL can't 302 into an internal one).
- **`read_file`** — reads a file the user uploaded earlier in the same session (send it to the bot as a Telegram document; it's stored and the bot confirms with a file id). Attach a caption asking a question and the bot answers immediately in that same turn, already aware of the file, instead of needing a separate follow-up message. Supported formats: plain text and source code, Markdown, CSV/JSON/YAML/XML, `.docx`, `.pptx` (with an optional `slides` range like `"1-10"` and speaker notes included), `.xlsx` (with an optional `sheet` name; large sheets are capped at 200 rows per sheet, with a note on how many more there are), `.pdf` (text layer only — no OCR, so a scanned/image PDF reports that explicitly), and legacy `.xls`/`.ppt` (best-effort; `.ppt` in particular has no maintained pure-Go parser, so re-saving as `.pptx` is more reliable if it's available to you). A file is only ever readable by the user and session it was uploaded in.

**Capability detection.** For OpenAI, tool/vision support is a hardcoded whitelist next to the model list (same reasoning as the model whitelist itself — there's no cheap way to ask the API). For Ollama, it's a live `POST /api/show` query per model, cached for the process's lifetime. A model without tool support just chats normally, exactly as before this feature existed — offering tools never breaks a plain conversation.

**How it behaves in chat.** While a tool is running, the live placeholder shows a short status line (e.g. "🔎 Searching: golang generics", "📄 Reading file") instead of the streamed reply text. Tool calls and their results are never written to session history or global memory — only the model's own final answer is — so `/summarymodel`'s fact extraction never sees raw search results or file dumps. A model is allowed up to 5 rounds of tool calls per reply; hitting that cap forces one final answer with no tools offered, so a reply is never lost to a runaway tool-calling loop.

### Running a local SearXNG instance

`web_search` needs a [SearXNG](https://docs.searxng.org/) instance to query. **Its JSON output format is disabled by default** — without enabling it, `web_search` gets a 403 and reports a clear error naming this fix. Either way you run it, point `SEARXNG_BASE_URL` in `.env` at it once it's up, e.g. `SEARXNG_BASE_URL=http://localhost:8080`.

**With Docker** (simplest — this is the exact sequence used to verify `web_search` while building this feature):

```bash
docker run -d --name searxng -p 8080:8080 searxng/searxng:latest
docker exec searxng sh -c 'printf "\nsearch:\n  formats:\n    - html\n    - json\n" >> /etc/searxng/settings.yml'
docker restart searxng
```

The first line starts SearXNG with its own generated default config; the second appends the JSON-format setting directly inside the container rather than bind-mounting a custom `settings.yml` over it — bind-mounting a single file this way is worth avoiding on Docker Desktop for Mac, where it can mount as an empty directory instead of the file itself. Confirm it's working before pointing the bot at it:

```bash
curl "http://localhost:8080/search?q=golang&format=json"
```

Stop it later with `docker rm -f searxng`.

**Without Docker** (native install, for a machine that doesn't have Docker): SearXNG is a Python/Flask app with an official `make run` dev target that handles the virtualenv and dependencies for you:

```bash
git clone https://github.com/searxng/searxng.git
cd searxng
make run
```

This starts SearXNG's own dev server at `http://127.0.0.1:8888` (note the different default port from the Docker image's 8080 — adjust `SEARXNG_BASE_URL` accordingly). To enable JSON output here, add the same block to the repo's own `searx/settings.yml` before starting it:

```yaml
search:
  formats:
    - html
    - json
```

`make run` needs Python 3 and `make` on `PATH`; it sets up everything else (a `.venv`, dependencies) on first run. This path is intended for local development, not a hardened production deployment — SearXNG's own docs cover a proper systemd/nginx install (`utils/searxng.sh`) if you want this running persistently rather than just for testing this bot.

## Global memory

Global memory is populated asynchronously by one background worker per allowed user. A worker summarizes a session's un-summarized messages into facts, embeds them, and stores them — triggered when a session accumulates `GLOBAL_MEMORY_MESSAGE_THRESHOLD` new messages, when you switch away from a session (its unsaved tail is flushed), or when you run `/save`. Progress is checkpointed per session in SQLite, so a crash or a transient LLM/embedding error never loses messages: the failed range is simply retried (against however many messages exist by then) on the next attempt.

**Embedding model is fixed per database.** Cosine similarity is only meaningful when every stored vector came from the same embedding model, so the DB records which `EMBEDDING_PROVIDER`/`EMBEDDING_MODEL` it was built with. If you start the bot with a different embedding model than the DB was built with, startup fails with a fatal error — revert the env vars, or point `DB_PATH` at a fresh database for the new model. If the embedding endpoint is simply unreachable at startup, global memory is disabled for that run (a warning, not fatal) and normal chatting continues.

**Compaction.** Facts accumulate additively, so over time duplicates and stale/contradictory facts build up. `/compact` consolidates all of a user's facts down to about `GLOBAL_MEMORY_MAX_ROWS / 2` in one LLM pass. It's manual and never automatic: it can be slow and it blocks that user's chatting until it finishes, so it warns and asks for confirmation first. Reaching `GLOBAL_MEMORY_MAX_ROWS` pauses (never drops) new summarization until you compact, and you're sent a heads-up notification when memory crosses 90% of the cap.
