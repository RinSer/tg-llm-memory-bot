package main

import (
	"context"
	_ "embed"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime/debug"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/auth"
	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/logging"
	"github.com/RinSer/tg-llm-memory-bot/memory"
	"github.com/RinSer/tg-llm-memory-bot/session"
	"github.com/RinSer/tg-llm-memory-bot/store"
	"github.com/RinSer/tg-llm-memory-bot/telegram"
	"github.com/RinSer/tg-llm-memory-bot/tools"
	"github.com/go-telegram/bot"
	"github.com/go-telegram/bot/models"
	"github.com/joho/godotenv"
)

// botCommands is registered with Telegram via SetMyCommands so clients show
// them, with descriptions, in the bot's native commands menu.
var botCommands = []models.BotCommand{
	{Command: "start", Description: "Welcome message and pick a model"},
	{Command: "new", Description: "Start a new session"},
	{Command: "sessions", Description: "List your sessions and pick one to switch to"},
	{Command: "model", Description: "Choose a provider and model for the active session"},
	{Command: "summarymodel", Description: "Choose the LLM used to summarize into global memory"},
	{Command: "save", Description: "Save recent messages to global (long-term) memory now"},
	{Command: "compact", Description: "Consolidate global memory when it grows large"},
}

// banner greets on startup. Our mascot, MElephant (memory + elephant),
// lives in banner.txt -- kept in a file and embedded rather than a string
// literal because the art contains both backticks and backslashes, which a
// Go raw-string literal can't hold.
//
//go:embed banner.txt
var banner string

const (
	tgApiTokenVar      = "TG_BOT_API_TOKEN"
	openaiApiTokenVar  = "OPENAI_API_TOKEN"
	ollamaBaseURLVar   = "OLLAMA_BASE_URL"
	ollamaKeepAliveVar = "OLLAMA_KEEP_ALIVE"
	ollamaFlashAttnVar = "OLLAMA_FLASH_ATTENTION"
	historyLimitVar    = "SESSION_HISTORY_LIMIT"
	dbPathVar          = "DB_PATH"

	// llmRequestTimeoutVar bounds a single generation call end-to-end.
	// llmStallTimeoutVar bounds how long the live Telegram preview will
	// wait with zero chunks arriving before concluding the connection died
	// and cancelling generation -- the fix for replies that used to freeze
	// silently mid-stream with no way to tell a slow model from a dead one.
	llmRequestTimeoutVar = "LLM_REQUEST_TIMEOUT"
	llmStallTimeoutVar   = "LLM_STALL_TIMEOUT"

	embeddingProviderVar = "EMBEDDING_PROVIDER"
	embeddingModelVar    = "EMBEDDING_MODEL"
	memThresholdVar      = "GLOBAL_MEMORY_MESSAGE_THRESHOLD"
	memMinSimilarityVar  = "GLOBAL_MEMORY_MIN_SIMILARITY"
	memTopKVar           = "GLOBAL_MEMORY_TOP_K"
	memMaxRowsVar        = "GLOBAL_MEMORY_MAX_ROWS"

	// Logging env vars -- each has a matching CLI flag (see setupLogging);
	// a flag, if passed, wins over its env var, which wins over the
	// default below.
	logFilesVar = "LOG_FILES"
	logDirVar   = "LOG_DIR"
	logLevelVar = "LOG_LEVEL"
	logMaxMBVar = "LOG_MAX_MB"

	defaultLogDir   = "."
	defaultLogLevel = "info"
	defaultLogMaxMB = 25

	defaultHistoryLimit = 20
	defaultDBPath       = "bot.db"

	defaultLLMRequestTimeout = 10 * time.Minute
	defaultLLMStallTimeout   = 90 * time.Second

	// maxSessionButtons caps the /sessions inline keyboard -- Telegram
	// rejects an oversized one, and ListSessions already returns
	// newest-first, so this shows the most recently used sessions.
	maxSessionButtons = 50

	// maxDisplayedErrorRunes caps a raw provider error string shown to the
	// user, so a giant error body can't itself be an oversized message.
	maxDisplayedErrorRunes = 500

	// searxngBaseURLVar backs the web_search tool; unset means that tool
	// simply isn't offered (fetch_url and read_file are unaffected).
	searxngBaseURLVar = "SEARXNG_BASE_URL"

	// attachmentsDirVar is where uploaded files' bytes are stored on disk
	// -- not in SQLite, which would bloat bot.db behind its single-writer
	// connection (see store's attachments table, which only holds
	// metadata and this path).
	attachmentsDirVar     = "ATTACHMENTS_DIR"
	defaultAttachmentsDir = "attachments"

	// maxAttachmentBytes matches the Telegram Bot API's own download
	// ceiling for bot-uploaded files -- there is no point accepting more
	// than Telegram itself will ever hand us.
	maxAttachmentBytes = 20 << 20

	defaultEmbeddingProvider = llm.ProviderOllama
	defaultEmbeddingModel    = "embeddinggemma"
	defaultMemThreshold      = 20
	defaultMemMinSimilarity  = 0.4
	defaultMemTopK           = 25
	defaultMemMaxRows        = 10000

	// Summarization defaults to the same free local model as chat.
	defaultSummarizationProvider = llm.ProviderOllama
	defaultSummarizationModel    = "qwen3.8:27b-mlx"

	// Ollama costs nothing to run locally, so it's the default for new
	// sessions; /model lets a session switch to OpenAI (or another Ollama
	// model) at any time.
	defaultProvider = llm.ProviderOllama
	defaultModel    = "qwen3.8:27b-mlx"

	// A negative duration keeps the model loaded in memory/VRAM
	// indefinitely instead of Ollama's own default (unload after 5m
	// idle), trading idle VRAM usage for no reload latency on the next
	// message. It must have a unit suffix: langchaingo's KeepAlive field
	// is a plain string, always sent as a quoted JSON string, and Ollama
	// parses that via Go's time.ParseDuration -- a bare "-1" fails with
	// "missing unit in duration", unlike a raw JSON number -1.
	defaultOllamaKeepAlive = "-1s"

	ollamaDownloadURL = "https://ollama.com/download/windows"
)

func main() {
	fmt.Print(banner)

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()

	logger, logCloser, err := setupLogging()
	if err != nil {
		log.Fatal(err)
	}
	defer logCloser.Close()

	// .env is optional: a built binary running standalone may have its
	// config set directly in the environment instead. Missing required
	// vars are still caught below by mustEnv, with a clear error naming
	// the var.
	if err := godotenv.Load(); err != nil && !os.IsNotExist(err) {
		log.Printf("Warning: error loading .env file: %v", err)
	}

	checkOllamaInstalled()
	checkFlashAttention()

	tgApiToken := mustEnv(tgApiTokenVar)
	openaiApiToken := mustEnv(openaiApiTokenVar)

	dbPath := getEnv(dbPathVar, defaultDBPath)
	db, err := store.Open(dbPath)
	if err != nil {
		log.Fatal(err)
	}
	defer db.Close()

	ollamaBaseURL := os.Getenv(ollamaBaseURLVar)
	ollamaKeepAlive := getEnv(ollamaKeepAliveVar, defaultOllamaKeepAlive)
	historyLimit := getEnvInt(historyLimitVar, defaultHistoryLimit)
	memThreshold := getEnvInt(memThresholdVar, defaultMemThreshold)
	embeddingProvider := llm.ProviderName(getEnv(embeddingProviderVar, string(defaultEmbeddingProvider)))
	embeddingModel := getEnv(embeddingModelVar, defaultEmbeddingModel)
	requestTimeout := getEnvDuration(llmRequestTimeoutVar, defaultLLMRequestTimeout)
	stallTimeout := getEnvDuration(llmStallTimeoutVar, defaultLLMStallTimeout)
	attachmentsDir := getEnv(attachmentsDirVar, defaultAttachmentsDir)

	// web_search is only offered when a SearXNG instance is configured;
	// fetch_url and read_file are unaffected either way.
	var searcher tools.Searcher
	if searxngBaseURL := os.Getenv(searxngBaseURLVar); searxngBaseURL != "" {
		searcher = tools.NewSearXNGSearcher(searxngBaseURL)
	}

	// sender is the single place every outbound Telegram write goes
	// through (splitting oversized replies, retrying on rate limits,
	// logging every failure instead of discarding it). Its bot handle,
	// like notifier's below, is filled in once the bot exists, before
	// anything can actually invoke it.
	sender := telegram.NewSender(nil, logger)

	// Notifier for the "global memory nearly full" warning. Its bot handle
	// is filled in once the bot exists (below), before any worker starts.
	notifier := &botNotifier{ctx: ctx, sender: sender}

	mem, err := memory.New(memory.Config{
		Store: db,
		Embedding: llm.Config{
			Name:      embeddingProvider,
			Model:     embeddingModel,
			APIToken:  openaiApiToken,
			BaseURL:   ollamaBaseURL,
			KeepAlive: ollamaKeepAlive,
		},
		MessageThreshold:             memThreshold,
		TopK:                         getEnvInt(memTopKVar, defaultMemTopK),
		MinSimilarity:                float32(getEnvFloat(memMinSimilarityVar, defaultMemMinSimilarity)),
		MaxRows:                      getEnvInt(memMaxRowsVar, defaultMemMaxRows),
		DefaultSummarizationProvider: defaultSummarizationProvider,
		DefaultSummarizationModel:    defaultSummarizationModel,
		OpenAIAPIToken:               openaiApiToken,
		OllamaBaseURL:                ollamaBaseURL,
		OllamaKeepAlive:              ollamaKeepAlive,
		Notifier:                     notifier,
		Logger:                       logger,
	})
	if err != nil {
		log.Fatal(err)
	}

	// Req #10: the DB is bound to one embedding model. A mismatch is fatal.
	if err := mem.CheckEmbeddingModel(); err != nil {
		log.Fatal(err)
	}
	// Reachability is only a warning: memory degrades to a no-op this run.
	if err := mem.CheckAccessible(ctx); err != nil {
		log.Printf("Warning: embedding model not reachable, global memory disabled this run: %v", err)
	}

	manager := session.NewManager(db, session.Config{
		HistoryLimit:      historyLimit,
		DefaultProvider:   defaultProvider,
		DefaultModel:      defaultModel,
		OpenAIAPIToken:    openaiApiToken,
		OllamaBaseURL:     ollamaBaseURL,
		OllamaKeepAlive:   ollamaKeepAlive,
		GlobalMemory:      mem,
		EmbeddingProvider: embeddingProvider,
		EmbeddingModel:    embeddingModel,
		RequestTimeout:    requestTimeout,
		Logger:            logger,
		Searcher:          searcher,
	})

	allowList := auth.NewAllowList()

	chat := &chatHandler{manager: manager, sender: sender, stallTimeout: stallTimeout, attachmentsDir: attachmentsDir}

	opts := []bot.Option{
		// recoverMiddleware is outermost: it must see a panic raised by
		// anything downstream, including the allow-list check itself.
		bot.WithMiddlewares(recoverMiddleware(sender), allowList.Middleware),
		bot.WithDefaultHandler(chat.Handle),
	}

	b, err := bot.New(tgApiToken, opts...)
	if err != nil {
		log.Fatal(err)
	}
	sender.Bot = b

	if _, err := b.SetMyCommands(ctx, &bot.SetMyCommandsParams{Commands: botCommands}); err != nil {
		log.Printf("Warning: failed to register bot commands menu: %v", err)
	}

	b.RegisterHandler(bot.HandlerTypeMessageText, "start", bot.MatchTypeCommand, pickerStartHandler(modelPickerCfg, "Well hello there! Please chose the LLM model:", sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "new", bot.MatchTypeCommand, newSessionHandler(manager, sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "sessions", bot.MatchTypeCommand, listSessionsHandler(manager, sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "model", bot.MatchTypeCommand, pickerStartHandler(modelPickerCfg, "Choose a provider:", sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "summarymodel", bot.MatchTypeCommand, pickerStartHandler(summaryPickerCfg, "Choose a provider:", sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "save", bot.MatchTypeCommand, saveHandler(manager, sender))
	b.RegisterHandler(bot.HandlerTypeMessageText, "compact", bot.MatchTypeCommand, compactHandler(manager, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "provider:", bot.MatchTypePrefix, pickerProviderHandler(manager, modelPickerCfg, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "model:", bot.MatchTypePrefix, pickerModelHandler(manager, modelPickerCfg, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "sumprovider:", bot.MatchTypePrefix, pickerProviderHandler(manager, summaryPickerCfg, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "summodel:", bot.MatchTypePrefix, pickerModelHandler(manager, summaryPickerCfg, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "switch:", bot.MatchTypePrefix, switchSessionChosenHandler(manager, sender))
	b.RegisterHandler(bot.HandlerTypeCallbackQueryData, "compact:", bot.MatchTypePrefix, compactChosenHandler(manager, sender))

	// Start per-user summarization workers now that the notifier has its
	// bot handle.
	mem.Start(ctx, auth.AllowedUserIDs())

	startupMsg := fmt.Sprintf("Bot is listening for requests (db: %s, session history limit: %d messages, global memory threshold: %d messages). Press Ctrl+C to stop.",
		dbPath, historyLimit, memThreshold)
	// Deliberately not log.Printf: that goes through the stdlib log
	// package, which Setup redirects entirely to the error sink, so an
	// ordinary "we started fine" confirmation would land in bot.err.log as
	// if it were a failure. This is genuinely info-level and, unlike the
	// rest of this package's logging, always worth a line on the console
	// too -- the human-facing confirmation the bot actually came up --
	// regardless of whether file logging replaced console output for
	// everything else.
	fmt.Println(startupMsg)
	logger.Info(startupMsg)
	b.Start(ctx)
}

// setupLogging parses the logging flags/env vars and wires up
// logging.Setup. A flag wins if passed; otherwise its env var; otherwise
// the default. This runs before .env is loaded and before any other
// startup check, so warnings from those (and everything else that follows)
// land in the log files too -- see logging.Setup's own doc comment for why
// this hands back an explicit *slog.Logger rather than installing one as
// slog's package-wide default.
func setupLogging() (*slog.Logger, io.Closer, error) {
	noLogFilesDefault := getEnv(logFilesVar, "1") == "0"
	logDirDefault := getEnv(logDirVar, defaultLogDir)
	logLevelDefault := getEnv(logLevelVar, defaultLogLevel)
	logMaxMBDefault := getEnvInt(logMaxMBVar, defaultLogMaxMB)

	noLogFiles := flag.Bool("no-log-files", noLogFilesDefault,
		"Disable file logging entirely (terminal only)")
	logDir := flag.String("log-dir", logDirDefault,
		"Directory for the active bot.log/bot.err.log files (a logs/ subfolder under it holds rotated backups)")
	logLevel := flag.String("log-level", logLevelDefault,
		"Log level: info or debug (debug also logs full prompts, tool arguments, and chunk-level traces)")
	logMaxMB := flag.Int("log-max-mb", logMaxMBDefault,
		"Rotate a log file once it reaches this size, in megabytes")
	flag.Parse()

	level := slog.LevelInfo
	if strings.EqualFold(*logLevel, "debug") {
		level = slog.LevelDebug
	}

	return logging.Setup(logging.Config{
		Enabled:    !*noLogFiles,
		Dir:        *logDir,
		Level:      level,
		MaxBytes:   int64(*logMaxMB) << 20,
		MaxBackups: logging.DefaultMaxBackups,
	}, os.Stdout, os.Stderr)
}

// checkOllamaInstalled warns (but doesn't block startup) if the ollama CLI
// isn't on PATH, since it's still possible to run with OpenAI only.
func checkOllamaInstalled() {
	if _, err := exec.LookPath("ollama"); err != nil {
		log.Printf("Warning: ollama does not appear to be installed. Install it from %s to use local models.", ollamaDownloadURL)
	}
}

// checkFlashAttention warns if OLLAMA_FLASH_ATTENTION isn't set to "1" in
// this process's own environment. It's only a hint: flash attention is a
// setting of the Ollama *server* process, picked up from its environment
// only at startup -- this bot has no way to set or verify it there. The
// check is meaningful when the bot and `ollama serve` share the same
// environment (the common local setup), and a no-op warning otherwise.
func checkFlashAttention() {
	if os.Getenv(ollamaFlashAttnVar) != "1" {
		log.Printf("Warning: %s is not set to \"1\" in this process's environment. "+
			"If you want faster Ollama inference, set it (persistently, at the OS level) and restart the Ollama server -- "+
			"this bot cannot set it for you since it doesn't control the Ollama server process.", ollamaFlashAttnVar)
	}
}

// recoverMiddleware is the outermost middleware: process_update.go runs
// every handler as a bare `go r(ctx, b, upd)` with no recover of its own,
// so an unhandled panic anywhere downstream (including the allow-list
// check) would otherwise kill the whole process. This catches it, logs the
// stack, and lets the bot keep serving everyone else.
func recoverMiddleware(sender *telegram.Sender) bot.Middleware {
	return func(next bot.HandlerFunc) bot.HandlerFunc {
		return func(ctx context.Context, b *bot.Bot, update *models.Update) {
			defer func() {
				if r := recover(); r != nil {
					log.Printf("panic in handler: %v\n%s", r, debug.Stack())
					if update.Message != nil {
						sender.Send(ctx, update.Message.Chat.ID,
							"Something went wrong handling that. Please try again.", nil)
					}
				}
			}()
			next(ctx, b, update)
		}
	}
}

// chatHandler is the default handler: anything that isn't a recognized
// command is treated as a message to the active session's model, except a
// Document upload, which is registered as an attachment instead (see
// handleAttachment).
type chatHandler struct {
	manager        *session.Manager
	sender         *telegram.Sender
	stallTimeout   time.Duration
	attachmentsDir string
}

func (h *chatHandler) Handle(ctx context.Context, b *bot.Bot, update *models.Update) {
	// Guards against stray updates (e.g. a callback query that matched
	// no registered handler) that carry no Message to read from.
	if update.Message == nil {
		return
	}

	if update.Message.Document != nil {
		h.handleAttachment(ctx, b, update)
		return
	}

	text := update.Message.Text
	// Anything that looks like a command -- known, mistyped, or sent
	// with a "@BotName" suffix the router's entity matcher doesn't
	// strip -- should never be forwarded to the model as chat input.
	if strings.HasPrefix(text, "/") {
		send(ctx, h.sender, update, "Unknown command. Tap the menu button next to the message box to see available commands.")
		return
	}

	h.chatTurn(ctx, update, text)
}

// chatTurn runs one full model turn for text (the placeholder, streaming,
// tool loop, and final delivery) and is the single place both a plain
// message and a document's caption funnel through, so a question asked as
// a file's caption gets answered immediately rather than requiring a
// separate follow-up message.
func (h *chatHandler) chatTurn(ctx context.Context, update *models.Update, text string) {
	chatID := update.Message.Chat.ID
	ids, phErr := h.sender.Send(ctx, chatID, telegram.DefaultLoadingFrames[0], nil)
	if phErr != nil {
		log.Println(phErr)
	}
	havePlaceholder := phErr == nil && len(ids) > 0

	// genCtx bounds only the generation call: a stall watchdog cancels it
	// (see below) if the model stops producing chunks entirely, which is
	// exactly what used to hang forever on a dropped connection. It is
	// deliberately not used for the final send/edit, so that message is
	// never itself at risk of being cut off by the same cancellation.
	genCtx, cancelGen := context.WithCancel(ctx)
	defer cancelGen()

	var stalled atomic.Bool
	// Streaming (a non-nil onChunk) is used regardless of whether the
	// placeholder message itself was sent successfully -- matching the
	// prior behavior, and keeping the LLM request identical either way.
	onChunk := func(string) {}
	onStatus := func(string) {}
	var stream *telegram.Stream
	if havePlaceholder {
		stream = telegram.NewStream(h.sender, chatID, ids[0], telegram.StreamConfig{StallTimeout: h.stallTimeout})
		stream.Start(genCtx, func() {
			stalled.Store(true)
			cancelGen()
		})
		onChunk = stream.Append
		onStatus = stream.SetStatus
	}

	reply, err := h.manager.ReplyStreamWithStatus(genCtx, update.Message.From.ID, text, onChunk, onStatus)

	finalText := reply
	if err != nil {
		log.Println(err)
		var errNote string
		switch {
		case stalled.Load():
			errNote = fmt.Sprintf("The model stopped responding after %s of silence -- try again.", h.stallTimeout)
		case errors.Is(err, context.DeadlineExceeded):
			errNote = "The request took too long and was cancelled -- try again."
		default:
			errNote = "Error: " + truncateForDisplay(err.Error())
		}
		finalText = errNote
		// A failure partway through a long reply must not erase what the
		// model had already produced -- whatever was actually streamed to
		// the user stays, with the error appended after it, rather than
		// being discarded and replaced outright.
		if stream != nil {
			if generated := stream.GeneratedText(); generated != "" {
				finalText = generated + "\n\n⚠️ " + errNote
			}
		}
	} else if stream != nil {
		// Prefer everything that was actually streamed live over the
		// manager's own returned reply: in the ordinary case they're
		// identical, but a tool-capable model's intermediate rounds can
		// stream content (e.g. reasoning before it decides to call a
		// tool) that isn't part of the final answer text alone -- nothing
		// the user watched appear during generation should vanish here.
		if generated := stream.GeneratedText(); generated != "" {
			finalText = generated
		}
	}

	if stream != nil {
		// Finish joins the ticking goroutine before delivering finalText
		// -- without that join, a straggling preview edit could land
		// after it and clobber the completed reply, which was the root
		// cause of replies appearing to freeze mid-generation. It also
		// splits across multiple messages as needed instead of hiding
		// any part of a long reply behind truncation.
		if err := stream.Finish(ctx, finalText); err != nil {
			log.Println(err)
		}
		return
	}
	send(ctx, h.sender, update, finalText)
}

// handleAttachment downloads a Document upload, saves it under
// attachmentsDir, and registers it with the active session so the
// read_file tool can find it. If the upload has a caption, it's run
// through chatTurn immediately afterward -- the model already sees the
// file in its "Files available in this session" listing (built from
// storage, so the just-registered attachment is included) and can call
// read_file on it right away, rather than the user needing a separate
// follow-up message. An uncaptioned upload just gets a confirmation.
func (h *chatHandler) handleAttachment(ctx context.Context, b *bot.Bot, update *models.Update) {
	doc := update.Message.Document
	userID := update.Message.From.ID

	if doc.FileSize > maxAttachmentBytes {
		send(ctx, h.sender, update, fmt.Sprintf(
			"That file is too large (%.1f MB) -- Telegram bots can only download files up to %d MB.",
			float64(doc.FileSize)/(1<<20), maxAttachmentBytes>>20))
		return
	}

	file, err := b.GetFile(ctx, &bot.GetFileParams{FileID: doc.FileID})
	if err != nil {
		log.Println(err)
		send(ctx, h.sender, update, "Couldn't download that file -- try again.")
		return
	}

	fileName := doc.FileName
	if fileName == "" {
		fileName = "file"
	}
	localPath, sizeBytes, err := downloadToAttachmentsDir(ctx, h.attachmentsDir, userID, b.FileDownloadLink(file), fileName)
	if err != nil {
		log.Println(err)
		send(ctx, h.sender, update, "Couldn't save that file -- try again.")
		return
	}

	attachment, err := h.manager.RegisterAttachment(userID, fileName, doc.MimeType, sizeBytes, localPath)
	if err != nil {
		log.Println(err)
		send(ctx, h.sender, update, "Error: "+truncateForDisplay(err.Error()))
		return
	}

	caption := strings.TrimSpace(update.Message.Caption)
	if caption == "" {
		send(ctx, h.sender, update, fmt.Sprintf("Got it: %s (id %d, %d bytes). Ask me about it any time.",
			attachment.FileName, attachment.ID, attachment.SizeBytes))
		return
	}
	h.chatTurn(ctx, update, caption)
}

// downloadToAttachmentsDir streams a Telegram file download straight to
// disk under <dir>/<userID>/, capped at maxAttachmentBytes+1 so an
// oversized or misreported file can't be written unbounded (the FileSize
// check in handleAttachment is what Telegram *reports*, not a hard
// guarantee about what actually arrives).
func downloadToAttachmentsDir(ctx context.Context, dir string, userID int64, url, fileName string) (path string, size int64, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", 0, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", 0, fmt.Errorf("download returned %s", resp.Status)
	}

	userDir := filepath.Join(dir, strconv.FormatInt(userID, 10))
	if err := os.MkdirAll(userDir, 0o755); err != nil {
		return "", 0, err
	}
	destPath := filepath.Join(userDir, fmt.Sprintf("%d_%s", time.Now().UnixNano(), sanitizeFileName(fileName)))

	f, err := os.Create(destPath)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()

	n, err := io.Copy(f, io.LimitReader(resp.Body, maxAttachmentBytes+1))
	if err != nil {
		return "", 0, err
	}
	if n > maxAttachmentBytes {
		os.Remove(destPath)
		return "", 0, fmt.Errorf("downloaded file exceeded the %d MB limit", maxAttachmentBytes>>20)
	}
	return destPath, n, nil
}

// sanitizeFileName strips directory components and null/separator bytes
// from a filename Telegram reports, before it's used to build a path on
// disk -- untrusted input from the user's own upload.
func sanitizeFileName(name string) string {
	name = filepath.Base(name)
	var b strings.Builder
	for _, r := range name {
		if r == '/' || r == '\\' || r == 0 {
			continue
		}
		b.WriteRune(r)
	}
	// filepath.Base("") is "." (and a name that was only separators/nulls
	// reduces to nothing) -- neither is a usable filename.
	if b.Len() == 0 || b.String() == "." {
		return "file"
	}
	return b.String()
}

// truncateForDisplay caps a raw error string before it's shown to the
// user, so a giant provider error body (or a panic value stringified
// somewhere upstream) can't itself become an oversized message.
func truncateForDisplay(s string) string {
	r := []rune(s)
	if len(r) <= maxDisplayedErrorRunes {
		return s
	}
	return string(r[:maxDisplayedErrorRunes]) + "…"
}

func newSessionHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		title := strings.TrimSpace(commandArgs(update.Message.Text))
		sess, err := manager.NewSession(update.Message.From.ID, title)
		if err != nil {
			log.Println(err)
			send(ctx, sender, update, "Error: "+truncateForDisplay(err.Error()))
			return
		}
		send(ctx, sender, update, fmt.Sprintf("Started session #%d: %s (%s/%s)", sess.ID, sess.Title, sess.Provider, sess.Model))
	}
}

// listSessionsHandler shows the user's sessions as inline-keyboard buttons;
// tapping one switches to it via switchSessionChosenHandler.
func listSessionsHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		sessions, err := manager.ListSessions(update.Message.From.ID)
		if err != nil {
			log.Println(err)
			send(ctx, sender, update, "Error: "+truncateForDisplay(err.Error()))
			return
		}
		if len(sessions) == 0 {
			send(ctx, sender, update, "No sessions yet. Use /new to start one.")
			return
		}

		text := "Choose a session:"
		// ListSessions returns newest-first, so this caps at the most
		// recently used sessions -- an oversized inline keyboard is
		// rejected outright by Telegram.
		if len(sessions) > maxSessionButtons {
			sessions = sessions[:maxSessionButtons]
			text = fmt.Sprintf("Choose a session (showing the %d most recent):", maxSessionButtons)
		}

		rows := make([][]models.InlineKeyboardButton, 0, len(sessions))
		for _, s := range sessions {
			marker := " "
			if s.IsActive {
				marker = "*"
			}
			label := fmt.Sprintf("%s #%d %s (%s/%s)", marker, s.ID, s.Title, s.Provider, s.Model)
			rows = append(rows, []models.InlineKeyboardButton{
				{Text: label, CallbackData: fmt.Sprintf("switch:%d", s.ID)},
			})
		}
		sender.Send(ctx, update.Message.Chat.ID, text, &models.InlineKeyboardMarkup{InlineKeyboard: rows})
	}
}

// switchSessionChosenHandler finishes the /sessions flow: switch to the
// tapped session.
func switchSessionChosenHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		cq := update.CallbackQuery
		answer(ctx, b, cq)

		sessionID, err := strconv.ParseInt(strings.TrimPrefix(cq.Data, "switch:"), 10, 64)
		if err != nil {
			editMessage(ctx, sender, cq, "Invalid selection.", nil)
			return
		}
		if err := manager.SwitchSession(cq.From.ID, sessionID); err != nil {
			log.Println(err)
			editMessage(ctx, sender, cq, "Error: "+truncateForDisplay(err.Error()), nil)
			return
		}
		editMessage(ctx, sender, cq, fmt.Sprintf("Switched to session #%d", sessionID), nil)
	}
}

// modelPicker parameterizes a provider→model inline-keyboard flow. /model
// and /summarymodel share the same listing logic and differ only in their
// callback-data prefixes and the action applied to the final choice.
type modelPicker struct {
	providerPrefix string // callback prefix for provider buttons
	modelPrefix    string // callback prefix for model buttons
	apply          func(m *session.Manager, userID int64, provider llm.ProviderName, model string) error
	successFmt     string // e.g. "Active session now using %s/%s"
}

var modelPickerCfg = modelPicker{
	providerPrefix: "provider:",
	modelPrefix:    "model:",
	apply: func(m *session.Manager, userID int64, p llm.ProviderName, model string) error {
		return m.SetModel(userID, p, model)
	},
	successFmt: "Active session now using %s/%s",
}

var summaryPickerCfg = modelPicker{
	providerPrefix: "sumprovider:",
	modelPrefix:    "summodel:",
	apply: func(m *session.Manager, userID int64, p llm.ProviderName, model string) error {
		return m.SetSummarizationModel(userID, p, model)
	},
	successFmt: "Summarization now uses %s/%s",
}

// pickerStartHandler shows one button per supported provider, prefixed by
// prompt -- e.g. "Choose a provider:" for /model and /summarymodel, or a
// friendlier greeting for /start, which reuses this same flow so a new
// user picking a model there ends up going through the exact provider ->
// model callback path as /model itself.
func pickerStartHandler(cfg modelPicker, prompt string, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		rows := make([][]models.InlineKeyboardButton, 0, len(llm.Providers))
		for _, p := range llm.Providers {
			rows = append(rows, []models.InlineKeyboardButton{
				{Text: string(p), CallbackData: cfg.providerPrefix + string(p)},
			})
		}
		sender.Send(ctx, update.Message.Chat.ID, prompt, &models.InlineKeyboardMarkup{InlineKeyboard: rows})
	}
}

// pickerProviderHandler follows a provider tap: list its models (a static
// whitelist for OpenAI, a live /api/tags query for Ollama) as buttons.
func pickerProviderHandler(manager *session.Manager, cfg modelPicker, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		cq := update.CallbackQuery
		answer(ctx, b, cq)

		providerName := llm.ProviderName(strings.TrimPrefix(cq.Data, cfg.providerPrefix))
		modelNames, err := manager.ModelsFor(ctx, providerName)
		if err != nil {
			log.Println(err)
			editMessage(ctx, sender, cq, fmt.Sprintf("Error listing %s models: %s", providerName, truncateForDisplay(err.Error())), nil)
			return
		}
		if len(modelNames) == 0 {
			editMessage(ctx, sender, cq, fmt.Sprintf("No models available for %s.", providerName), nil)
			return
		}

		rows := make([][]models.InlineKeyboardButton, 0, len(modelNames))
		for _, m := range modelNames {
			rows = append(rows, []models.InlineKeyboardButton{
				{Text: m, CallbackData: cfg.modelPrefix + string(providerName) + ":" + m},
			})
		}
		keyboard := models.InlineKeyboardMarkup{InlineKeyboard: rows}
		editMessage(ctx, sender, cq, fmt.Sprintf("Choose a model for %s:", providerName), &keyboard)
	}
}

// pickerModelHandler applies the picked model via the config's apply func.
func pickerModelHandler(manager *session.Manager, cfg modelPicker, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		cq := update.CallbackQuery
		answer(ctx, b, cq)

		rest := strings.TrimPrefix(cq.Data, cfg.modelPrefix)
		providerRaw, modelName, ok := strings.Cut(rest, ":")
		if !ok {
			editMessage(ctx, sender, cq, "Invalid selection.", nil)
			return
		}
		providerName := llm.ProviderName(providerRaw)

		if err := cfg.apply(manager, cq.From.ID, providerName, modelName); err != nil {
			log.Println(err)
			editMessage(ctx, sender, cq, "Error: "+truncateForDisplay(err.Error()), nil)
			return
		}
		editMessage(ctx, sender, cq, fmt.Sprintf(cfg.successFmt, providerName, modelName), nil)
	}
}

// saveHandler triggers a manual global-memory save of the active session's
// unsaved messages.
func saveHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		if err := manager.SaveGlobalMemory(update.Message.From.ID); err != nil {
			log.Println(err)
			send(ctx, sender, update, "Error: "+truncateForDisplay(err.Error()))
			return
		}
		send(ctx, sender, update, "Saving recent messages to global memory in the background.")
	}
}

// compactHandler starts the /compact flow: nothing to do below target,
// otherwise a warn-then-confirm prompt.
func compactHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		rows, target, err := manager.CompactionStatus(update.Message.From.ID)
		if err != nil {
			log.Println(err)
			send(ctx, sender, update, "Error: "+truncateForDisplay(err.Error()))
			return
		}
		if rows <= target {
			send(ctx, sender, update, fmt.Sprintf("Nothing to compact (%d rows, target ~%d).", rows, target))
			return
		}
		keyboard := models.InlineKeyboardMarkup{InlineKeyboard: [][]models.InlineKeyboardButton{{
			{Text: "Confirm", CallbackData: "compact:confirm"},
			{Text: "Cancel", CallbackData: "compact:cancel"},
		}}}
		sender.Send(ctx, update.Message.Chat.ID, fmt.Sprintf(
			"This will consolidate your global memory from %d rows down to ~%d and may take a while. "+
				"You won't be able to chat until it finishes. Proceed?", rows, target), &keyboard)
	}
}

// compactChosenHandler handles the Confirm/Cancel taps of /compact. Confirm
// blocks on the (synchronous) compaction and reports the result.
func compactChosenHandler(manager *session.Manager, sender *telegram.Sender) bot.HandlerFunc {
	return func(ctx context.Context, b *bot.Bot, update *models.Update) {
		cq := update.CallbackQuery
		answer(ctx, b, cq)

		switch strings.TrimPrefix(cq.Data, "compact:") {
		case "cancel":
			editMessage(ctx, sender, cq, "Cancelled.", nil)
		case "confirm":
			editMessage(ctx, sender, cq, "Compacting… please wait.", nil)
			before, after, err := manager.StartCompaction(ctx, cq.From.ID)
			if err != nil {
				log.Println(err)
				editMessage(ctx, sender, cq, "Error: "+truncateForDisplay(err.Error()), nil)
				return
			}
			editMessage(ctx, sender, cq, fmt.Sprintf("Compacted %d rows into %d.", before, after), nil)
		default:
			editMessage(ctx, sender, cq, "Invalid selection.", nil)
		}
	}
}

// commandArgs strips the leading "/command" token off a message's text.
func commandArgs(text string) string {
	_, rest, found := strings.Cut(text, " ")
	if !found {
		return ""
	}
	return rest
}

func send(ctx context.Context, sender *telegram.Sender, update *models.Update, text string) {
	sender.Send(ctx, update.Message.Chat.ID, text, nil)
}

// answer acknowledges a callback query so Telegram stops showing the
// tap's loading spinner on the client.
func answer(ctx context.Context, b *bot.Bot, cq *models.CallbackQuery) {
	if _, err := b.AnswerCallbackQuery(ctx, &bot.AnswerCallbackQueryParams{CallbackQueryID: cq.ID}); err != nil {
		log.Println(err)
	}
}

func editMessage(ctx context.Context, sender *telegram.Sender, cq *models.CallbackQuery, text string, keyboard *models.InlineKeyboardMarkup) {
	if cq.Message.Type != models.MaybeInaccessibleMessageTypeMessage || cq.Message.Message == nil {
		return
	}
	sender.EditKeyboard(ctx, cq.Message.Message.Chat.ID, cq.Message.Message.ID, text, keyboard)
}

func mustEnv(name string) string {
	v, ok := os.LookupEnv(name)
	if !ok {
		log.Fatalf("Should set env var %v", name)
	}
	return v
}

func getEnv(name, fallback string) string {
	if v, ok := os.LookupEnv(name); ok {
		return v
	}
	return fallback
}

func getEnvInt(name string, fallback int) int {
	v, ok := os.LookupEnv(name)
	if !ok {
		return fallback
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		log.Fatalf("Invalid int value for env var %v: %v", name, v)
	}
	return n
}

func getEnvFloat(name string, fallback float64) float64 {
	v, ok := os.LookupEnv(name)
	if !ok {
		return fallback
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		log.Fatalf("Invalid float value for env var %v: %v", name, v)
	}
	return f
}

func getEnvDuration(name string, fallback time.Duration) time.Duration {
	v, ok := os.LookupEnv(name)
	if !ok {
		return fallback
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		log.Fatalf("Invalid duration value for env var %v: %v", name, v)
	}
	return d
}

// botNotifier delivers global-memory warnings to a user's private chat. A
// private chat's ID equals the user's ID, matching how the rest of the bot
// treats chat-id and user-id interchangeably. Its sender is set after the
// bot is constructed, before any worker starts.
type botNotifier struct {
	ctx    context.Context
	sender *telegram.Sender
}

func (n *botNotifier) Notify(userID int64, message string) {
	if n.sender == nil || n.sender.Bot == nil {
		return
	}
	if _, err := n.sender.Send(n.ctx, userID, message, nil); err != nil {
		log.Println(err)
	}
}
