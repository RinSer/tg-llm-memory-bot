package session

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/memory"
	"github.com/RinSer/tg-llm-memory-bot/store"
	"github.com/RinSer/tg-llm-memory-bot/tools"
)

// GlobalMemory is the slice of the memory.Manager that session.Manager
// depends on. Kept as an interface so tests can substitute a fake without
// standing up the real embedding/summarization pipeline.
type GlobalMemory interface {
	RelevantFacts(ctx context.Context, userID int64, queryText string) ([]string, error)
	Signal(userID, sessionID int64, kind memory.SignalKind)
	SetSummarizationModel(userID int64, provider llm.ProviderName, model string) error
	IsCompacting(userID int64) bool
	CompactionStatus(userID int64) (rows, target int, err error)
	StartCompaction(ctx context.Context, userID int64) (before, after int, err error)
}

// Config holds everything the Manager needs that isn't per-session state:
// provider credentials/endpoints and defaults for newly created sessions.
type Config struct {
	HistoryLimit    int
	DefaultProvider llm.ProviderName
	DefaultModel    string
	OpenAIAPIToken  string
	OllamaBaseURL   string
	OllamaKeepAlive string
	GlobalMemory    GlobalMemory

	// RequestTimeout bounds only the plain, non-streaming generation call
	// (provider.Generate, used when Reply is called directly with no
	// onChunk). A streaming call is deliberately *not* bounded by this --
	// a long-but-healthy generation that's still producing chunks must
	// never be cut off by a fixed wall-clock deadline; that call's ctx is
	// expected to be bounded by the caller instead (main.go's
	// telegram.Stream stall watchdog, which resets on every chunk and
	// only cancels once output actually stops). Zero disables the bound.
	RequestTimeout time.Duration

	// EmbeddingProvider/EmbeddingModel identify the model reserved for
	// global-memory embeddings. It is filtered out of the chat/summarization
	// model pickers (but only when browsing its own provider, since it can't
	// appear in another provider's list), as it's not a chat model and
	// picking it would break those flows.
	EmbeddingProvider llm.ProviderName
	EmbeddingModel    string

	// Logger receives debug-level tracing of each turn (inbound message,
	// facts retrieved, reply persisted) for the on-disk debug log, and
	// warn-level logging of failures that were previously silently
	// swallowed (e.g. a failed RelevantFacts lookup). Nil defaults to a
	// discarding logger, so callers that don't care about this (all
	// existing tests) don't need to supply one.
	Logger *slog.Logger

	// Searcher backs the web_search tool. Nil disables that tool only --
	// fetch_url and read_file are still offered to any tool-capable model
	// regardless (see buildRegistry).
	Searcher tools.Searcher
}

type Manager struct {
	store *store.Store
	cfg   Config

	// userLocks serializes reply() per user: process_update.go runs every
	// Telegram update in its own goroutine, so two fast messages from the
	// same user could otherwise both GetHistory before either
	// AppendMessage, interleaving history and double-firing the
	// summarization signal. Lazily created, never removed -- one *sync.Mutex
	// per user for the process lifetime is negligible.
	userLocks sync.Map // int64 -> *sync.Mutex

	// toolCapCache remembers llm.SupportsTools results per provider+model
	// for the process lifetime, so offering tools doesn't cost an extra
	// /api/show round-trip on every single message. A model's tool support
	// doesn't change without a process restart in normal operation, so no
	// TTL/invalidation is needed.
	toolCapCache sync.Map // string "provider|model" -> bool
}

func NewManager(s *store.Store, cfg Config) *Manager {
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
	return &Manager{store: s, cfg: cfg}
}

func (m *Manager) lockFor(userID int64) *sync.Mutex {
	v, _ := m.userLocks.LoadOrStore(userID, &sync.Mutex{})
	return v.(*sync.Mutex)
}

// compactionInProgressMsg is returned to the user if they try to chat while
// their global memory is being compacted.
const compactionInProgressMsg = "Global memory compaction is in progress. Please try again in a moment."

const titleTimeFormat = "2006-01-02 15:04:05"

// DefaultTitle returns a timestamp-based session title, used whenever a
// session is created without an explicit one.
func DefaultTitle() string {
	return time.Now().Format(titleTimeFormat)
}

func (m *Manager) providerConfig(providerName llm.ProviderName, model string) llm.Config {
	return llm.Config{
		Name:      providerName,
		Model:     model,
		APIToken:  m.cfg.OpenAIAPIToken,
		BaseURL:   m.cfg.OllamaBaseURL,
		KeepAlive: m.cfg.OllamaKeepAlive,
	}
}

func (m *Manager) activeSession(userID int64) (*store.Session, error) {
	sess, err := m.store.GetActiveSession(userID)
	if errors.Is(err, store.ErrNoActiveSession) {
		return m.store.CreateSession(userID, DefaultTitle(), string(m.cfg.DefaultProvider), m.cfg.DefaultModel)
	}
	return sess, err
}

// supportsTools reports whether providerName/model can accept tool
// definitions, caching the result for the process lifetime -- see
// toolCapCache. Any error from the underlying check is treated exactly
// like a confirmed "no": tools are simply not offered this turn, never a
// reason to fail the chat turn itself.
func (m *Manager) supportsTools(ctx context.Context, providerName llm.ProviderName, model string) bool {
	key := string(providerName) + "|" + model
	if v, ok := m.toolCapCache.Load(key); ok {
		return v.(bool)
	}
	ok, err := llm.SupportsTools(ctx, providerName, m.cfg.OllamaBaseURL, model)
	if err != nil {
		return false // deliberately not cached: retry on the next turn
	}
	m.toolCapCache.Store(key, ok)
	return ok
}

// buildRegistry assembles the tools offered this turn, scoped to the
// user/session making the request -- read_file's access control *is* this
// scoping, so it's built fresh per call rather than once at startup.
// web_search is included only if a Searcher is configured.
func (m *Manager) buildRegistry(userID, sessionID int64) *tools.Registry {
	executors := []tools.Executor{
		&tools.FetchURLTool{},
		&tools.ReadFileTool{Store: m.store, UserID: userID, SessionID: sessionID},
	}
	if m.cfg.Searcher != nil {
		executors = append(executors, &tools.WebSearchTool{Searcher: m.cfg.Searcher})
	}
	return tools.NewRegistry(executors...)
}

// attachmentsSystemMessage lists the files available in this session, if
// any, so the model knows read_file has something to call rather than
// eagerly extracting every file's full text into every turn.
func (m *Manager) attachmentsSystemMessage(sessionID int64) (llm.Message, bool) {
	attachments, err := m.store.ListAttachments(sessionID)
	if err != nil || len(attachments) == 0 {
		return llm.Message{}, false
	}
	var b strings.Builder
	b.WriteString("Files available in this session (use read_file with the id to read one):\n")
	for _, a := range attachments {
		fmt.Fprintf(&b, "- id %d: %s (%s, %d bytes)\n", a.ID, a.FileName, a.MimeType, a.SizeBytes)
	}
	return llm.Message{Role: llm.RoleSystem, Content: b.String()}, true
}

// Reply appends the user's message and the model's reply to the user's
// active session (creating one if none exists yet) and returns the reply.
func (m *Manager) Reply(ctx context.Context, userID int64, text string) (string, error) {
	return m.reply(ctx, userID, text, nil, nil)
}

// ReplyStream is like Reply, but invokes onChunk with each piece of the
// reply as the model produces it. The full reply is still persisted and
// returned only once generation finishes.
func (m *Manager) ReplyStream(ctx context.Context, userID int64, text string, onChunk func(chunk string)) (string, error) {
	return m.reply(ctx, userID, text, onChunk, nil)
}

// ReplyStreamWithStatus is like ReplyStream, but also reports tool-call
// status (e.g. "searching", "reading a file") via onStatus as the model
// uses tools mid-reply, for a caller driving a live status indicator. An
// empty string signals the status has cleared (text generation has
// resumed). onStatus is only ever invoked for tool-capable models that
// actually end up calling a tool -- a plain-text reply never touches it.
func (m *Manager) ReplyStreamWithStatus(ctx context.Context, userID int64, text string, onChunk func(chunk string), onStatus func(status string)) (string, error) {
	return m.reply(ctx, userID, text, onChunk, onStatus)
}

func (m *Manager) reply(ctx context.Context, userID int64, text string, onChunk func(chunk string), onStatus func(status string)) (string, error) {
	// Serialize this user's turns end-to-end (through the LLM call, not
	// just the DB reads/writes) so two rapid messages can't interleave
	// history or double-fire the summarization signal.
	lock := m.lockFor(userID)
	lock.Lock()
	defer lock.Unlock()

	// Block chatting for a user whose global memory is being compacted --
	// before any history/provider/DB side effects.
	if m.cfg.GlobalMemory != nil && m.cfg.GlobalMemory.IsCompacting(userID) {
		return compactionInProgressMsg, nil
	}

	sess, err := m.activeSession(userID)
	if err != nil {
		return "", err
	}

	m.cfg.Logger.Debug("user message received",
		"user_id", userID, "session_id", sess.ID,
		"provider", sess.Provider, "model", sess.Model, "text", text)

	history, err := m.store.GetHistory(sess.ID, m.cfg.HistoryLimit)
	if err != nil {
		return "", err
	}

	if err := m.store.AppendMessage(sess.ID, string(llm.RoleUser), text); err != nil {
		return "", err
	}

	messages := make([]llm.Message, 0, len(history)+2)
	// Prepend relevant long-term facts as a system message, if any.
	if m.cfg.GlobalMemory != nil {
		facts, ferr := m.cfg.GlobalMemory.RelevantFacts(ctx, userID, text)
		if ferr != nil {
			// Retrieval is best-effort: never fatal to a chat, but no
			// longer silently dropped either.
			m.cfg.Logger.Warn("global memory retrieval failed", "user_id", userID, "error", ferr)
			facts = nil
		}
		if len(facts) > 0 {
			m.cfg.Logger.Debug("global memory facts retrieved", "user_id", userID, "count", len(facts), "facts", facts)
			messages = append(messages, llm.Message{
				Role:    llm.RoleSystem,
				Content: "Known facts from the user:\n" + strings.Join(facts, "\n"),
			})
		}
	}
	if attachMsg, ok := m.attachmentsSystemMessage(sess.ID); ok {
		messages = append(messages, attachMsg)
	}
	for _, h := range history {
		messages = append(messages, llm.Message{Role: llm.Role(h.Role), Content: h.Content})
	}
	messages = append(messages, llm.Message{Role: llm.RoleUser, Content: text})

	provider, err := llm.New(m.providerConfig(llm.ProviderName(sess.Provider), sess.Model))
	if err != nil {
		return "", err
	}

	m.cfg.Logger.Debug("dispatching to model", "user_id", userID, "session_id", sess.ID, "messages", messages)

	// RequestTimeout only bounds the plain, non-streaming path: a
	// streaming (or tool-capable) call has no idea up front how long a
	// legitimate reply will take -- a long-but-healthy generation that
	// keeps producing chunks must never be cut off by a fixed wall-clock
	// deadline. That call's ctx is expected to be bounded by the caller
	// instead (main.go's telegram.Stream stall watchdog, which resets on
	// every chunk and only cancels once the connection actually goes
	// idle) -- so it's used here exactly as given, with no timeout added.
	genCtx := ctx
	if onChunk == nil && m.cfg.RequestTimeout > 0 {
		var cancel context.CancelFunc
		genCtx, cancel = context.WithTimeout(ctx, m.cfg.RequestTimeout)
		defer cancel()
	}

	var reply string
	toolProvider, isToolCapable := provider.(llm.ToolCapable)
	if isToolCapable && m.supportsTools(genCtx, llm.ProviderName(sess.Provider), sess.Model) {
		reg := m.buildRegistry(userID, sess.ID)
		reply, err = runWithTools(genCtx, toolProvider, messages, reg, onChunk, onStatus, m.cfg.Logger)
	} else if onChunk != nil {
		reply, err = provider.GenerateStream(genCtx, messages, onChunk)
	} else {
		reply, err = provider.Generate(genCtx, messages)
	}
	// Trust genCtx over the provider: at least one dependency's streaming
	// client (langchaingo's Ollama stream() as of v0.1.14) never checks
	// its scanner for a read error after the loop that fills it, so a
	// connection that dies or gets cancelled mid-stream is silently
	// reported back as a complete, successful reply -- whatever text had
	// streamed in so far, truncated, with no error at all. If the context
	// was cancelled or its deadline passed, that is never a successful
	// generation, regardless of what the provider claims; the caller
	// (main.go) already has the real partial text via the Stream it's
	// driving and does not need it echoed back here.
	if err == nil && genCtx.Err() != nil {
		err = genCtx.Err()
	}
	if err != nil {
		m.cfg.Logger.Warn("generation failed", "user_id", userID, "session_id", sess.ID, "error", err)
		return "", err
	}

	m.cfg.Logger.Debug("assistant reply generated", "user_id", userID, "session_id", sess.ID, "reply", reply)

	if err := m.store.AppendMessage(sess.ID, string(llm.RoleAssistant), reply); err != nil {
		return "", err
	}

	// Wake the summarization worker; the threshold gate lives in the worker.
	if m.cfg.GlobalMemory != nil {
		m.cfg.GlobalMemory.Signal(userID, sess.ID, memory.SignalMessageThreshold)
	}

	return reply, nil
}

// NewSession creates a session with the given title, or a timestamp-based
// one if title is empty. Creating a session deactivates whatever was
// active, so its unsaved tail is flushed to global memory first.
func (m *Manager) NewSession(userID int64, title string) (*store.Session, error) {
	if title == "" {
		title = DefaultTitle()
	}

	// Inherit the provider/model of the session being left, so a new
	// session doesn't silently revert to the defaults after the user
	// deliberately switched models. Falls back to the configured defaults
	// only on true first use (no prior session).
	provider, model := string(m.cfg.DefaultProvider), m.cfg.DefaultModel
	if prev, err := m.store.GetActiveSession(userID); err == nil {
		provider, model = prev.Provider, prev.Model
		if m.cfg.GlobalMemory != nil {
			m.cfg.GlobalMemory.Signal(userID, prev.ID, memory.SignalSessionSwitch)
		}
	}
	return m.store.CreateSession(userID, title, provider, model)
}

func (m *Manager) ListSessions(userID int64) ([]store.Session, error) {
	return m.store.ListSessions(userID)
}

// RegisterAttachment records a file the user uploaded into their active
// session (creating one if none exists yet), so the read_file tool can
// find it on a later turn. The caller is expected to have already saved
// the file's bytes at localPath.
func (m *Manager) RegisterAttachment(userID int64, fileName, mimeType string, sizeBytes int64, localPath string) (*store.Attachment, error) {
	sess, err := m.activeSession(userID)
	if err != nil {
		return nil, err
	}
	return m.store.SaveAttachment(userID, sess.ID, fileName, mimeType, sizeBytes, localPath)
}

// SwitchSession activates a different session; the one being switched away
// from has its unsaved tail flushed to global memory.
func (m *Manager) SwitchSession(userID, sessionID int64) error {
	m.signalDeactivated(userID)
	return m.store.SetActiveSession(userID, sessionID)
}

// signalDeactivated flushes the currently-active session (if any) to global
// memory before it's deactivated by a new/switch operation.
func (m *Manager) signalDeactivated(userID int64) {
	if m.cfg.GlobalMemory == nil {
		return
	}
	if sess, err := m.store.GetActiveSession(userID); err == nil {
		m.cfg.GlobalMemory.Signal(userID, sess.ID, memory.SignalSessionSwitch)
	}
}

// SaveGlobalMemory manually triggers summarization of the user's active
// session's unsaved messages (the /save command).
func (m *Manager) SaveGlobalMemory(userID int64) error {
	if m.cfg.GlobalMemory == nil {
		return nil
	}
	sess, err := m.activeSession(userID)
	if err != nil {
		return err
	}
	m.cfg.GlobalMemory.Signal(userID, sess.ID, memory.SignalManual)
	return nil
}

// SetSummarizationModel sets the user's summarization LLM (the
// /summarymodel command).
func (m *Manager) SetSummarizationModel(userID int64, provider llm.ProviderName, model string) error {
	if m.cfg.GlobalMemory == nil {
		return nil
	}
	return m.cfg.GlobalMemory.SetSummarizationModel(userID, provider, model)
}

// CompactionStatus reports the user's current fact-row count and target.
func (m *Manager) CompactionStatus(userID int64) (rows, target int, err error) {
	if m.cfg.GlobalMemory == nil {
		return 0, 0, nil
	}
	return m.cfg.GlobalMemory.CompactionStatus(userID)
}

// StartCompaction runs (and blocks on) compaction for the user.
func (m *Manager) StartCompaction(ctx context.Context, userID int64) (before, after int, err error) {
	if m.cfg.GlobalMemory == nil {
		return 0, 0, nil
	}
	return m.cfg.GlobalMemory.StartCompaction(ctx, userID)
}

// ModelsFor returns the selectable chat models for a provider -- a
// hardcoded whitelist for OpenAI, queried live from the server for Ollama.
// The configured embedding model is filtered out (it's not a chat model, so
// it must not appear in the /model or /summarymodel pickers) -- but only
// when browsing the embedding model's own provider, since it can't appear
// in a different provider's list anyway.
func (m *Manager) ModelsFor(ctx context.Context, providerName llm.ProviderName) ([]string, error) {
	all, err := llm.ModelsFor(ctx, providerName, m.cfg.OllamaBaseURL)
	if err != nil {
		return nil, err
	}
	if m.cfg.EmbeddingModel == "" || providerName != m.cfg.EmbeddingProvider {
		return all, nil
	}
	out := make([]string, 0, len(all))
	for _, name := range all {
		if sameModel(name, m.cfg.EmbeddingModel) {
			continue
		}
		out = append(out, name)
	}
	return out, nil
}

// sameModel reports whether two model references name the same model,
// accounting for Ollama's implicit ":latest" tag (so "embeddinggemma" and
// "embeddinggemma:latest" compare equal). For tagless providers like OpenAI
// the ":latest" is appended to both sides, so it reduces to exact equality.
func sameModel(a, b string) bool {
	return withImplicitTag(a) == withImplicitTag(b)
}

func withImplicitTag(name string) string {
	if strings.Contains(name, ":") {
		return name
	}
	return name + ":latest"
}

// SetModel switches the provider/model of the user's active session.
// History is untouched -- it's stored as plain text, not tied to any
// provider SDK type.
func (m *Manager) SetModel(userID int64, providerName llm.ProviderName, model string) error {
	sess, err := m.activeSession(userID)
	if err != nil {
		return err
	}
	return m.store.SetSessionModel(sess.ID, string(providerName), model)
}
