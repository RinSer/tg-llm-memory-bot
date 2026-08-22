package session

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/memory"
	"github.com/RinSer/tg-llm-memory-bot/store"
	"github.com/RinSer/tg-llm-memory-bot/tools"
)

// chatRequest mirrors the subset of Ollama's /api/chat request body this
// test cares about.
type chatRequest struct {
	Model    string `json:"model"`
	Stream   bool   `json:"stream"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

// chatResponseLine mirrors one NDJSON line of Ollama's /api/chat response.
type chatResponseLine struct {
	Model     string `json:"model"`
	CreatedAt string `json:"created_at"`
	Message   struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"message"`
	Done bool `json:"done"`
}

// fakeOllama stands in for a real Ollama server: it records every /api/chat
// request it receives and answers with the next canned response, and
// serves a configurable /api/tags model list.
type fakeOllama struct {
	*httptest.Server

	tags []string

	mu        sync.Mutex
	requests  []chatRequest
	responses []string
	next      int
}

func newFakeOllama(t *testing.T, responses ...string) *fakeOllama {
	t.Helper()
	f := &fakeOllama{responses: responses}
	f.Server = httptest.NewServer(http.HandlerFunc(f.handle))
	t.Cleanup(f.Server.Close)
	return f
}

func (f *fakeOllama) handle(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/api/chat":
		body, _ := io.ReadAll(r.Body)
		var req chatRequest
		if err := json.Unmarshal(body, &req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		f.mu.Lock()
		f.requests = append(f.requests, req)
		reply := ""
		if f.next < len(f.responses) {
			reply = f.responses[f.next]
			f.next++
		}
		f.mu.Unlock()

		writeLine := func(content string, done bool) {
			line := chatResponseLine{Model: req.Model, CreatedAt: "2024-01-01T00:00:00Z", Done: done}
			line.Message.Role = "assistant"
			line.Message.Content = content
			json.NewEncoder(w).Encode(line)
		}

		if !req.Stream {
			writeLine(reply, true)
			return
		}

		// Split the reply into several chunks so streaming tests can
		// observe multiple onChunk invocations, same as a real server
		// sending one NDJSON line per generated piece.
		const chunkSize = 3
		runes := []rune(reply)
		if len(runes) == 0 {
			writeLine("", true)
			return
		}
		for i := 0; i < len(runes); i += chunkSize {
			end := min(i+chunkSize, len(runes))
			writeLine(string(runes[i:end]), end == len(runes))
		}
	case "/api/tags":
		names := make([]map[string]string, len(f.tags))
		for i, n := range f.tags {
			names[i] = map[string]string{"name": n}
		}
		json.NewEncoder(w).Encode(map[string]any{"models": names})
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeOllama) lastRequest(t *testing.T) chatRequest {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.requests) == 0 {
		t.Fatal("no requests recorded")
	}
	return f.requests[len(f.requests)-1]
}

func newTestManager(t *testing.T, baseURL string, historyLimit int) (*Manager, *store.Store) {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { db.Close() })

	mgr := NewManager(db, Config{
		HistoryLimit:    historyLimit,
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   baseURL,
	})
	return mgr, db
}

func TestReplyCreatesDefaultSessionAndPersistsHistory(t *testing.T) {
	fake := newFakeOllama(t, "hello there")
	mgr, db := newTestManager(t, fake.URL, 20)
	const userID = int64(42)

	reply, err := mgr.Reply(context.Background(), userID, "hi")
	if err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if reply != "hello there" {
		t.Fatalf("expected %q, got %q", "hello there", reply)
	}

	sess, err := db.GetActiveSession(userID)
	if err != nil {
		t.Fatalf("GetActiveSession: %v", err)
	}
	if sess.Provider != string(llm.ProviderOllama) || sess.Model != "test-model" {
		t.Fatalf("expected ollama/test-model, got %s/%s", sess.Provider, sess.Model)
	}

	history, err := db.GetHistory(sess.ID, 10)
	if err != nil {
		t.Fatalf("GetHistory: %v", err)
	}
	if len(history) != 2 || history[0].Role != "user" || history[0].Content != "hi" ||
		history[1].Role != "assistant" || history[1].Content != "hello there" {
		t.Fatalf("unexpected history: %+v", history)
	}

	req := fake.lastRequest(t)
	if req.Model != "test-model" {
		t.Fatalf("expected model %q sent to server, got %q", "test-model", req.Model)
	}
	if len(req.Messages) != 1 || req.Messages[0].Content != "hi" {
		t.Fatalf("expected a single message [hi] on first turn, got %+v", req.Messages)
	}
}

func TestReplyStreamEmitsChunksAndPersistsFullReply(t *testing.T) {
	fake := newFakeOllama(t, "hello brave world")
	mgr, db := newTestManager(t, fake.URL, 20)
	const userID = int64(7)

	var chunks []string
	reply, err := mgr.ReplyStream(context.Background(), userID, "hi", func(chunk string) {
		chunks = append(chunks, chunk)
	})
	if err != nil {
		t.Fatalf("ReplyStream: %v", err)
	}
	if reply != "hello brave world" {
		t.Fatalf("expected %q, got %q", "hello brave world", reply)
	}
	if len(chunks) < 2 {
		t.Fatalf("expected the reply to arrive as multiple chunks, got %v", chunks)
	}
	if got := strings.Join(chunks, ""); got != reply {
		t.Fatalf("expected chunks to concatenate to the full reply: got %q, want %q", got, reply)
	}

	req := fake.lastRequest(t)
	if !req.Stream {
		t.Fatal("expected the request to Ollama to ask for streaming")
	}

	sess, err := db.GetActiveSession(userID)
	if err != nil {
		t.Fatalf("GetActiveSession: %v", err)
	}
	history, err := db.GetHistory(sess.ID, 10)
	if err != nil {
		t.Fatalf("GetHistory: %v", err)
	}
	if len(history) != 2 || history[1].Role != "assistant" || history[1].Content != reply {
		t.Fatalf("expected the full reply (not partial chunks) persisted, got %+v", history)
	}
}

func TestReplyIncludesPriorHistory(t *testing.T) {
	fake := newFakeOllama(t, "r1", "r2")
	mgr, _ := newTestManager(t, fake.URL, 20)
	const userID = int64(1)

	if _, err := mgr.Reply(context.Background(), userID, "m1"); err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if _, err := mgr.Reply(context.Background(), userID, "m2"); err != nil {
		t.Fatalf("Reply: %v", err)
	}

	req := fake.lastRequest(t)
	if len(req.Messages) != 3 {
		t.Fatalf("expected 3 messages (2 history + new), got %d: %+v", len(req.Messages), req.Messages)
	}
	if req.Messages[0].Content != "m1" || req.Messages[1].Content != "r1" || req.Messages[2].Content != "m2" {
		t.Fatalf("unexpected message sequence: %+v", req.Messages)
	}
}

func TestReplyHistoryWindowing(t *testing.T) {
	fake := newFakeOllama(t, "r1", "r2", "r3")
	mgr, _ := newTestManager(t, fake.URL, 2)
	const userID = int64(1)

	for _, text := range []string{"m1", "m2", "m3"} {
		if _, err := mgr.Reply(context.Background(), userID, text); err != nil {
			t.Fatalf("Reply: %v", err)
		}
	}

	req := fake.lastRequest(t)
	if len(req.Messages) != 3 {
		t.Fatalf("expected window of 2 history + new message, got %d: %+v", len(req.Messages), req.Messages)
	}
	if req.Messages[0].Content != "m2" || req.Messages[1].Content != "r2" || req.Messages[2].Content != "m3" {
		t.Fatalf("expected [m2, r2, m3] (m1/r1 dropped by the window), got %+v", req.Messages)
	}
}

func TestSetModelUpdatesSessionWithoutClearingHistory(t *testing.T) {
	fake := newFakeOllama(t, "first", "second")
	mgr, db := newTestManager(t, fake.URL, 20)
	const userID = int64(1)

	if _, err := mgr.Reply(context.Background(), userID, "hi"); err != nil {
		t.Fatalf("Reply: %v", err)
	}
	sess, err := db.GetActiveSession(userID)
	if err != nil {
		t.Fatalf("GetActiveSession: %v", err)
	}

	if err := mgr.SetModel(userID, llm.ProviderOllama, "new-model"); err != nil {
		t.Fatalf("SetModel: %v", err)
	}

	updated, err := db.GetActiveSession(userID)
	if err != nil {
		t.Fatalf("GetActiveSession: %v", err)
	}
	if updated.Model != "new-model" {
		t.Fatalf("expected model to be updated to new-model, got %s", updated.Model)
	}

	history, err := db.GetHistory(sess.ID, 10)
	if err != nil {
		t.Fatalf("GetHistory: %v", err)
	}
	if len(history) != 2 {
		t.Fatalf("expected history to survive the model switch untouched, got %d messages", len(history))
	}

	if _, err := mgr.Reply(context.Background(), userID, "again"); err != nil {
		t.Fatalf("Reply: %v", err)
	}
	req := fake.lastRequest(t)
	if req.Model != "new-model" {
		t.Fatalf("expected subsequent reply to use new-model, got %s", req.Model)
	}
}

func TestNewSessionEmptyTitleUsesTimestamp(t *testing.T) {
	fake := newFakeOllama(t)
	mgr, _ := newTestManager(t, fake.URL, 20)

	sess, err := mgr.NewSession(1, "")
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if _, err := time.Parse(titleTimeFormat, sess.Title); err != nil {
		t.Fatalf("expected title %q to be a timestamp in %q: %v", sess.Title, titleTimeFormat, err)
	}
}

func TestNewSessionInheritsPreviousModel(t *testing.T) {
	fake := newFakeOllama(t, "hi")
	mgr, db := newTestManager(t, fake.URL, 20)
	const userID = int64(1)

	// Establish an active session, then switch its model away from the default.
	if _, err := mgr.Reply(context.Background(), userID, "hello"); err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if err := mgr.SetModel(userID, llm.ProviderOllama, "chosen-model"); err != nil {
		t.Fatalf("SetModel: %v", err)
	}

	// A new session must inherit the chosen model, not silently revert to
	// the configured default ("test-model").
	sess, err := mgr.NewSession(userID, "next")
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if sess.Provider != string(llm.ProviderOllama) || sess.Model != "chosen-model" {
		t.Fatalf("expected new session to inherit ollama/chosen-model, got %s/%s", sess.Provider, sess.Model)
	}
	_ = db
}

func TestNewSessionFirstUseUsesDefault(t *testing.T) {
	fake := newFakeOllama(t)
	mgr, _ := newTestManager(t, fake.URL, 20)

	// No prior session: falls back to the configured default model.
	sess, err := mgr.NewSession(1, "first")
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if sess.Model != "test-model" {
		t.Fatalf("expected first session to use the default model, got %s", sess.Model)
	}
}

func TestNewSessionAndSwitchSession(t *testing.T) {
	fake := newFakeOllama(t)
	mgr, db := newTestManager(t, fake.URL, 20)
	const userID = int64(1)

	s1, err := mgr.NewSession(userID, "s1")
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	s2, err := mgr.NewSession(userID, "s2")
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	sessions, err := mgr.ListSessions(userID)
	if err != nil {
		t.Fatalf("ListSessions: %v", err)
	}
	if len(sessions) != 2 || sessions[0].ID != s2.ID || !sessions[0].IsActive || sessions[1].IsActive {
		t.Fatalf("unexpected session list: %+v", sessions)
	}

	if err := mgr.SwitchSession(userID, s1.ID); err != nil {
		t.Fatalf("SwitchSession: %v", err)
	}
	active, err := db.GetActiveSession(userID)
	if err != nil {
		t.Fatalf("GetActiveSession: %v", err)
	}
	if active.ID != s1.ID {
		t.Fatalf("expected session %d to be active, got %d", s1.ID, active.ID)
	}
}

func TestModelsForOllamaUsesConfiguredServer(t *testing.T) {
	fake := newFakeOllama(t)
	fake.tags = []string{"llama3.2:latest", "gemma4:latest"}
	mgr, _ := newTestManager(t, fake.URL, 20)

	got, err := mgr.ModelsFor(context.Background(), llm.ProviderOllama)
	if err != nil {
		t.Fatalf("ModelsFor: %v", err)
	}
	if len(got) != 2 || got[0] != "llama3.2:latest" || got[1] != "gemma4:latest" {
		t.Fatalf("expected [llama3.2:latest, gemma4:latest], got %v", got)
	}
}

func TestModelsForFiltersOutEmbeddingModel(t *testing.T) {
	fake := newFakeOllama(t)
	fake.tags = []string{"embeddinggemma:latest", "gemma4:latest", "llama3.2:latest"}
	db := openTestStore(t)
	// EmbeddingModel is configured without a tag; the server lists it with
	// the implicit ":latest" -- the filter must still match and drop it.
	mgr := NewManager(db, Config{
		DefaultProvider:   llm.ProviderOllama,
		DefaultModel:      "gemma4:latest",
		OllamaBaseURL:     fake.URL,
		EmbeddingProvider: llm.ProviderOllama,
		EmbeddingModel:    "embeddinggemma",
	})

	got, err := mgr.ModelsFor(context.Background(), llm.ProviderOllama)
	if err != nil {
		t.Fatalf("ModelsFor: %v", err)
	}
	for _, m := range got {
		if m == "embeddinggemma:latest" {
			t.Fatalf("embedding model should be filtered out, got %v", got)
		}
	}
	if len(got) != 2 {
		t.Fatalf("expected 2 chat models after filtering, got %v", got)
	}
}

func TestModelsForFilterScopedToEmbeddingProvider(t *testing.T) {
	fake := newFakeOllama(t)
	fake.tags = []string{"gemma4:latest", "llama3.2:latest"}
	db := openTestStore(t)
	// Embedding provider is OpenAI, so the filter must NOT touch the Ollama
	// list -- even though the (contrived) embedding model name collides with
	// an Ollama model here.
	mgr := NewManager(db, Config{
		DefaultProvider:   llm.ProviderOllama,
		DefaultModel:      "gemma4:latest",
		OllamaBaseURL:     fake.URL,
		EmbeddingProvider: llm.ProviderOpenAI,
		EmbeddingModel:    "gemma4",
	})

	got, err := mgr.ModelsFor(context.Background(), llm.ProviderOllama)
	if err != nil {
		t.Fatalf("ModelsFor: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("expected no filtering across providers (2 models), got %v", got)
	}
}

// TestReplyRespectsRequestTimeout guards against the original hang: with
// no timeout configured, a stuck backend blocks Reply forever, silently
// leaving a Telegram placeholder frozen mid-generation. RequestTimeout
// must bound the call instead of leaving it to run indefinitely.
func TestReplyRespectsRequestTimeout(t *testing.T) {
	block := make(chan struct{})

	stuck := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Never respond -- simulates a dropped/hung connection to Ollama.
		<-block
	}))
	// Cleanup runs LIFO: unblock the handler first so Close() (which waits
	// for outstanding requests to finish) doesn't itself deadlock.
	t.Cleanup(stuck.Close)
	t.Cleanup(func() { close(block) })

	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   stuck.URL,
		RequestTimeout:  50 * time.Millisecond,
	})

	start := time.Now()
	_, err := mgr.Reply(context.Background(), 1, "hello")
	elapsed := time.Since(start)

	if err == nil {
		t.Fatalf("expected a timeout error from a stuck backend")
	}
	if elapsed > 2*time.Second {
		t.Fatalf("Reply took %s to time out, RequestTimeout was 50ms -- it isn't being enforced", elapsed)
	}
}

// TestReplyNoTimeoutWhenUnconfigured guards the flip side: RequestTimeout
// left at its zero value must not impose any bound of its own on a normal,
// well-behaved (if slightly slow) backend.
func TestReplyNoTimeoutWhenUnconfigured(t *testing.T) {
	fake := newFakeOllama(t, "a reply")
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   fake.URL,
		// RequestTimeout intentionally left zero.
	})

	reply, err := mgr.Reply(context.Background(), 1, "hello")
	if err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if reply != "a reply" {
		t.Fatalf("reply = %q, want %q", reply, "a reply")
	}
}

// TestReplyStreamNotBoundByRequestTimeout is a regression guard for a real
// bug found during live testing: a long-but-healthy generation (still
// producing chunks throughout) was being cut off by RequestTimeout even
// though it never went idle, because the fixed wall-clock deadline was
// applied uniformly to every call, streaming or not. A streaming call must
// only be bounded by its caller's ctx (main.go's stall watchdog, which
// resets on activity), never by RequestTimeout directly.
func TestReplyStreamNotBoundByRequestTimeout(t *testing.T) {
	fake := newFakeOllama(t, "a slow but healthy reply, delivered whole")
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   fake.URL,
		// Deliberately shorter than the fake server needs to respond --
		// if this were still applied to streaming calls, ReplyStream
		// would fail well before the reply completes.
		RequestTimeout: 10 * time.Millisecond,
	})

	var chunks []string
	reply, err := mgr.ReplyStream(context.Background(), 1, "hi", func(chunk string) {
		chunks = append(chunks, chunk)
		time.Sleep(5 * time.Millisecond) // simulate a real generation taking longer than RequestTimeout, in total, while still producing output
	})
	if err != nil {
		t.Fatalf("ReplyStream: %v (a streaming call must not be bound by RequestTimeout)", err)
	}
	if reply != "a slow but healthy reply, delivered whole" {
		t.Fatalf("reply = %q", reply)
	}
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks so the per-chunk delay actually exceeds RequestTimeout in aggregate, got %v", chunks)
	}
}

// TestReplyDoesNotTrustProviderSuccessWhenContextWasCancelled is a
// regression guard for a real bug found during live testing, traced to a
// dependency: langchaingo v0.1.14's Ollama stream() never checks its
// scanner for a read error after the loop that fills it, so a connection
// cancelled or dropped mid-stream is reported back as a *complete,
// successful* reply -- just truncated, with no error at all. reply() must
// not take that at face value: once genCtx itself reports being
// cancelled, that overrides whatever the provider claims, and (just as
// importantly) the truncated text must never be persisted into session
// history as if it were the model's real, complete answer.
func TestReplyDoesNotTrustProviderSuccessWhenContextWasCancelled(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		flusher, _ := w.(http.Flusher)
		json.NewEncoder(w).Encode(map[string]any{
			"model": "m", "created_at": "2024-01-01T00:00:00Z",
			"message": map[string]string{"role": "assistant", "content": "partial content, then the connection dies"},
			"done":    false,
		})
		if flusher != nil {
			flusher.Flush()
		}
		<-r.Context().Done() // never sends "done":true
	}))
	defer srv.Close()

	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   srv.URL,
	})

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(20 * time.Millisecond)
		cancel() // simulates main.go's stall watchdog firing
	}()

	_, err := mgr.ReplyStream(ctx, 1, "hi", func(string) {})
	if err == nil {
		t.Fatal("expected an error once the context is cancelled mid-stream, even though the (buggy) provider reports success")
	}

	sess, gErr := db.GetActiveSession(1)
	if gErr != nil {
		t.Fatalf("GetActiveSession: %v", gErr)
	}
	history, hErr := db.GetHistory(sess.ID, 10)
	if hErr != nil {
		t.Fatalf("GetHistory: %v", hErr)
	}
	if len(history) != 1 || history[0].Role != "user" {
		t.Fatalf("expected only the user's message persisted, not a truncated assistant reply: %+v", history)
	}
}

// TestReplySerializesConcurrentTurnsPerUser guards against interleaved
// history: process_update.go runs every Telegram update in its own
// goroutine, so two messages arriving close together for the same user
// used to both read GetHistory before either appended, corrupting the
// stored conversation order. reply() now holds a per-user lock across the
// whole turn, so concurrent calls must serialize into two intact
// [user, assistant] pairs, never interleaved.
func TestReplySerializesConcurrentTurnsPerUser(t *testing.T) {
	fake := newFakeOllama(t, "reply-A", "reply-B")
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   fake.URL,
	})

	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); mgr.Reply(context.Background(), 1, "message-1") }()
	go func() { defer wg.Done(); mgr.Reply(context.Background(), 1, "message-2") }()
	wg.Wait()

	sessions, err := mgr.ListSessions(1)
	if err != nil || len(sessions) != 1 {
		t.Fatalf("ListSessions: %v, %d sessions", err, len(sessions))
	}

	msgs, err := db.GetMessagesSince(sessions[0].ID, 0)
	if err != nil {
		t.Fatalf("GetMessagesSince: %v", err)
	}
	if len(msgs) != 4 {
		t.Fatalf("expected 4 messages (2 user + 2 assistant), got %d", len(msgs))
	}
	for i, m := range msgs {
		wantRole := "user"
		if i%2 == 1 {
			wantRole = "assistant"
		}
		if m.Role != wantRole {
			t.Fatalf("message %d: role = %q, want %q (history interleaved: %+v)", i, m.Role, wantRole, msgs)
		}
	}
}

// TestReplyLogsDebugTraceAndFailedFactRetrieval covers two of the new
// logging behaviors: (1) a normal turn logs debug-level entries the user
// receiving the debug log file needs to reconstruct the dialogue, and (2) a
// RelevantFacts failure -- which used to be silently dropped with a
// "log-worthy" comment and no actual log call -- now produces a warning.
func TestReplyLogsDebugTraceAndFailedFactRetrieval(t *testing.T) {
	fake := newFakeOllama(t, "a reply")
	db := openTestStore(t)

	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))

	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   fake.URL,
		Logger:          logger,
		GlobalMemory:    failingGlobalMemory{},
	})

	if _, err := mgr.Reply(context.Background(), 1, "hello there"); err != nil {
		t.Fatalf("Reply: %v", err)
	}

	logOutput := buf.String()
	for _, want := range []string{"user message received", "hello there", "dispatching to model", "assistant reply generated", "a reply"} {
		if !strings.Contains(logOutput, want) {
			t.Errorf("expected debug log to contain %q, got: %s", want, logOutput)
		}
	}
	if !strings.Contains(logOutput, "global memory retrieval failed") {
		t.Errorf("expected a warning for the failed RelevantFacts call, got: %s", logOutput)
	}
}

// failingGlobalMemory implements GlobalMemory with RelevantFacts always
// erroring, to exercise the new warning log without a full memory.Manager.
type failingGlobalMemory struct{}

func (failingGlobalMemory) RelevantFacts(ctx context.Context, userID int64, queryText string) ([]string, error) {
	return nil, errFakeRelevantFacts
}
func (failingGlobalMemory) Signal(userID, sessionID int64, kind memory.SignalKind) {}
func (failingGlobalMemory) SetSummarizationModel(userID int64, provider llm.ProviderName, model string) error {
	return nil
}
func (failingGlobalMemory) IsCompacting(userID int64) bool { return false }
func (failingGlobalMemory) CompactionStatus(userID int64) (int, int, error) {
	return 0, 0, nil
}
func (failingGlobalMemory) StartCompaction(ctx context.Context, userID int64) (int, int, error) {
	return 0, 0, nil
}

var errFakeRelevantFacts = errors.New("fake: relevant facts lookup failed")

// --- Tool loop integration tests ---
//
// fakeToolOllama serves /api/show (capability check) and /api/chat
// (native tool-calling wire format, matching llm/ollama_chat.go's
// request/response shapes) with a queue of canned responses, one per
// call, and records every decoded request body for assertions about what
// the tool loop actually sent.

type fakeToolOllama struct {
	*httptest.Server

	capabilities []string
	// chatDelay, if non-zero, is slept before answering every /api/chat
	// call -- simulating a slow-but-healthy single-shot generation (no
	// stall, just a model that takes a while), to distinguish "the request
	// respects its configured deadline" from "something shorter and
	// hidden cuts it off regardless."
	chatDelay time.Duration

	mu            sync.Mutex
	chatResponses []string
	chatRequests  []map[string]any
}

func newFakeToolOllama(t *testing.T, capabilities []string, chatResponses ...string) *fakeToolOllama {
	t.Helper()
	f := &fakeToolOllama{capabilities: capabilities, chatResponses: chatResponses}
	f.Server = httptest.NewServer(http.HandlerFunc(f.handle))
	t.Cleanup(f.Server.Close)
	return f
}

func (f *fakeToolOllama) handle(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/api/show":
		caps, _ := json.Marshal(f.capabilities)
		fmt.Fprintf(w, `{"capabilities":%s}`, caps)
	case "/api/chat":
		if f.chatDelay > 0 {
			select {
			case <-time.After(f.chatDelay):
			case <-r.Context().Done():
				return
			}
		}
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		json.Unmarshal(body, &req)

		f.mu.Lock()
		f.chatRequests = append(f.chatRequests, req)
		idx := len(f.chatRequests) - 1
		f.mu.Unlock()

		if idx >= len(f.chatResponses) {
			fmt.Fprint(w, `{"model":"m","message":{"role":"assistant","content":"(no more canned responses)"},"done":true}`+"\n")
			return
		}
		fmt.Fprint(w, f.chatResponses[idx]+"\n")
	default:
		http.NotFound(w, r)
	}
}

func (f *fakeToolOllama) requestAt(t *testing.T, i int) map[string]any {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	if i >= len(f.chatRequests) {
		t.Fatalf("expected at least %d /api/chat requests, got %d", i+1, len(f.chatRequests))
	}
	return f.chatRequests[i]
}

func toolCallResponse(toolName string, args map[string]any) string {
	argsJSON, _ := json.Marshal(args)
	return fmt.Sprintf(`{"model":"m","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":%q,"arguments":%s}}]},"done":true}`,
		toolName, argsJSON)
}

func plainResponse(content string) string {
	b, _ := json.Marshal(content)
	return fmt.Sprintf(`{"model":"m","message":{"role":"assistant","content":%s},"done":true}`, b)
}

// stubSearcher lets tests control exactly what the web_search tool
// "finds," so the tool result content flowing back into the second
// /api/chat request can be asserted precisely.
type stubSearcher struct {
	results []tools.SearchResult
}

func (s stubSearcher) Search(ctx context.Context, query string) ([]tools.SearchResult, error) {
	return s.results, nil
}

func TestReplyWithToolsPersistsOnlyFinalTextNoToolRows(t *testing.T) {
	fake := newFakeToolOllama(t, []string{"completion", "tools"},
		toolCallResponse("web_search", map[string]any{"query": "weather in paris"}),
		plainResponse("It's sunny in Paris, 22C."),
	)
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "tool-model",
		OllamaBaseURL:   fake.URL,
		Searcher:        stubSearcher{results: []tools.SearchResult{{Title: "Paris Weather", URL: "https://example.com", Content: "sunny, 22C"}}},
	})

	reply, err := mgr.Reply(context.Background(), 1, "what's the weather in paris?")
	if err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if reply != "It's sunny in Paris, 22C." {
		t.Fatalf("reply = %q", reply)
	}

	// Regression guard: tool-call/tool-result turns must never be
	// persisted -- only the original user text and the final assistant
	// text, exactly like a plain non-tool reply.
	sessions, err := mgr.ListSessions(1)
	if err != nil || len(sessions) != 1 {
		t.Fatalf("ListSessions: %v, %d sessions", err, len(sessions))
	}
	msgs, err := db.GetMessagesSince(sessions[0].ID, 0)
	if err != nil {
		t.Fatalf("GetMessagesSince: %v", err)
	}
	if len(msgs) != 2 {
		t.Fatalf("expected exactly 2 persisted messages (user + final assistant), got %d: %+v", len(msgs), msgs)
	}
	if msgs[0].Role != "user" || msgs[1].Role != "assistant" {
		t.Fatalf("unexpected roles: %+v", msgs)
	}
	if msgs[1].Content != "It's sunny in Paris, 22C." {
		t.Fatalf("persisted assistant content = %q", msgs[1].Content)
	}

	// The second /api/chat call must carry the tool result back as a
	// role:"tool" message with the actual search result content.
	secondReq := fake.requestAt(t, 1)
	msgsSent, _ := secondReq["messages"].([]any)
	foundToolResult := false
	for _, m := range msgsSent {
		mm, _ := m.(map[string]any)
		if mm["role"] == "tool" {
			foundToolResult = true
			content, _ := mm["content"].(string)
			if !strings.Contains(content, "sunny, 22C") {
				t.Fatalf("tool result message missing the search content: %+v", mm)
			}
		}
	}
	if !foundToolResult {
		t.Fatalf("expected a role:tool message in the second request, got: %+v", msgsSent)
	}
}

func TestReplyMaxToolIterationsForcesTextOnlyFinalCall(t *testing.T) {
	// Five tool-call rounds (exhausting maxToolIterations), then a sixth
	// response that's plain text -- simulating a real model that, once no
	// tools are offered on the forced final call, answers in prose instead
	// of hanging or erroring.
	fake := newFakeToolOllama(t, []string{"completion", "tools"},
		toolCallResponse("web_search", map[string]any{"query": "q1"}),
		toolCallResponse("web_search", map[string]any{"query": "q2"}),
		toolCallResponse("web_search", map[string]any{"query": "q3"}),
		toolCallResponse("web_search", map[string]any{"query": "q4"}),
		toolCallResponse("web_search", map[string]any{"query": "q5"}),
		plainResponse("Here's what I found after several searches."),
	)
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "tool-model",
		OllamaBaseURL:   fake.URL,
		Searcher:        stubSearcher{results: []tools.SearchResult{{Title: "x", URL: "https://x", Content: "some result"}}},
	})

	done := make(chan struct{})
	var reply string
	var err error
	go func() {
		reply, err = mgr.Reply(context.Background(), 1, "keep searching until you're sure")
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("Reply did not return -- maxToolIterations isn't bounding the loop")
	}

	if err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if reply == "" {
		t.Fatal("expected a non-empty final reply once the iteration cap is hit")
	}
	if reply != "Here's what I found after several searches." {
		t.Fatalf("reply = %q", reply)
	}

	// Exactly 6 calls: 5 tool-offering rounds + 1 forced tools-free round.
	fake.mu.Lock()
	callCount := len(fake.chatRequests)
	fake.mu.Unlock()
	if callCount != 6 {
		t.Fatalf("expected 6 /api/chat calls (5 tool rounds + 1 forced final), got %d", callCount)
	}

	// The final call must have offered no tools.
	finalReq := fake.requestAt(t, 5)
	if toolsField, ok := finalReq["tools"]; ok && toolsField != nil {
		if arr, isArr := toolsField.([]any); !isArr || len(arr) != 0 {
			t.Fatalf("expected the forced final call to omit tools, got: %v", toolsField)
		}
	}
}

func TestReplyModelWithoutToolsCapabilityUsesPlainPath(t *testing.T) {
	// No "tools" in capabilities -- the model must be chatted with exactly
	// as before tool support existed, never offered tools.
	fake := newFakeToolOllama(t, []string{"completion"}, plainResponse("just a plain reply"))
	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "no-tools-model",
		OllamaBaseURL:   fake.URL,
		Searcher:        stubSearcher{results: []tools.SearchResult{{Title: "x", URL: "https://x", Content: "y"}}},
	})

	reply, err := mgr.Reply(context.Background(), 1, "hello")
	if err != nil {
		t.Fatalf("Reply: %v", err)
	}
	if reply != "just a plain reply" {
		t.Fatalf("reply = %q", reply)
	}

	req := fake.requestAt(t, 0)
	if toolsField, ok := req["tools"]; ok && toolsField != nil {
		t.Fatalf("expected no tools field sent to a non-tool-capable model, got: %v", toolsField)
	}
}

// TestReplyToolCapableModelRespectsFullRequestTimeoutNotAShorterHiddenOne
// is a regression guard for a real bug found during live testing: a
// tool-capable model that made zero tool calls (a plain, healthy,
// single-shot generation -- e.g. a long essay) was being cut off after 3
// minutes regardless of Config.RequestTimeout, because runWithTools used
// to wrap its context in its own fixed 3-minute sub-timeout on top of the
// caller's already-correct deadline. A slow-but-healthy response that
// exceeds what that old hardcoded value would have allowed, but is still
// within the configured RequestTimeout, must now succeed.
func TestReplyToolCapableModelRespectsFullRequestTimeoutNotAShorterHiddenOne(t *testing.T) {
	const simulatedGenerationTime = 150 * time.Millisecond
	fake := newFakeToolOllama(t, []string{"completion", "tools"}, plainResponse("a healthy, if slow, answer"))
	fake.chatDelay = simulatedGenerationTime

	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "tool-model",
		OllamaBaseURL:   fake.URL,
		// Comfortably longer than the delay above, and -- this is the
		// point of the test -- longer than the old hardcoded 3-minute
		// tool-loop sub-timeout would have mattered for, since that
		// constant no longer exists at all: this call must be bounded by
		// RequestTimeout alone, whatever value it's given.
		RequestTimeout: time.Second,
	})

	reply, err := mgr.Reply(context.Background(), 1, "write me something long")
	if err != nil {
		t.Fatalf("Reply: %v (a tool-capable model must not be held to a stricter deadline than Config.RequestTimeout)", err)
	}
	if reply != "a healthy, if slow, answer" {
		t.Fatalf("reply = %q", reply)
	}
}

// TestReplyToolCapableModelStillBoundByRequestTimeout confirms the other
// direction: a tool-capable model is still bound by Config.RequestTimeout
// -- the fix above must not have accidentally made tool-loop calls
// unbounded.
func TestReplyToolCapableModelStillBoundByRequestTimeout(t *testing.T) {
	fake := newFakeToolOllama(t, []string{"completion", "tools"}, plainResponse("should never arrive in time"))
	fake.chatDelay = 200 * time.Millisecond

	db := openTestStore(t)
	mgr := NewManager(db, Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "tool-model",
		OllamaBaseURL:   fake.URL,
		RequestTimeout:  20 * time.Millisecond,
	})

	if _, err := mgr.Reply(context.Background(), 1, "hi"); err == nil {
		t.Fatal("expected an error once RequestTimeout elapses, even for a tool-capable model")
	}
}
