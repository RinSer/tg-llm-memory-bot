package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/session"
	"github.com/RinSer/tg-llm-memory-bot/store"
	"github.com/RinSer/tg-llm-memory-bot/telegram"
	"github.com/go-telegram/bot"
	"github.com/go-telegram/bot/models"
)

// fakeTelegramAPI plays api.telegram.org for main_test.go: a real *bot.Bot
// is pointed at it via bot.WithServerURL, exercising the actual wire
// format instead of a mocked interface -- same approach as
// telegram/sender_test.go, duplicated here rather than imported since it's
// a test-only fixture of a different package.
type fakeTelegramAPI struct {
	mu          sync.Mutex
	sends       []string
	edits       []string
	sendMarkups []string // reply_markup field of every sendMessage call, parallel to sends

	// fileContent is served for a downloaded document's body.
	fileContent string
}

func (f *fakeTelegramAPI) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var text, markup string
		if err := r.ParseMultipartForm(1 << 20); err == nil {
			text = r.FormValue("text")
			markup = r.FormValue("reply_markup")
		}
		switch {
		case strings.Contains(r.URL.Path, "/sendMessage"):
			f.mu.Lock()
			f.sends = append(f.sends, text)
			f.sendMarkups = append(f.sendMarkups, markup)
			id := len(f.sends)
			f.mu.Unlock()
			fmt.Fprintf(w, `{"ok":true,"result":{"message_id":%d,"date":0,"chat":{"id":1,"type":"private"}}}`, id)
		case strings.Contains(r.URL.Path, "/editMessageText"):
			f.mu.Lock()
			f.edits = append(f.edits, text)
			f.mu.Unlock()
			fmt.Fprint(w, `{"ok":true,"result":{"message_id":1,"date":0,"chat":{"id":1,"type":"private"}}}`)
		case strings.Contains(r.URL.Path, "/getFile"):
			fmt.Fprint(w, `{"ok":true,"result":{"file_id":"abc","file_unique_id":"u1","file_size":18,"file_path":"documents/file_1.txt"}}`)
		case strings.Contains(r.URL.Path, "/file/bot"):
			w.Write([]byte(f.fileContent))
		default:
			fmt.Fprint(w, `{"ok":true,"result":true}`)
		}
	}
}

func (f *fakeTelegramAPI) lastEdit() string {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.edits) == 0 {
		return ""
	}
	return f.edits[len(f.edits)-1]
}

func (f *fakeTelegramAPI) sendCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.sends)
}

func newTestBotAndSender(t *testing.T) (*bot.Bot, *telegram.Sender, *fakeTelegramAPI) {
	t.Helper()
	ft := &fakeTelegramAPI{}
	srv := httptest.NewServer(ft.handler())
	t.Cleanup(srv.Close)

	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	sender := telegram.NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))
	return b, sender, ft
}

// fakeOllamaChat is a minimal /api/chat stand-in for main_test.go's
// chatHandler tests -- llm.New(ollama, baseURL) just needs a URL, so this
// doesn't need to be the full fixture session/manager_test.go uses.
type fakeOllamaChat struct {
	reply string
	block chan struct{} // non-nil: never responds until closed
}

func (f *fakeOllamaChat) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if f.block != nil {
			<-f.block
		}
		var req struct {
			Model string `json:"model"`
		}
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &req)
		line := map[string]any{
			"model":      req.Model,
			"created_at": "2024-01-01T00:00:00Z",
			"message":    map[string]string{"role": "assistant", "content": f.reply},
			"done":       true,
		}
		json.NewEncoder(w).Encode(line)
	}
}

func newTestUpdate(userID, chatID int64, text string) *models.Update {
	return &models.Update{
		Message: &models.Message{
			Text: text,
			Chat: models.Chat{ID: chatID, Type: "private"},
			From: &models.User{ID: userID},
		},
	}
}

func TestChatHandlerRejectsSlashCommands(t *testing.T) {
	fakeLLM := &fakeOllamaChat{reply: "should never be sent"}
	llmSrv := httptest.NewServer(fakeLLM.handler())
	defer llmSrv.Close()

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   llmSrv.URL,
	})

	b, sender, ft := newTestBotAndSender(t)
	chat := &chatHandler{manager: manager, sender: sender}

	update := newTestUpdate(1, 1, "/frobnicate")
	chat.Handle(context.Background(), b, update)

	if ft.sendCount() != 1 {
		t.Fatalf("expected exactly one message sent, got %d", ft.sendCount())
	}
	ft.mu.Lock()
	got := ft.sends[0]
	ft.mu.Unlock()
	if !strings.Contains(got, "Unknown command") {
		t.Fatalf("expected an 'Unknown command' reply, got %q", got)
	}
}

func TestChatHandlerSendsFinalReplyViaPlaceholderEdit(t *testing.T) {
	fakeLLM := &fakeOllamaChat{reply: "hello from the model"}
	llmSrv := httptest.NewServer(fakeLLM.handler())
	defer llmSrv.Close()

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   llmSrv.URL,
	})

	b, sender, ft := newTestBotAndSender(t)
	chat := &chatHandler{manager: manager, sender: sender, stallTimeout: time.Second}

	update := newTestUpdate(1, 1, "hi there")
	chat.Handle(context.Background(), b, update)

	if !strings.Contains(ft.lastEdit(), "hello from the model") {
		t.Fatalf("expected the final edit to contain the model's reply, got %q", ft.lastEdit())
	}
}

func TestChatHandlerStallProducesFriendlyMessageAndStops(t *testing.T) {
	fakeLLM := &fakeOllamaChat{reply: "never seen", block: make(chan struct{})}
	llmSrv := httptest.NewServer(fakeLLM.handler())
	// Unblock the handler on cleanup so the httptest server can shut down
	// without hanging (Close waits for outstanding requests).
	t.Cleanup(llmSrv.Close)
	t.Cleanup(func() { close(fakeLLM.block) })

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   llmSrv.URL,
	})

	b, sender, ft := newTestBotAndSender(t)
	chat := &chatHandler{manager: manager, sender: sender, stallTimeout: 20 * time.Millisecond}

	update := newTestUpdate(1, 1, "hi there")

	done := make(chan struct{})
	go func() {
		chat.Handle(context.Background(), b, update)
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatalf("chatHandler.Handle did not return -- the stall watchdog isn't unblocking generation")
	}

	if !strings.Contains(ft.lastEdit(), "stopped responding") {
		t.Fatalf("expected a stall-timeout message, got %q", ft.lastEdit())
	}
}

func TestTruncateForDisplay(t *testing.T) {
	short := "a short error"
	if got := truncateForDisplay(short); got != short {
		t.Fatalf("short string should pass through unchanged, got %q", got)
	}

	long := strings.Repeat("x", maxDisplayedErrorRunes+100)
	got := truncateForDisplay(long)
	gotRunes := []rune(got)
	// +1 for the trailing ellipsis rune appended on truncation.
	if len(gotRunes) != maxDisplayedErrorRunes+1 {
		t.Fatalf("truncated length = %d, want %d", len(gotRunes), maxDisplayedErrorRunes+1)
	}
	if !strings.HasSuffix(got, "…") {
		t.Fatalf("expected a truncation marker, got suffix %q", got[len(got)-10:])
	}
}

func TestGetEnvDuration(t *testing.T) {
	t.Setenv("TEST_DURATION_VAR", "45s")
	if got := getEnvDuration("TEST_DURATION_VAR", time.Minute); got != 45*time.Second {
		t.Fatalf("got %v, want 45s", got)
	}

	if got := getEnvDuration("TEST_DURATION_VAR_UNSET", 7*time.Minute); got != 7*time.Minute {
		t.Fatalf("got %v, want fallback 7m", got)
	}
}

func TestRecoverMiddlewareCatchesPanicAndKeepsServing(t *testing.T) {
	_, sender, ft := newTestBotAndSender(t)

	panicking := func(ctx context.Context, b *bot.Bot, update *models.Update) {
		panic("boom")
	}
	wrapped := recoverMiddleware(sender)(panicking)

	update := newTestUpdate(1, 1, "hi")

	// The call must return normally (no propagated panic) and the user
	// must get a real message instead of the connection just going quiet.
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("panic escaped recoverMiddleware: %v", r)
			}
		}()
		wrapped(context.Background(), nil, update)
	}()

	if ft.sendCount() != 1 {
		t.Fatalf("expected a generic error message to be sent, got %d sends", ft.sendCount())
	}
}

func newTestUpdateWithDocument(userID, chatID int64, fileID, fileName, mimeType string, fileSize int64) *models.Update {
	return &models.Update{
		Message: &models.Message{
			Chat: models.Chat{ID: chatID, Type: "private"},
			From: &models.User{ID: userID},
			Document: &models.Document{
				FileID:   fileID,
				FileName: fileName,
				MimeType: mimeType,
				FileSize: fileSize,
			},
		},
	}
}

func newTestUpdateWithDocumentAndCaption(userID, chatID int64, fileID, fileName, mimeType string, fileSize int64, caption string) *models.Update {
	update := newTestUpdateWithDocument(userID, chatID, fileID, fileName, mimeType, fileSize)
	update.Message.Caption = caption
	return update
}

func TestChatHandlerRegistersUploadedAttachment(t *testing.T) {
	ft := &fakeTelegramAPI{fileContent: "hello file content"}
	srv := httptest.NewServer(ft.handler())
	defer srv.Close()
	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	sender := telegram.NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{DefaultProvider: llm.ProviderOllama, DefaultModel: "m"})

	dir := t.TempDir()
	chat := &chatHandler{manager: manager, sender: sender, attachmentsDir: dir}

	update := newTestUpdateWithDocument(1, 1, "abc", "notes.txt", "text/plain", 18)
	chat.Handle(context.Background(), b, update)

	if ft.sendCount() != 1 {
		t.Fatalf("expected exactly one confirmation message, got %d", ft.sendCount())
	}
	ft.mu.Lock()
	confirmation := ft.sends[0]
	ft.mu.Unlock()
	if !strings.Contains(confirmation, "Got it") || !strings.Contains(confirmation, "notes.txt") {
		t.Fatalf("expected a confirmation mentioning the file, got %q", confirmation)
	}

	sessions, err := manager.ListSessions(1)
	if err != nil || len(sessions) != 1 {
		t.Fatalf("ListSessions: %v, %d sessions", err, len(sessions))
	}
	path, fileName, mimeType, err := db.GetAttachment(1, sessions[0].ID, 1)
	if err != nil {
		t.Fatalf("GetAttachment: %v", err)
	}
	if fileName != "notes.txt" || mimeType != "text/plain" {
		t.Fatalf("attachment metadata = (%q, %q)", fileName, mimeType)
	}
	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile downloaded attachment: %v", err)
	}
	if string(content) != "hello file content" {
		t.Fatalf("downloaded content = %q", content)
	}
	if !strings.HasPrefix(path, dir) {
		t.Fatalf("expected the file to live under %s, got %s", dir, path)
	}
}

func TestChatHandlerRejectsOversizedAttachment(t *testing.T) {
	ft := &fakeTelegramAPI{}
	srv := httptest.NewServer(ft.handler())
	defer srv.Close()
	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	sender := telegram.NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{DefaultProvider: llm.ProviderOllama, DefaultModel: "m"})

	chat := &chatHandler{manager: manager, sender: sender, attachmentsDir: t.TempDir()}

	update := newTestUpdateWithDocument(1, 1, "abc", "huge.zip", "application/zip", maxAttachmentBytes+1)
	chat.Handle(context.Background(), b, update)

	if ft.sendCount() != 1 {
		t.Fatalf("expected exactly one rejection message, got %d", ft.sendCount())
	}
	ft.mu.Lock()
	msg := ft.sends[0]
	ft.mu.Unlock()
	if !strings.Contains(msg, "too large") {
		t.Fatalf("expected a 'too large' rejection, got %q", msg)
	}

	sessions, _ := manager.ListSessions(1)
	if len(sessions) != 0 {
		t.Fatalf("expected no session/attachment created for a rejected upload, got %d sessions", len(sessions))
	}
}

func TestSanitizeFileNameStripsPathComponents(t *testing.T) {
	cases := map[string]string{
		"notes.txt":         "notes.txt",
		"../../etc/passwd":  "passwd",
		"a/b/c.txt":         "c.txt",
		"weird\x00name.txt": "weirdname.txt",
		"":                  "file",
	}
	for input, want := range cases {
		if got := sanitizeFileName(input); got != want {
			t.Errorf("sanitizeFileName(%q) = %q, want %q", input, got, want)
		}
	}
}

// fakeStreamThenStallOllama writes some real streamed content immediately
// (flushed), then blocks forever -- simulating a connection that dies
// mid-generation after producing a genuine partial reply, as opposed to
// fakeOllamaChat's block-before-any-output case.
type fakeStreamThenStallOllama struct {
	partial string
}

func (f *fakeStreamThenStallOllama) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		flusher, _ := w.(http.Flusher)
		enc := json.NewEncoder(w)
		enc.Encode(map[string]any{
			"model": "m", "created_at": "2024-01-01T00:00:00Z",
			"message": map[string]string{"role": "assistant", "content": f.partial},
			"done":    false,
		})
		if flusher != nil {
			flusher.Flush()
		}
		<-r.Context().Done() // never sends "done":true -- the client must time out
	}
}

// TestChatHandlerPreservesPartialContentOnStallInsteadOfDiscardingIt is a
// regression guard for a real bug found during live testing: a long,
// mostly-successful generation that stalled near the very end used to have
// its entire visible output replaced by a short error message, discarding
// everything the model had already produced and the user had already been
// watching stream in. The partial content must survive, with the error
// noted after it, not instead of it.
func TestChatHandlerPreservesPartialContentOnStallInsteadOfDiscardingIt(t *testing.T) {
	fakeLLM := &fakeStreamThenStallOllama{partial: "This is the real content the model already produced before dying."}
	llmSrv := httptest.NewServer(fakeLLM.handler())
	defer llmSrv.Close()

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   llmSrv.URL,
	})

	b, sender, ft := newTestBotAndSender(t)
	chat := &chatHandler{manager: manager, sender: sender, stallTimeout: 20 * time.Millisecond}

	update := newTestUpdate(1, 1, "hi there")
	done := make(chan struct{})
	go func() {
		chat.Handle(context.Background(), b, update)
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("chatHandler.Handle did not return")
	}

	final := ft.lastEdit()
	if !strings.Contains(final, "This is the real content the model already produced before dying.") {
		t.Fatalf("expected the partial content to be preserved in the final message, got %q", final)
	}
	if !strings.Contains(final, "stopped responding") {
		t.Fatalf("expected the stall error note appended after the partial content, got %q", final)
	}
}

func newTestCommandUpdate(userID, chatID int64, text string) *models.Update {
	return &models.Update{
		Message: &models.Message{
			Text: text,
			Chat: models.Chat{ID: chatID, Type: "private"},
			From: &models.User{ID: userID},
		},
	}
}

// TestStartCommandShowsGreetingAndProviderPicker guards the new /start
// handler: Telegram clients offer /start by default before a user has
// interacted with the bot at all, so it must be handled explicitly rather
// than falling through to the "Unknown command" rejection every other
// unrecognized slash-command gets. It should greet the user and reuse the
// exact same provider/model picker flow as /model (same callback-data
// prefix), not a separate, parallel implementation.
func TestStartCommandShowsGreetingAndProviderPicker(t *testing.T) {
	_, sender, ft := newTestBotAndSender(t)
	handler := pickerStartHandler(modelPickerCfg, "Well hello there! Please chose the LLM model:", sender)

	update := newTestCommandUpdate(1, 1, "/start")
	handler(context.Background(), nil, update)

	if ft.sendCount() != 1 {
		t.Fatalf("expected exactly one message sent, got %d", ft.sendCount())
	}
	ft.mu.Lock()
	text := ft.sends[0]
	markup := ft.sendMarkups[0]
	ft.mu.Unlock()

	if text != "Well hello there! Please chose the LLM model:" {
		t.Fatalf("greeting text = %q", text)
	}
	if !strings.Contains(markup, modelPickerCfg.providerPrefix+"ollama") || !strings.Contains(markup, modelPickerCfg.providerPrefix+"openai") {
		t.Fatalf("expected provider buttons using modelPickerCfg's own callback prefix (%q), got %q", modelPickerCfg.providerPrefix, markup)
	}
}

// TestModelCommandPromptUnchangedByStartRefactor is a regression guard:
// pickerStartHandler gained a prompt parameter to support /start's
// greeting, and /model's own "Choose a provider:" prompt must be
// unaffected.
func TestModelCommandPromptUnchangedByStartRefactor(t *testing.T) {
	_, sender, ft := newTestBotAndSender(t)
	handler := pickerStartHandler(modelPickerCfg, "Choose a provider:", sender)

	update := newTestCommandUpdate(1, 1, "/model")
	handler(context.Background(), nil, update)

	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.sends) != 1 || ft.sends[0] != "Choose a provider:" {
		t.Fatalf("expected /model's prompt unchanged, got %#v", ft.sends)
	}
}

// TestChatHandlerAnswersDocumentCaptionImmediately guards the requested
// behavior: a file uploaded with a caption asking a question must be
// answered right away, in the same turn, rather than only registering
// the attachment and waiting for a separate follow-up message.
func TestChatHandlerAnswersDocumentCaptionImmediately(t *testing.T) {
	fakeLLM := &fakeOllamaChat{reply: "The file contains a shopping list."}
	llmSrv := httptest.NewServer(fakeLLM.handler())
	defer llmSrv.Close()

	ft := &fakeTelegramAPI{fileContent: "milk, eggs, bread"}
	srv := httptest.NewServer(ft.handler())
	defer srv.Close()
	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	sender := telegram.NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{
		DefaultProvider: llm.ProviderOllama,
		DefaultModel:    "test-model",
		OllamaBaseURL:   llmSrv.URL,
	})

	chat := &chatHandler{manager: manager, sender: sender, stallTimeout: time.Second, attachmentsDir: t.TempDir()}

	update := newTestUpdateWithDocumentAndCaption(1, 1, "abc", "list.txt", "text/plain", 18, "What's in this file?")
	chat.Handle(context.Background(), b, update)

	// No standalone "Got it" confirmation -- the chat reply itself is the
	// acknowledgment.
	ft.mu.Lock()
	sends := append([]string(nil), ft.sends...)
	ft.mu.Unlock()
	for _, s := range sends {
		if strings.Contains(s, "Got it") {
			t.Fatalf("expected no separate confirmation message when a caption is present, got a send: %q", s)
		}
	}

	if !strings.Contains(ft.lastEdit(), "shopping list") {
		t.Fatalf("expected the model's answer to the caption question in the final edit, got %q", ft.lastEdit())
	}

	// The attachment must still have been registered, caption or not.
	sessions, err := manager.ListSessions(1)
	if err != nil || len(sessions) != 1 {
		t.Fatalf("ListSessions: %v, %d sessions", err, len(sessions))
	}
	if _, _, _, err := db.GetAttachment(1, sessions[0].ID, 1); err != nil {
		t.Fatalf("expected the attachment to be registered: %v", err)
	}
}

// TestChatHandlerUncaptionedDocumentStillSendsConfirmation is a
// regression guard: a plain upload with no caption must keep sending the
// "Got it" confirmation, not silently do nothing.
func TestChatHandlerUncaptionedDocumentStillSendsConfirmation(t *testing.T) {
	ft := &fakeTelegramAPI{fileContent: "hello file content"}
	srv := httptest.NewServer(ft.handler())
	defer srv.Close()
	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	sender := telegram.NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))

	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	manager := session.NewManager(db, session.Config{DefaultProvider: llm.ProviderOllama, DefaultModel: "m"})

	chat := &chatHandler{manager: manager, sender: sender, attachmentsDir: t.TempDir()}
	update := newTestUpdateWithDocument(1, 1, "abc", "notes.txt", "text/plain", 18)
	chat.Handle(context.Background(), b, update)

	if ft.sendCount() != 1 {
		t.Fatalf("expected exactly one confirmation message, got %d", ft.sendCount())
	}
	ft.mu.Lock()
	got := ft.sends[0]
	ft.mu.Unlock()
	if !strings.Contains(got, "Got it") {
		t.Fatalf("expected the 'Got it' confirmation for an uncaptioned upload, got %q", got)
	}
}
