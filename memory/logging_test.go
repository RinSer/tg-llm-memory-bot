package memory

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/store"
)

// newTestManagerWithLogger is like newTestManager but with a Logger
// injected, for tests asserting on this package's own log output rather
// than its summarization/embedding behavior.
func newTestManagerWithLogger(t *testing.T, fake *fakeOllama, logger *slog.Logger) (*Manager, *store.Store) {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { db.Close() })

	m, err := New(Config{
		Store:                        db,
		Embedding:                    llm.Config{Name: llm.ProviderOllama, Model: "embed", BaseURL: fake.URL},
		MessageThreshold:             2,
		TopK:                         10,
		MinSimilarity:                0.5,
		MaxRows:                      1000,
		DefaultSummarizationProvider: llm.ProviderOllama,
		DefaultSummarizationModel:    "sum",
		OllamaBaseURL:                fake.URL,
		Logger:                       logger,
	})
	if err != nil {
		t.Fatalf("memory.New: %v", err)
	}
	m.available = true
	return m, db
}

// TestSuccessfulSummarizationLogsAtInfoNotWarn is a regression guard for a
// real bug found during live testing: this package's own logging used to
// go through the stdlib `log` package (m.logf), which main.go's
// logging.Setup blanket-redirects to the error sink -- so even a routine,
// successful "saved N facts" message landed in bot.err.log as if it were
// a failure. It must log at info level (and land in bot.log, not
// bot.err.log, once routed through logging.Setup's routingHandler).
func TestSuccessfulSummarizationLogsAtInfoNotWarn(t *testing.T) {
	fake := newFakeOllama(t)
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	m, db := newTestManagerWithLogger(t, fake, logger)
	const userID = int64(1)
	seedSession(t, db, userID, "m1", "m2")

	m.processUser(context.Background(), userID, SignalManual)

	out := buf.String()
	if !strings.Contains(out, "saved") || !strings.Contains(out, "fact") {
		t.Fatalf("expected a 'saved N facts' log line, got: %s", out)
	}
	if !strings.Contains(out, "level=INFO") {
		t.Fatalf("expected the successful save to log at INFO level, got: %s", out)
	}
	if strings.Contains(out, "level=WARN") || strings.Contains(out, "level=ERROR") {
		t.Fatalf("a successful summarization must not log at warn/error level, got: %s", out)
	}
}

// TestFailedSummarizationLogsAtWarn confirms the other half: a genuine
// failure (the underlying chat call erroring) must still log at warn
// level, so it correctly lands in bot.err.log.
func TestFailedSummarizationLogsAtWarn(t *testing.T) {
	fake := newFakeOllama(t)
	fake.failChat = true
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	m, db := newTestManagerWithLogger(t, fake, logger)
	const userID = int64(1)
	seedSession(t, db, userID, "m1", "m2")

	m.processUser(context.Background(), userID, SignalManual)

	out := buf.String()
	if !strings.Contains(out, "level=WARN") {
		t.Fatalf("expected the summarization failure to log at WARN level, got: %s", out)
	}
}

// TestNewDefaultsToADiscardingLoggerWhenNil confirms Config.Logger being
// left unset (as every other test in this package does) doesn't panic --
// New must install a safe default, matching session.NewManager's pattern.
func TestNewDefaultsToADiscardingLoggerWhenNil(t *testing.T) {
	fake := newFakeOllama(t)
	m, db := newTestManager(t, fake, 1000, nil)
	const userID = int64(1)
	seedSession(t, db, userID, "m1", "m2")

	// Must not panic despite no Logger having been configured.
	m.processUser(context.Background(), userID, SignalManual)
}
