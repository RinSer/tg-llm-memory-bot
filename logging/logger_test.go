package logging

import (
	"bytes"
	"log"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// resetStdlibLog restores the stdlib log package's default output after a
// test redirects it via Setup, so later tests (and other packages sharing
// the same process) aren't left writing into a closed file.
func resetStdlibLog(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		log.SetOutput(os.Stderr)
		log.SetFlags(log.LstdFlags)
	})
}

func TestSetupRoutesInfoAndErrorByLevel(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	logger, closer, err := Setup(Config{Enabled: true, Dir: dir, Level: slog.LevelInfo}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	logger.Info("an info line", "key", "value")
	logger.Warn("a warning line")
	logger.Error("an error line")

	stdio, err := os.ReadFile(StdioLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile stdio log: %v", err)
	}
	errLog, err := os.ReadFile(ErrLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile err log: %v", err)
	}

	if !strings.Contains(string(stdio), "an info line") {
		t.Errorf("stdio log missing the info line, got: %q", stdio)
	}
	if strings.Contains(string(stdio), "a warning line") || strings.Contains(string(stdio), "an error line") {
		t.Errorf("stdio log should not contain warn/error lines, got: %q", stdio)
	}
	if !strings.Contains(string(errLog), "a warning line") || !strings.Contains(string(errLog), "an error line") {
		t.Errorf("err log missing warn/error lines, got: %q", errLog)
	}
	if strings.Contains(string(errLog), "an info line") {
		t.Errorf("err log should not contain the info line, got: %q", errLog)
	}
}

func TestSetupCapturesStdlibLogIntoErrorSink(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	_, closer, err := Setup(Config{Enabled: true, Dir: dir, Level: slog.LevelInfo}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	// This is the point of Setup: every existing log.Println/log.Printf
	// call site across the codebase, unmodified, ends up in the error
	// sink once Setup has run.
	log.Println("a plain stdlib log line")

	errLog, err := os.ReadFile(ErrLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile err log: %v", err)
	}
	if !strings.Contains(string(errLog), "a plain stdlib log line") {
		t.Fatalf("err log missing the stdlib log.Println output, got: %q", errLog)
	}
	if !strings.Contains(termErr.String(), "a plain stdlib log line") {
		t.Fatalf("terminal stderr missing the stdlib log.Println output, got: %q", termErr.String())
	}

	// The whole point of not calling slog.SetDefault: the stdlib log
	// output must not leak into the stdio (non-error) sink.
	stdio, err := os.ReadFile(StdioLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile stdio log: %v", err)
	}
	if strings.Contains(string(stdio), "a plain stdlib log line") {
		t.Fatalf("stdlib log line leaked into the stdio sink: %q", stdio)
	}
}

func TestSetupDoesNotInstallASlogDefault(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	before := slog.Default()
	_, closer, err := Setup(Config{Enabled: true, Dir: dir}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	if slog.Default() != before {
		t.Fatalf("Setup must not call slog.SetDefault -- doing so silently breaks the log.SetOutput redirect above it")
	}
}

func TestSetupAlsoWritesToTerminalWriters(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	logger, closer, err := Setup(Config{Enabled: true, Dir: dir, Level: slog.LevelInfo}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	logger.Info("goes to stdout too")
	logger.Error("goes to stderr too")

	if !strings.Contains(termOut.String(), "goes to stdout too") {
		t.Errorf("terminal stdout missing the info line, got: %q", termOut.String())
	}
	if !strings.Contains(termErr.String(), "goes to stderr too") {
		t.Errorf("terminal stderr missing the error line, got: %q", termErr.String())
	}
}

func TestSetupDisabledSkipsFilesButKeepsTerminalOutput(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	logger, closer, err := Setup(Config{Enabled: false, Dir: dir}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	logger.Info("info, no files")
	logger.Error("error, no files")

	if _, err := os.Stat(StdioLogPath(dir)); !os.IsNotExist(err) {
		t.Fatalf("expected no stdio log file to be created, stat err = %v", err)
	}
	if _, err := os.Stat(ErrLogPath(dir)); !os.IsNotExist(err) {
		t.Fatalf("expected no err log file to be created, stat err = %v", err)
	}
	if !strings.Contains(termOut.String(), "info, no files") {
		t.Errorf("expected the info line on the terminal writer regardless, got: %q", termOut.String())
	}
	if !strings.Contains(termErr.String(), "error, no files") {
		t.Errorf("expected the error line on the terminal writer regardless, got: %q", termErr.String())
	}
}

func TestSetupDebugLevelIncludesDebugMessages(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	logger, closer, err := Setup(Config{Enabled: true, Dir: dir, Level: slog.LevelDebug}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	logger.Debug("a full prompt dump", "prompt", "the entire conversation history")

	stdio, err := os.ReadFile(StdioLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile stdio log: %v", err)
	}
	if !strings.Contains(string(stdio), "the entire conversation history") {
		t.Fatalf("expected debug-level content at slog.LevelDebug, got: %q", stdio)
	}
}

func TestSetupInfoLevelExcludesDebugMessages(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	logger, closer, err := Setup(Config{Enabled: true, Dir: dir, Level: slog.LevelInfo}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	logger.Debug("should not appear", "prompt", "full conversation dump")

	stdio, err := os.ReadFile(StdioLogPath(dir))
	if err != nil {
		t.Fatalf("ReadFile stdio log: %v", err)
	}
	if strings.Contains(string(stdio), "full conversation dump") {
		t.Fatalf("debug content leaked at Info level: %q", stdio)
	}
}

func TestSetupCreatesBackupSubdir(t *testing.T) {
	resetStdlibLog(t)
	dir := t.TempDir()
	var termOut, termErr bytes.Buffer

	_, closer, err := Setup(Config{Enabled: true, Dir: dir}, &termOut, &termErr)
	if err != nil {
		t.Fatalf("Setup: %v", err)
	}
	defer closer.Close()

	if info, err := os.Stat(filepath.Join(dir, "logs")); err != nil || !info.IsDir() {
		t.Fatalf("expected a logs/ subfolder under %s, stat: %v", dir, err)
	}
}
