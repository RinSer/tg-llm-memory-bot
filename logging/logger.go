package logging

import (
	"context"
	"fmt"
	"io"
	"log"
	"log/slog"
	"path/filepath"
)

// DefaultMaxBytes/DefaultMaxBackups are the rotation defaults: 25MB per
// file, keeping the last 5 rotated copies of each.
const (
	DefaultMaxBytes   int64 = 25 << 20
	DefaultMaxBackups       = 5

	stdioLogName = "bot.log"
	errLogName   = "bot.err.log"
	backupSubdir = "logs"
)

// Config controls where and how much this package logs. The zero value is
// usable: file logging disabled, slog.LevelInfo, terminal only.
type Config struct {
	// Enabled turns file logging on. When false, output still goes to the
	// terminal writers passed to Setup, just with no files created.
	Enabled bool

	// Dir is where the active log files live; a "logs" subfolder is
	// created under it for rotated backups. Empty means the current
	// working directory.
	Dir string

	// Level gates what reaches slog's default logger. Message content
	// (full prompts, tool arguments, chunk-level traces) is only logged at
	// slog.LevelDebug or below -- these files will otherwise contain
	// metadata but not full conversation transcripts.
	Level slog.Level

	// MaxBytes/MaxBackups configure rotation; non-positive values fall
	// back to the package defaults.
	MaxBytes   int64
	MaxBackups int
}

// Setup builds a *slog.Logger that routes by level -- below slog.LevelWarn
// to the stdio sink, slog.LevelWarn and above to the error sink -- for
// callers to use explicitly (telegram.NewSender and session.Manager both
// take a *slog.Logger for exactly this). It also redirects the stdlib
// `log` package's output (every existing log.Println/log.Printf call site
// in this codebase, plus the go-telegram/bot library's own internal
// logging, which goes through the same package) to the error sink, with no
// changes needed at any of those call sites.
//
// Deliberately not done here: calling slog.SetDefault. Doing so would
// silently break the log.SetOutput redirect above -- per the slog
// documentation, once a default Logger is installed, calls to the stdlib
// log package's default Logger are routed through *that* Logger's Handler
// instead of whatever io.Writer log.SetOutput last set, at slog.LevelInfo
// regardless of whether the original call was an error or a warning. Since
// every log.Println call in this codebase is error/warning-worthy by
// convention, that would misroute all of them into the stdio sink instead
// of the error sink. Returning the logger explicitly avoids the whole
// interaction.
//
// terminalOut/terminalErr are only used as a *fallback* when Config.Enabled
// is false -- i.e. running with no files at all still needs somewhere to
// write, normally os.Stdout/os.Stderr (tests pass buffers instead). When
// file logging is enabled, output goes to the files only: a long-running
// bot's terminal shouldn't fill up with everything that's already being
// written to bot.log/bot.err.log.
//
// The returned io.Closer flushes/closes the rotating files; safe to ignore
// if the process is just going to exit.
func Setup(cfg Config, terminalOut, terminalErr io.Writer) (*slog.Logger, io.Closer, error) {
	maxBytes := cfg.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultMaxBytes
	}
	maxBackups := cfg.MaxBackups
	if maxBackups <= 0 {
		maxBackups = DefaultMaxBackups
	}

	var infoW io.Writer = terminalOut
	var errW io.Writer = terminalErr
	var closer io.Closer = noopCloser{}

	if cfg.Enabled {
		dir := cfg.Dir
		if dir == "" {
			dir = "."
		}
		backupDir := filepath.Join(dir, backupSubdir)

		infoFile, err := NewRotatingFile(filepath.Join(dir, stdioLogName), backupDir, maxBytes, maxBackups)
		if err != nil {
			return nil, nil, fmt.Errorf("logging: stdio log: %w", err)
		}
		errFile, err := NewRotatingFile(filepath.Join(dir, errLogName), backupDir, maxBytes, maxBackups)
		if err != nil {
			infoFile.Close()
			return nil, nil, fmt.Errorf("logging: error log: %w", err)
		}

		infoW = infoFile
		errW = errFile
		closer = multiCloser{infoFile, errFile}
	}

	// See the deliberately-not-done note above: this must not be followed
	// by slog.SetDefault, or it stops having any effect on log.Println.
	log.SetOutput(errW)

	logger := slog.New(newRoutingHandler(infoW, errW, cfg.Level))
	return logger, closer, nil
}

// routingHandler splits records by level between two underlying
// slog.Handlers, so a single slog.Logger can drive both the stdio and
// error sinks depending on what's being logged.
type routingHandler struct {
	infoHandler slog.Handler
	errHandler  slog.Handler
}

func newRoutingHandler(infoW, errW io.Writer, level slog.Level) *routingHandler {
	opts := &slog.HandlerOptions{Level: level}
	return &routingHandler{
		infoHandler: slog.NewTextHandler(infoW, opts),
		errHandler:  slog.NewTextHandler(errW, opts),
	}
}

func (h *routingHandler) Enabled(ctx context.Context, level slog.Level) bool {
	return h.infoHandler.Enabled(ctx, level) || h.errHandler.Enabled(ctx, level)
}

func (h *routingHandler) Handle(ctx context.Context, r slog.Record) error {
	if r.Level >= slog.LevelWarn {
		return h.errHandler.Handle(ctx, r)
	}
	return h.infoHandler.Handle(ctx, r)
}

func (h *routingHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &routingHandler{
		infoHandler: h.infoHandler.WithAttrs(attrs),
		errHandler:  h.errHandler.WithAttrs(attrs),
	}
}

func (h *routingHandler) WithGroup(name string) slog.Handler {
	return &routingHandler{
		infoHandler: h.infoHandler.WithGroup(name),
		errHandler:  h.errHandler.WithGroup(name),
	}
}

type multiCloser []io.Closer

func (m multiCloser) Close() error {
	var firstErr error
	for _, c := range m {
		if err := c.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

type noopCloser struct{}

func (noopCloser) Close() error { return nil }

// StdioLogPath and ErrLogPath return the active file paths Setup would use
// for the given Dir (empty meaning the working directory) -- e.g. so
// main.go can log where it's writing to at startup.
func StdioLogPath(dir string) string {
	if dir == "" {
		dir = "."
	}
	return filepath.Join(dir, stdioLogName)
}

func ErrLogPath(dir string) string {
	if dir == "" {
		dir = "."
	}
	return filepath.Join(dir, errLogName)
}
