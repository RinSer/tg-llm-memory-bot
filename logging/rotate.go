// Package logging wires up this bot's file logging: two rotating files
// (a stdio log for dialogue/debug output and an error log for warnings and
// errors), both size-capped, with rotated backups collected in their own
// subfolder rather than sitting next to the active files.
package logging

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// RotatingFile is an io.Writer that appends to an active file at a fixed
// path, rotating it into a separate backup directory once writing more
// would push it past maxBytes. This is the opposite layout from
// lumberjack (which always writes backups next to the active file): the
// active file stays put in the working directory beside the binary, and
// every rotated copy collects in its own logs/ subfolder.
type RotatingFile struct {
	path       string
	backupDir  string
	maxBytes   int64
	maxBackups int

	mu   sync.Mutex
	f    *os.File
	size int64
}

// NewRotatingFile opens (or creates) path for appending, creating
// backupDir if needed. Rotated copies keep at most maxBackups files;
// maxBackups <= 0 means keep all of them.
func NewRotatingFile(path, backupDir string, maxBytes int64, maxBackups int) (*RotatingFile, error) {
	if maxBytes <= 0 {
		return nil, fmt.Errorf("logging: maxBytes must be positive, got %d", maxBytes)
	}
	if err := os.MkdirAll(backupDir, 0o755); err != nil {
		return nil, fmt.Errorf("logging: create backup dir %s: %w", backupDir, err)
	}
	r := &RotatingFile{path: path, backupDir: backupDir, maxBytes: maxBytes, maxBackups: maxBackups}
	if err := r.reopen(); err != nil {
		return nil, err
	}
	return r, nil
}

// reopen opens path for appending and picks up its current size, so a
// restart of the process continues the same active file instead of losing
// track of how close it already is to the rotation threshold.
func (r *RotatingFile) reopen() error {
	f, err := os.OpenFile(r.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("logging: open %s: %w", r.path, err)
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		return fmt.Errorf("logging: stat %s: %w", r.path, err)
	}
	r.f = f
	r.size = info.Size()
	return nil
}

// Write implements io.Writer. A single call is never split across the
// rotation boundary -- if writing p would push the active file past
// maxBytes, the file is rotated first, then p is written in full to the
// fresh file.
func (r *RotatingFile) Write(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.size > 0 && r.size+int64(len(p)) > r.maxBytes {
		if err := r.rotateLocked(); err != nil {
			// Best-effort: keep appending to the oversized file rather
			// than losing the log line outright.
			n, werr := r.f.Write(p)
			r.size += int64(n)
			return n, werr
		}
	}
	n, err := r.f.Write(p)
	r.size += int64(n)
	return n, err
}

func (r *RotatingFile) rotateLocked() error {
	if err := r.f.Close(); err != nil {
		return err
	}
	backupPath := filepath.Join(r.backupDir, r.backupName())
	if err := os.Rename(r.path, backupPath); err != nil {
		// The rename failed (e.g. backupDir on another filesystem) --
		// reopen the original so logging can keep going regardless.
		r.reopen()
		return err
	}
	if err := r.reopen(); err != nil {
		return err
	}
	r.pruneLocked()
	return nil
}

// backupName timestamps to millisecond precision (rather than just
// seconds) so that rapid rotation -- expected in tests, and possible in
// production under a burst of debug logging -- never produces a name
// collision.
func (r *RotatingFile) backupName() string {
	base := filepath.Base(r.path)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	return fmt.Sprintf("%s-%s%s", stem, time.Now().Format("20060102-150405.000"), ext)
}

// pruneLocked removes the oldest rotated backups once there are more than
// maxBackups of them. Backup names are zero-padded timestamps, so
// lexicographic sort order is chronological order.
func (r *RotatingFile) pruneLocked() {
	if r.maxBackups <= 0 {
		return
	}
	base := filepath.Base(r.path)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	matches, err := filepath.Glob(filepath.Join(r.backupDir, stem+"-*"+ext))
	if err != nil || len(matches) <= r.maxBackups {
		return
	}
	sort.Strings(matches)
	for _, m := range matches[:len(matches)-r.maxBackups] {
		os.Remove(m)
	}
}

// Close closes the active file. Rotated backups are left as-is.
func (r *RotatingFile) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.f.Close()
}
