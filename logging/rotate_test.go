package logging

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestRotatingFileWritesToActiveFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bot.log")
	backupDir := filepath.Join(dir, "logs")

	r, err := NewRotatingFile(path, backupDir, 1<<20, 5)
	if err != nil {
		t.Fatalf("NewRotatingFile: %v", err)
	}
	defer r.Close()

	if _, err := r.Write([]byte("hello\n")); err != nil {
		t.Fatalf("Write: %v", err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(got) != "hello\n" {
		t.Fatalf("active file content = %q, want %q", got, "hello\n")
	}
}

func TestNewRotatingFileRejectsNonPositiveMaxBytes(t *testing.T) {
	dir := t.TempDir()
	if _, err := NewRotatingFile(filepath.Join(dir, "bot.log"), filepath.Join(dir, "logs"), 0, 5); err == nil {
		t.Fatalf("expected an error for maxBytes=0")
	}
}

func TestRotatingFileReopenPicksUpExistingSize(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bot.log")
	backupDir := filepath.Join(dir, "logs")

	// Pre-populate the active file, as if the process had written to it on
	// a previous run before restarting.
	if err := os.WriteFile(path, []byte("preexisting content\n"), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	r, err := NewRotatingFile(path, backupDir, 30, 5) // small enough that one more write should rotate
	if err != nil {
		t.Fatalf("NewRotatingFile: %v", err)
	}
	defer r.Close()

	if _, err := r.Write([]byte("more than enough bytes to trigger rotation\n")); err != nil {
		t.Fatalf("Write: %v", err)
	}

	matches, _ := filepath.Glob(filepath.Join(backupDir, "bot-*.log"))
	if len(matches) != 1 {
		t.Fatalf("expected exactly one rotated backup (the pre-existing content), got %d: %v", len(matches), matches)
	}
	backupContent, err := os.ReadFile(matches[0])
	if err != nil {
		t.Fatalf("ReadFile backup: %v", err)
	}
	if string(backupContent) != "preexisting content\n" {
		t.Fatalf("backup content = %q, want the pre-existing content", backupContent)
	}
}

func TestRotatingFileRotatesPastMaxBytes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bot.log")
	backupDir := filepath.Join(dir, "logs")

	r, err := NewRotatingFile(path, backupDir, 50, 10)
	if err != nil {
		t.Fatalf("NewRotatingFile: %v", err)
	}
	defer r.Close()

	line := []byte("0123456789\n") // 11 bytes; 5 writes = 55 bytes, over the 50-byte cap
	for i := 0; i < 5; i++ {
		if _, err := r.Write(line); err != nil {
			t.Fatalf("Write %d: %v", i, err)
		}
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("Stat active file: %v", err)
	}
	if info.Size() > 50 {
		// A single write is never split, so the active file can hold at
		// most one line's worth past a rotation -- it must not just grow
		// unbounded.
		t.Fatalf("active file size = %d, expected it to have rotated below the 50-byte cap plus one line", info.Size())
	}

	matches, err := filepath.Glob(filepath.Join(backupDir, "bot-*.log"))
	if err != nil {
		t.Fatalf("Glob: %v", err)
	}
	if len(matches) == 0 {
		t.Fatalf("expected at least one rotated backup file, found none")
	}
}

func TestRotatingFileHonorsMaxBackups(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bot.log")
	backupDir := filepath.Join(dir, "logs")

	const maxBackups = 3
	r, err := NewRotatingFile(path, backupDir, 20, maxBackups)
	if err != nil {
		t.Fatalf("NewRotatingFile: %v", err)
	}
	defer r.Close()

	// Force many more rotations than maxBackups allows.
	for i := 0; i < 10; i++ {
		if _, err := r.Write([]byte("0123456789012345\n")); err != nil {
			t.Fatalf("Write %d: %v", i, err)
		}
	}

	matches, err := filepath.Glob(filepath.Join(backupDir, "bot-*.log"))
	if err != nil {
		t.Fatalf("Glob: %v", err)
	}
	if len(matches) > maxBackups {
		t.Fatalf("expected at most %d backups, found %d: %v", maxBackups, len(matches), matches)
	}
}

func TestRotatingFileConcurrentWriters(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "bot.log")
	backupDir := filepath.Join(dir, "logs")

	r, err := NewRotatingFile(path, backupDir, 200, 20)
	if err != nil {
		t.Fatalf("NewRotatingFile: %v", err)
	}
	defer r.Close()

	const goroutines = 10
	const writesEach = 20
	var wg sync.WaitGroup
	wg.Add(goroutines)
	for g := 0; g < goroutines; g++ {
		go func() {
			defer wg.Done()
			for i := 0; i < writesEach; i++ {
				if _, err := r.Write([]byte("x\n")); err != nil {
					t.Errorf("concurrent Write: %v", err)
				}
			}
		}()
	}
	wg.Wait()

	// Every write must have landed somewhere -- either the active file or
	// one of the rotated backups -- with none lost to a data race.
	total := 0
	active, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile active: %v", err)
	}
	total += len(active) / 2 // each line is "x\n" == 2 bytes

	matches, _ := filepath.Glob(filepath.Join(backupDir, "bot-*.log"))
	for _, m := range matches {
		content, err := os.ReadFile(m)
		if err != nil {
			t.Fatalf("ReadFile backup %s: %v", m, err)
		}
		total += len(content) / 2
	}

	want := goroutines * writesEach
	if total != want {
		t.Fatalf("total lines recovered = %d, want %d (lines lost under concurrent writes)", total, want)
	}
}
