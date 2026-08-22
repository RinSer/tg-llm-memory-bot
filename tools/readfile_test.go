package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// fakeAttachmentStore is an in-memory stand-in for the store.Store methods
// ReadFileTool depends on, scoped by (userID, sessionID, attachmentID)
// exactly like the real one is meant to be.
type fakeAttachmentStore struct {
	files map[int64]struct {
		userID, sessionID        int64
		path, fileName, mimeType string
	}
}

func newFakeAttachmentStore() *fakeAttachmentStore {
	return &fakeAttachmentStore{files: map[int64]struct {
		userID, sessionID        int64
		path, fileName, mimeType string
	}{}}
}

func (s *fakeAttachmentStore) add(id, userID, sessionID int64, path, fileName, mimeType string) {
	s.files[id] = struct {
		userID, sessionID        int64
		path, fileName, mimeType string
	}{userID, sessionID, path, fileName, mimeType}
}

func (s *fakeAttachmentStore) GetAttachment(userID, sessionID, attachmentID int64) (string, string, string, error) {
	f, ok := s.files[attachmentID]
	if !ok || f.userID != userID || f.sessionID != sessionID {
		return "", "", "", fmt.Errorf("not found")
	}
	return f.path, f.fileName, f.mimeType, nil
}

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write temp file: %v", err)
	}
	return path
}

func TestReadFileToolReadsAttachment(t *testing.T) {
	store := newFakeAttachmentStore()
	path := writeTempFile(t, "notes.txt", "hello from the attachment")
	store.add(7, 1, 100, path, "notes.txt", "text/plain")

	tool := &ReadFileTool{Store: store, UserID: 1, SessionID: 100}
	args, _ := json.Marshal(map[string]any{"file_id": 7})
	out, err := tool.Execute(context.Background(), string(args))
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if out != "hello from the attachment" {
		t.Fatalf("got %q", out)
	}
}

func TestReadFileToolScopedToUserAndSession(t *testing.T) {
	store := newFakeAttachmentStore()
	path := writeTempFile(t, "secret.txt", "top secret")
	store.add(7, 1, 100, path, "secret.txt", "text/plain")

	// Different user, same attachment id -- must not be readable.
	tool := &ReadFileTool{Store: store, UserID: 2, SessionID: 100}
	args, _ := json.Marshal(map[string]any{"file_id": 7})
	if _, err := tool.Execute(context.Background(), string(args)); err == nil {
		t.Fatal("expected an error reading another user's attachment")
	}

	// Same user, different session -- also must not be readable.
	tool2 := &ReadFileTool{Store: store, UserID: 1, SessionID: 999}
	if _, err := tool2.Execute(context.Background(), string(args)); err == nil {
		t.Fatal("expected an error reading an attachment from a different session")
	}
}

func TestReadFileToolUnknownFileID(t *testing.T) {
	store := newFakeAttachmentStore()
	tool := &ReadFileTool{Store: store, UserID: 1, SessionID: 100}
	args, _ := json.Marshal(map[string]any{"file_id": 999})
	if _, err := tool.Execute(context.Background(), string(args)); err == nil {
		t.Fatal("expected an error for an unknown file id")
	}
}

func TestReadFileToolUnsupportedTypePropagatesError(t *testing.T) {
	store := newFakeAttachmentStore()
	path := writeTempFile(t, "binary.exe", "\x4d\x5a")
	store.add(1, 1, 100, path, "binary.exe", "application/octet-stream")

	tool := &ReadFileTool{Store: store, UserID: 1, SessionID: 100}
	args, _ := json.Marshal(map[string]any{"file_id": 1})
	if _, err := tool.Execute(context.Background(), string(args)); err == nil {
		t.Fatal("expected an error for an unsupported file type")
	}
}

func TestReadFileToolInvalidArgumentsJSON(t *testing.T) {
	tool := &ReadFileTool{Store: newFakeAttachmentStore()}
	if _, err := tool.Execute(context.Background(), "not json"); err == nil {
		t.Fatal("expected an error for invalid arguments JSON")
	}
}

func TestReadFileToolDefinitionRequiresFileID(t *testing.T) {
	tool := &ReadFileTool{}
	def := tool.Tool()
	if def.Name != "read_file" {
		t.Fatalf("expected name read_file, got %q", def.Name)
	}
	params, ok := def.Parameters["required"].([]string)
	if !ok || len(params) != 1 || params[0] != "file_id" {
		t.Fatalf("expected file_id to be required, got %v", def.Parameters["required"])
	}
}
