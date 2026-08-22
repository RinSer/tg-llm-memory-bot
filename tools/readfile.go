package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/tools/extract"
)

const readFileTimeout = 10 * time.Second

// AttachmentStore is the slice of store.Store that ReadFileTool depends
// on. Kept as an interface (rather than a *store.Store field) so tests
// don't need a real database, and scoped to (userID, sessionID) so a
// lookup that doesn't belong to the current chat fails rather than
// leaking a file across sessions or users.
type AttachmentStore interface {
	GetAttachment(userID, sessionID, attachmentID int64) (path, fileName, mimeType string, err error)
}

// ReadFileTool implements Executor for a "read_file" tool. It's
// constructed fresh inside each reply() call, bound to that turn's
// user/session -- that binding *is* the access control, no separate auth
// check is needed.
type ReadFileTool struct {
	Store             AttachmentStore
	UserID, SessionID int64
}

func (t *ReadFileTool) Tool() llm.Tool {
	return llm.Tool{
		Name: "read_file",
		Description: "Read the text content of a file the user uploaded in this chat, by its file id " +
			"(see the \"Files in this session\" list). For spreadsheets, an optional \"sheet\" name reads " +
			"just that sheet. For presentations, an optional \"slides\" range (e.g. \"1-10\") reads just " +
			"those slides.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"file_id": map[string]any{"type": "integer", "description": "The attachment id"},
				"sheet":   map[string]any{"type": "string", "description": "Optional: a specific spreadsheet sheet name"},
				"slides":  map[string]any{"type": "string", "description": "Optional: a slide range, e.g. \"1-10\""},
			},
			"required": []string{"file_id"},
		},
	}
}

func (t *ReadFileTool) Execute(ctx context.Context, argsJSON string) (string, error) {
	var args struct {
		FileID int64  `json:"file_id"`
		Sheet  string `json:"sheet"`
		Slides string `json:"slides"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	path, fileName, mimeType, err := t.Store.GetAttachment(t.UserID, t.SessionID, args.FileID)
	if err != nil {
		return "", fmt.Errorf("file id %d not found in this session: %w", args.FileID, err)
	}

	_, cancel := context.WithTimeout(ctx, readFileTimeout)
	defer cancel()

	text, err := extract.Extract(fileName, mimeType, path, extract.Options{
		Sheet:  args.Sheet,
		Slides: args.Slides,
	})
	if err != nil {
		return "", err
	}
	return Truncate(text, MaxResultRunes), nil
}
