package extract

import (
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

// maxTextBytes caps how much of a plain-text file is read at all. This is
// independent of (and much larger than) the tools package's later
// rune-based truncation of the final tool result -- it just avoids
// loading, say, a multi-gigabyte log file into memory before truncating.
const maxTextBytes = 2 << 20 // 2 MiB

type textExtractor struct{}

// textExts lists extensions treated as plain text outright, without
// needing a text/* MIME type (a .go or .py file is typically served as
// application/octet-stream by Telegram, for instance).
var textExts = map[string]bool{
	".txt": true, ".md": true, ".markdown": true, ".csv": true, ".tsv": true,
	".json": true, ".yaml": true, ".yml": true, ".xml": true, ".log": true,
	".go": true, ".py": true, ".js": true, ".ts": true, ".java": true,
	".c": true, ".cpp": true, ".h": true, ".hpp": true, ".rs": true, ".rb": true,
	".sh": true, ".bash": true, ".ini": true, ".conf": true, ".toml": true,
	".html": true, ".htm": true, ".css": true, ".sql": true,
}

func (textExtractor) Handles(ext, mimeType string) bool {
	if textExts[ext] {
		return true
	}
	return strings.HasPrefix(mimeType, "text/")
}

func (textExtractor) Extract(path string, _ Options) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("read file: %w", err)
	}
	truncatedOnRead := false
	if len(data) > maxTextBytes {
		data = data[:maxTextBytes]
		truncatedOnRead = true
	}
	if !utf8.Valid(data) {
		return "", fmt.Errorf("file is not valid UTF-8 text")
	}
	text := string(data)
	if truncatedOnRead {
		text += "\n…[file truncated at 2MiB]"
	}
	return text, nil
}
