// Package extract turns an uploaded file into plain text for the
// read_file tool: one Extractor per file format, dispatched by extension
// (falling back to MIME type). Every format handler is pure Go so the
// binary keeps building with CGO_ENABLED=0 across all three release
// targets.
package extract

import (
	"fmt"
	"path/filepath"
	"strings"
)

// DefaultMaxSheetRows caps how many rows of a spreadsheet are rendered
// per sheet -- a full dump of a large workbook would blow the tool
// result's truncation limit on its own; use the "sheet" argument to ask
// for one sheet specifically instead.
const DefaultMaxSheetRows = 200

// Options carries the read_file tool's optional arguments through to
// whichever extractor handles the file. Extractors that don't use a given
// field (e.g. Slides on a spreadsheet) simply ignore it.
type Options struct {
	// Sheet selects one spreadsheet sheet by name (case-insensitive);
	// empty means all sheets.
	Sheet string
	// Slides selects a subset of slides, e.g. "1-10" or "1,3,5"; empty
	// means all slides.
	Slides string
	// MaxSheetRows overrides DefaultMaxSheetRows; non-positive means use
	// the default.
	MaxSheetRows int
}

// Extractor is one file-format handler.
type Extractor interface {
	// Handles reports whether this extractor can read a file with the
	// given lowercased extension (including the leading dot) and/or MIME
	// type.
	Handles(ext, mimeType string) bool
	Extract(path string, opt Options) (string, error)
}

// extractors is checked in order; the first match wins, so more specific
// checks should precede more general ones (not currently a concern, since
// every Handles here is format-exclusive).
var extractors = []Extractor{
	textExtractor{},
	docxExtractor{},
	pptxExtractor{},
	xlsxExtractor{},
	xlsExtractor{},
	pptExtractor{},
	pdfExtractor{},
}

// Extract picks an Extractor by file extension/MIME type and runs it.
//
// Every format parser here runs against untrusted user uploads, so a
// panic inside one (a malformed/adversarial file tripping up a
// third-party parser) is recovered into a plain error instead of taking
// the process down.
func Extract(fileName, mimeType, path string, opt Options) (text string, err error) {
	ext := strings.ToLower(filepath.Ext(fileName))
	var chosen Extractor
	for _, e := range extractors {
		if e.Handles(ext, mimeType) {
			chosen = e
			break
		}
	}
	if chosen == nil {
		return "", fmt.Errorf("unsupported file type: %s (%s)", orDash(ext), orDash(mimeType))
	}
	if opt.MaxSheetRows <= 0 {
		opt.MaxSheetRows = DefaultMaxSheetRows
	}

	defer func() {
		if r := recover(); r != nil {
			text, err = "", fmt.Errorf("failed to parse %s: %v", fileName, r)
		}
	}()
	return chosen.Extract(path, opt)
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
