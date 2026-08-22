package extract

import (
	"fmt"
	"io"
	"strings"

	"github.com/ledongthuc/pdf"
)

type pdfExtractor struct{}

func (pdfExtractor) Handles(ext, mimeType string) bool {
	return ext == ".pdf" || mimeType == "application/pdf"
}

// Extract reads the PDF's text layer only -- there is no OCR here, so a
// scanned/image-only PDF produces an explicit error rather than silently
// returning empty text.
func (pdfExtractor) Extract(path string, _ Options) (string, error) {
	f, r, err := pdf.Open(path)
	if err != nil {
		return "", fmt.Errorf("open pdf: %w", err)
	}
	defer f.Close()

	reader, err := r.GetPlainText()
	if err != nil {
		return "", fmt.Errorf("extract pdf text: %w", err)
	}
	data, err := io.ReadAll(reader)
	if err != nil {
		return "", fmt.Errorf("read pdf text: %w", err)
	}

	text := strings.TrimSpace(string(data))
	if text == "" {
		return "", fmt.Errorf("no extractable text (likely a scanned/image PDF -- OCR is not supported)")
	}
	return text, nil
}
