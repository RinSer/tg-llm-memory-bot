package extract

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode/utf16"

	"github.com/richardlehane/mscfb"
)

// pptExtractor reads legacy PowerPoint 97-2003 (.ppt) files: an OLE2
// compound file (opened via mscfb) containing a "PowerPoint Document"
// stream, itself a sequence of length-prefixed binary records.
//
// There is no maintained pure-Go library for this format, so this is a
// small hand-written scanner rather than a wrapped dependency. It looks
// specifically for TextBytesAtom/TextCharsAtom records (the two record
// types that hold slide and speaker-notes text) and recovers their text as
// a flat run -- not reliably in slide order, and with no layout, table, or
// grouped-shape structure. If it can't find any such records, it reports
// that explicitly rather than returning a false-empty result. Prefer
// .pptx (extracted precisely via ooxml.go) when a choice is available.
type pptExtractor struct{}

func (pptExtractor) Handles(ext, mimeType string) bool {
	return ext == ".ppt" || mimeType == "application/vnd.ms-powerpoint"
}

const (
	recTypeTextCharsAtom = 0x0FA0 // UTF-16LE text
	recTypeTextBytesAtom = 0x0FA8 // CP1252 (single-byte) text

	// maxScanDepth bounds the record scanner's recursion -- a corrupt or
	// adversarial file could otherwise cause runaway recursion, though the
	// natural nesting depth of a real PPT record tree is only a handful of
	// levels.
	maxScanDepth = 50
)

func (pptExtractor) Extract(path string, _ Options) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("open ppt: %w", err)
	}
	defer f.Close()

	doc, err := mscfb.New(f)
	if err != nil {
		return "", fmt.Errorf("not a valid .ppt file (not an OLE2 compound document): %w", err)
	}

	var streamData []byte
	for entry, entryErr := doc.Next(); entryErr == nil; entry, entryErr = doc.Next() {
		if strings.EqualFold(entry.Name, "PowerPoint Document") {
			data, readErr := io.ReadAll(entry)
			if readErr != nil {
				return "", fmt.Errorf("read PowerPoint Document stream: %w", readErr)
			}
			streamData = data
			break
		}
	}
	if streamData == nil {
		return "", fmt.Errorf("not a valid .ppt file (missing PowerPoint Document stream)")
	}

	var texts []string
	scanTextRecords(streamData, 0, &texts)
	if len(texts) == 0 {
		return "", fmt.Errorf("no extractable text found (legacy .ppt parsing is best-effort -- try re-saving as .pptx)")
	}

	var b strings.Builder
	for _, t := range texts {
		if t = strings.TrimSpace(t); t != "" {
			b.WriteString(t)
			b.WriteString("\n")
		}
	}
	return strings.TrimSpace(b.String()), nil
}

// scanTextRecords walks a PPT binary record stream depth-first. Every
// record starts with an 8-byte header (2 bytes recVer+recInstance, 2
// bytes recType, 4 bytes recLen, all little-endian) followed by recLen
// bytes of payload. Text atoms are leaves; everything else is assumed to
// be a container and is recursed into -- which is how the format's actual
// container/atom hierarchy works, though this scanner doesn't verify that
// distinction against the spec's record-type table, so it can occasionally
// misinterpret a non-container atom's payload as more records. Any
// resulting bounds mismatch just stops that branch rather than reading out
// of range.
func scanTextRecords(data []byte, depth int, out *[]string) {
	if depth > maxScanDepth {
		return
	}
	pos := 0
	for pos+8 <= len(data) {
		recType := binary.LittleEndian.Uint16(data[pos+2 : pos+4])
		recLen := binary.LittleEndian.Uint32(data[pos+4 : pos+8])
		start := pos + 8
		end := start + int(recLen)
		if end < start || end > len(data) {
			return // truncated/corrupt -- stop rather than misread
		}
		switch recType {
		case recTypeTextBytesAtom:
			*out = append(*out, decodeCP1252(data[start:end]))
		case recTypeTextCharsAtom:
			*out = append(*out, decodeUTF16LE(data[start:end]))
		default:
			if end > start {
				scanTextRecords(data[start:end], depth+1, out)
			}
		}
		pos = end
	}
}

// cp1252HighTable maps CP1252's 0x80-0x9F range (C1 control codes in
// plain Latin-1, but printable characters -- curly quotes, em-dash, etc.
// -- in Windows-1252) to their Unicode code points. 0x00-0x7F is ASCII and
// 0xA0-0xFF maps directly to the same code point in both encodings, so
// only this range needs a table.
var cp1252HighTable = [32]rune{
	0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
	0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
	0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
	0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
}

func decodeCP1252(b []byte) string {
	var sb strings.Builder
	for _, c := range b {
		switch {
		case c < 0x80:
			sb.WriteByte(c)
		case c <= 0x9F:
			sb.WriteRune(cp1252HighTable[c-0x80])
		default:
			sb.WriteRune(rune(c))
		}
	}
	return sb.String()
}

func decodeUTF16LE(b []byte) string {
	if len(b)%2 != 0 {
		b = b[:len(b)-1]
	}
	units := make([]uint16, len(b)/2)
	for i := range units {
		units[i] = binary.LittleEndian.Uint16(b[i*2 : i*2+2])
	}
	return string(utf16.Decode(units))
}
