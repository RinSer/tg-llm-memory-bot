package extract

import (
	"archive/zip"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xuri/excelize/v2"
)

// --- fixture builders: docx/pptx are OOXML zips we can construct
// directly; xlsx is round-tripped through excelize itself. Real
// third-party sample files (pdf/ppt/xls, borrowed from the very libraries
// that read them) live in testdata/ instead, since building valid binary
// PDF/OLE2 content by hand isn't worthwhile.

func writeZip(t *testing.T, path string, files map[string]string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip create %s: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip write %s: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
}

const sampleDocXML = `<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>
<w:p><w:r><w:t>Hello from a </w:t></w:r><w:r><w:t>docx paragraph.</w:t></w:r></w:p>
<w:p><w:r><w:t>Second paragraph here.</w:t></w:r></w:p>
</w:body>
</w:document>`

func newDocxFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "sample.docx")
	writeZip(t, path, map[string]string{"word/document.xml": sampleDocXML})
	return path
}

const slide1XML = `<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide One Title</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>`

const slide2XML = `<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide Two Body Text</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>`

const notes1XML = `<?xml version="1.0" encoding="UTF-8"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Speaker note for slide one</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:notes>`

func newPptxFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "sample.pptx")
	writeZip(t, path, map[string]string{
		"ppt/slides/slide1.xml":           slide1XML,
		"ppt/slides/slide2.xml":           slide2XML,
		"ppt/notesSlides/notesSlide1.xml": notes1XML,
	})
	return path
}

func newXlsxFixture(t *testing.T) string {
	t.Helper()
	f := excelize.NewFile()
	defer f.Close()
	f.SetSheetName("Sheet1", "Summary")
	f.SetCellValue("Summary", "A1", "Name")
	f.SetCellValue("Summary", "B1", "Score")
	f.SetCellValue("Summary", "A2", "Alice")
	f.SetCellValue("Summary", "B2", 42)
	f.NewSheet("Details")
	f.SetCellValue("Details", "A1", "Detail row")

	path := filepath.Join(t.TempDir(), "sample.xlsx")
	if err := f.SaveAs(path); err != nil {
		t.Fatalf("save xlsx fixture: %v", err)
	}
	return path
}

func newCorruptFile(t *testing.T, ext string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "corrupt"+ext)
	if err := os.WriteFile(path, []byte("this is definitely not a valid "+ext+" file, just garbage bytes \x00\x01\x02"), 0o644); err != nil {
		t.Fatalf("write corrupt fixture: %v", err)
	}
	return path
}

func TestExtractDocx(t *testing.T) {
	path := newDocxFixture(t)
	text, err := Extract("sample.docx", "", path, Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "Hello from a docx paragraph.") {
		t.Errorf("missing first paragraph, got: %q", text)
	}
	if !strings.Contains(text, "Second paragraph here.") {
		t.Errorf("missing second paragraph, got: %q", text)
	}
}

func TestExtractPptxAllSlidesAndNotes(t *testing.T) {
	path := newPptxFixture(t)
	text, err := Extract("sample.pptx", "", path, Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "Slide One Title") || !strings.Contains(text, "Slide Two Body Text") {
		t.Errorf("missing slide text, got: %q", text)
	}
	if !strings.Contains(text, "Speaker note for slide one") {
		t.Errorf("missing speaker notes, got: %q", text)
	}
	if !strings.Contains(text, "## Slide 1") || !strings.Contains(text, "## Slide 2") {
		t.Errorf("expected slide headers, got: %q", text)
	}
}

func TestExtractPptxSlideRangeSelection(t *testing.T) {
	path := newPptxFixture(t)
	text, err := Extract("sample.pptx", "", path, Options{Slides: "2"})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if strings.Contains(text, "Slide One Title") {
		t.Errorf("expected slide 1 to be excluded, got: %q", text)
	}
	if !strings.Contains(text, "Slide Two Body Text") {
		t.Errorf("expected slide 2 content, got: %q", text)
	}
}

func TestExtractXlsxAllSheets(t *testing.T) {
	path := newXlsxFixture(t)
	text, err := Extract("sample.xlsx", "", path, Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "Alice") || !strings.Contains(text, "42") {
		t.Errorf("missing Summary sheet data, got: %q", text)
	}
	if !strings.Contains(text, "Detail row") {
		t.Errorf("missing Details sheet data, got: %q", text)
	}
}

func TestExtractXlsxSpecificSheet(t *testing.T) {
	path := newXlsxFixture(t)
	text, err := Extract("sample.xlsx", "", path, Options{Sheet: "details"}) // case-insensitive
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if strings.Contains(text, "Alice") {
		t.Errorf("expected Summary sheet to be excluded, got: %q", text)
	}
	if !strings.Contains(text, "Detail row") {
		t.Errorf("expected Details sheet content, got: %q", text)
	}
}

func TestExtractXlsxUnknownSheetIsAnError(t *testing.T) {
	path := newXlsxFixture(t)
	if _, err := Extract("sample.xlsx", "", path, Options{Sheet: "NoSuchSheet"}); err == nil {
		t.Fatal("expected an error for an unknown sheet name")
	}
}

func TestExtractXlsxRespectsMaxSheetRows(t *testing.T) {
	f := excelize.NewFile()
	for i := 1; i <= 500; i++ {
		f.SetCellValue("Sheet1", "A"+itoa(i), "row"+itoa(i))
	}
	path := filepath.Join(t.TempDir(), "big.xlsx")
	if err := f.SaveAs(path); err != nil {
		t.Fatalf("save: %v", err)
	}
	f.Close()

	text, err := Extract("big.xlsx", "", path, Options{MaxSheetRows: 10})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "row1\n") {
		t.Errorf("expected row1 present, got: %q", truncateForLog(text))
	}
	if strings.Contains(text, "row50\n") {
		t.Errorf("expected row50 to be cut off by MaxSheetRows=10, got: %q", truncateForLog(text))
	}
	if !strings.Contains(text, "more rows") {
		t.Errorf("expected a '... more rows' marker, got: %q", truncateForLog(text))
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b []byte
	for n > 0 {
		b = append([]byte{byte('0' + n%10)}, b...)
		n /= 10
	}
	if neg {
		b = append([]byte{'-'}, b...)
	}
	return string(b)
}

func truncateForLog(s string) string {
	if len(s) > 200 {
		return s[:200] + "..."
	}
	return s
}

// --- Real third-party fixtures (borrowed from the libraries' own test
// suites) for the formats that can't be trivially hand-built: PDF and
// legacy OLE2-based .ppt/.xls.

func TestExtractPDFRealFixture(t *testing.T) {
	text, err := Extract("sample.pdf", "", "testdata/sample.pdf", Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "This is a heading") {
		t.Errorf("missing expected heading text, got: %q", text)
	}
	if !strings.Contains(text, "content in the table") {
		t.Errorf("missing expected table text, got: %q", text)
	}
}

func TestExtractLegacyPPTRealFixture(t *testing.T) {
	text, err := Extract("sample.ppt", "", "testdata/sample.ppt", Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "Lorem ipsum dolor sit amet") {
		t.Errorf("missing expected body text, got: %q", truncateForLog(text))
	}
}

func TestExtractLegacyXLSRealFixture(t *testing.T) {
	text, err := Extract("sample.xls", "", "testdata/sample.xls", Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if !strings.Contains(text, "Code,Name,Description") {
		t.Errorf("missing header row, got: %q", text)
	}
	if !strings.Contains(text, "code5,name5,description5") {
		t.Errorf("missing data row, got: %q", text)
	}
}

// --- Cross-cutting behavior: unsupported types and malformed files must
// fail cleanly (an error, never a panic or garbled output) since these
// parsers run against untrusted user uploads.

func TestExtractUnsupportedFileType(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.exe")
	os.WriteFile(path, []byte{0x4d, 0x5a}, 0o644)
	_, err := Extract("sample.exe", "application/octet-stream", path, Options{})
	if err == nil {
		t.Fatal("expected an error for an unsupported file type")
	}
	if !strings.Contains(err.Error(), "unsupported file type") {
		t.Errorf("expected an 'unsupported file type' error, got: %v", err)
	}
}

func TestExtractCorruptDocxProducesErrorNotPanic(t *testing.T) {
	path := newCorruptFile(t, ".docx")
	if _, err := Extract("corrupt.docx", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt docx")
	}
}

func TestExtractCorruptXlsxProducesErrorNotPanic(t *testing.T) {
	path := newCorruptFile(t, ".xlsx")
	if _, err := Extract("corrupt.xlsx", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt xlsx")
	}
}

func TestExtractCorruptXlsProducesErrorNotPanic(t *testing.T) {
	path := newCorruptFile(t, ".xls")
	if _, err := Extract("corrupt.xls", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt xls")
	}
}

func TestExtractCorruptPptProducesErrorNotPanic(t *testing.T) {
	path := newCorruptFile(t, ".ppt")
	if _, err := Extract("corrupt.ppt", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt ppt")
	}
}

func TestExtractCorruptPdfProducesErrorNotPanic(t *testing.T) {
	path := newCorruptFile(t, ".pdf")
	if _, err := Extract("corrupt.pdf", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt pdf")
	}
}

func TestExtractTruncatedPptxZipProducesErrorNotPanic(t *testing.T) {
	// A zip-like file that isn't actually a valid zip archive.
	path := filepath.Join(t.TempDir(), "corrupt.pptx")
	os.WriteFile(path, []byte("PK\x03\x04not a real zip central directory"), 0o644)
	if _, err := Extract("corrupt.pptx", "", path, Options{}); err == nil {
		t.Fatal("expected an error for a corrupt pptx")
	}
}

func TestExtractNonUTF8TextFileIsAnError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sample.txt")
	os.WriteFile(path, []byte{0xff, 0xfe, 0x00, 0x01}, 0o644)
	if _, err := Extract("sample.txt", "", path, Options{}); err == nil {
		t.Fatal("expected an error for non-UTF-8 text content")
	}
}

func TestExtractPlainTextFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notes.txt")
	os.WriteFile(path, []byte("plain text content here"), 0o644)
	text, err := Extract("notes.txt", "", path, Options{})
	if err != nil {
		t.Fatalf("Extract: %v", err)
	}
	if text != "plain text content here" {
		t.Errorf("got %q", text)
	}
}
