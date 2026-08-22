package extract

import (
	"archive/zip"
	"encoding/xml"
	"fmt"
	"io"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// docxExtractor and pptxExtractor read Office Open XML files directly via
// archive/zip + encoding/xml -- no third-party dependency needed. Go's xml
// decoder matches element tags by local name when a struct tag omits a
// namespace, so these work against the real w:/a:/p: namespaced XML
// without needing to declare those namespaces explicitly.

type docxExtractor struct{}

func (docxExtractor) Handles(ext, mimeType string) bool {
	return ext == ".docx" || strings.Contains(mimeType, "wordprocessingml")
}

// wordDocXML mirrors just enough of word/document.xml to read paragraph
// text in document order.
type wordDocXML struct {
	Body struct {
		Paragraphs []struct {
			Runs []struct {
				Text string `xml:"t"`
			} `xml:"r"`
		} `xml:"p"`
	} `xml:"body"`
}

func (docxExtractor) Extract(path string, _ Options) (string, error) {
	r, err := zip.OpenReader(path)
	if err != nil {
		return "", fmt.Errorf("open docx: %w", err)
	}
	defer r.Close()

	data, err := readZipFileNamed(r, "word/document.xml")
	if err != nil {
		return "", fmt.Errorf("not a valid .docx file: %w", err)
	}

	var doc wordDocXML
	if err := xml.Unmarshal(data, &doc); err != nil {
		return "", fmt.Errorf("parse document.xml: %w", err)
	}

	var b strings.Builder
	for _, p := range doc.Body.Paragraphs {
		for _, run := range p.Runs {
			b.WriteString(run.Text)
		}
		b.WriteString("\n")
	}
	text := strings.TrimSpace(b.String())
	if text == "" {
		return "", fmt.Errorf("no extractable text found in .docx")
	}
	return text, nil
}

type pptxExtractor struct{}

func (pptxExtractor) Handles(ext, mimeType string) bool {
	return ext == ".pptx" || ext == ".pptm" || strings.Contains(mimeType, "presentationml")
}

// slideXML pulls text runs out of a slide (or notes-slide) part in
// document order. This only descends into the common shape (shape ->
// text body -> paragraph -> run -> text); text inside grouped shapes or
// tables nested more deeply than that is not collected -- an accepted
// limitation of a lightweight, dependency-free reader.
type slideXML struct {
	Texts []string `xml:"cSld>spTree>sp>txBody>p>r>t"`
}

var (
	slideFileRe = regexp.MustCompile(`^ppt/slides/slide(\d+)\.xml$`)
	notesFileRe = regexp.MustCompile(`^ppt/notesSlides/notesSlide(\d+)\.xml$`)
)

func (pptxExtractor) Extract(path string, opt Options) (string, error) {
	r, err := zip.OpenReader(path)
	if err != nil {
		return "", fmt.Errorf("open pptx: %w", err)
	}
	defer r.Close()

	slideFiles := map[int]*zip.File{}
	notesFiles := map[int]*zip.File{}
	for _, f := range r.File {
		if m := slideFileRe.FindStringSubmatch(f.Name); m != nil {
			n, _ := strconv.Atoi(m[1])
			slideFiles[n] = f
		} else if m := notesFileRe.FindStringSubmatch(f.Name); m != nil {
			n, _ := strconv.Atoi(m[1])
			notesFiles[n] = f
		}
	}
	if len(slideFiles) == 0 {
		return "", fmt.Errorf("not a valid .pptx file (no slides found)")
	}

	nums := make([]int, 0, len(slideFiles))
	for n := range slideFiles {
		nums = append(nums, n)
	}
	sort.Ints(nums)
	// selectRange falls back to every slide if opt.Slides is empty,
	// unparseable, or matches nothing -- an out-of-range request should
	// degrade to "show everything," never "show nothing."
	wanted := selectRange(nums, opt.Slides)

	var b strings.Builder
	for _, n := range wanted {
		data, err := readZipFile(slideFiles[n])
		if err != nil {
			return "", fmt.Errorf("read slide %d: %w", n, err)
		}
		var slide slideXML
		if err := xml.Unmarshal(data, &slide); err != nil {
			return "", fmt.Errorf("parse slide %d: %w", n, err)
		}
		fmt.Fprintf(&b, "## Slide %d\n", n)
		for _, t := range slide.Texts {
			if t = strings.TrimSpace(t); t != "" {
				b.WriteString(t)
				b.WriteString("\n")
			}
		}
		if nf, ok := notesFiles[n]; ok {
			if ndata, err := readZipFile(nf); err == nil {
				var notes slideXML
				if xml.Unmarshal(ndata, &notes) == nil && len(notes.Texts) > 0 {
					b.WriteString("Notes: ")
					for i, t := range notes.Texts {
						if i > 0 {
							b.WriteString(" ")
						}
						b.WriteString(strings.TrimSpace(t))
					}
					b.WriteString("\n")
				}
			}
		}
		b.WriteString("\n")
	}
	return strings.TrimSpace(b.String()), nil
}

// selectRange parses a spec like "1-10" or "1,3,5-7" against the sorted
// list of numbers actually present, returning the matching subset in
// order. An empty spec (or one that matches nothing) returns nums
// unchanged -- an unparseable/out-of-range request should degrade to
// "show everything," not "show nothing."
func selectRange(nums []int, spec string) []int {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nums
	}
	want := map[int]bool{}
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if lo, hi, ok := strings.Cut(part, "-"); ok {
			loN, errLo := strconv.Atoi(strings.TrimSpace(lo))
			hiN, errHi := strconv.Atoi(strings.TrimSpace(hi))
			if errLo == nil && errHi == nil {
				for n := loN; n <= hiN; n++ {
					want[n] = true
				}
				continue
			}
		}
		if n, err := strconv.Atoi(part); err == nil {
			want[n] = true
		}
	}
	if len(want) == 0 {
		return nums
	}
	out := make([]int, 0, len(want))
	for _, n := range nums {
		if want[n] {
			out = append(out, n)
		}
	}
	if len(out) == 0 {
		return nums
	}
	return out
}

func readZipFileNamed(r *zip.ReadCloser, name string) ([]byte, error) {
	for _, f := range r.File {
		if f.Name == name {
			return readZipFile(f)
		}
	}
	return nil, fmt.Errorf("missing %s", name)
}

func readZipFile(f *zip.File) ([]byte, error) {
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	return io.ReadAll(rc)
}
