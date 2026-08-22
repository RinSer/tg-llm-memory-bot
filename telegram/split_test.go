package telegram

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestSplitShortTextIsSingleChunk(t *testing.T) {
	got := Split("hello world", 100)
	if len(got) != 1 || got[0] != "hello world" {
		t.Fatalf("got %#v", got)
	}
}

func TestSplitEmptyYieldsNil(t *testing.T) {
	if got := Split("", 100); got != nil {
		t.Fatalf("want nil, got %#v", got)
	}
}

func TestSplitEachChunkWithinLimit(t *testing.T) {
	var b strings.Builder
	for i := 0; i < 500; i++ {
		b.WriteString("This is sentence number ")
		b.WriteString(strings.Repeat("x", 5))
		b.WriteString(". ")
	}
	text := b.String()
	limit := 200
	chunks := Split(text, limit)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks, got %d", len(chunks))
	}
	for i, c := range chunks {
		if n := utf8.RuneCountInString(c); n > limit {
			t.Fatalf("chunk %d has %d runes, exceeds limit %d: %q", i, n, limit, c)
		}
	}
	// Reassembling (allowing for whitespace normalization at cut points)
	// must not lose any non-whitespace content.
	joined := strings.Join(chunks, "")
	strip := func(s string) string {
		return strings.Join(strings.Fields(s), " ")
	}
	if strip(joined) != strip(text) {
		t.Fatalf("content lost across split")
	}
}

func TestSplitPrefersParagraphBoundary(t *testing.T) {
	para1 := strings.Repeat("a", 50)
	para2 := strings.Repeat("b", 50)
	text := para1 + "\n\n" + para2
	chunks := Split(text, 60)
	if len(chunks) != 2 {
		t.Fatalf("expected 2 chunks, got %d: %#v", len(chunks), chunks)
	}
	if chunks[0] != para1 {
		t.Fatalf("chunk 0 = %q, want %q", chunks[0], para1)
	}
	if chunks[1] != para2 {
		t.Fatalf("chunk 1 = %q, want %q", chunks[1], para2)
	}
}

func TestSplitHardCutsSingleOversizedToken(t *testing.T) {
	text := strings.Repeat("x", 500)
	chunks := Split(text, 100)
	if len(chunks) != 5 {
		t.Fatalf("expected 5 hard-cut chunks, got %d", len(chunks))
	}
	for i, c := range chunks {
		if utf8.RuneCountInString(c) > 100 {
			t.Fatalf("chunk %d exceeds limit: %d runes", i, utf8.RuneCountInString(c))
		}
	}
	if strings.Join(chunks, "") != text {
		t.Fatalf("hard-cut chunks don't reassemble exactly")
	}
}

func TestSplitReopensCodeFenceAcrossChunks(t *testing.T) {
	code := strings.Repeat("line_of_code_here\n", 30)
	text := "intro\n\n```go\n" + code + "```\n\noutro"
	limit := 100
	chunks := Split(text, limit)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks, got %d", len(chunks))
	}

	openFences := 0
	for i, c := range chunks {
		if utf8.RuneCountInString(c) > limit {
			t.Fatalf("chunk %d exceeds limit (%d runes)", i, utf8.RuneCountInString(c))
		}
		for _, line := range strings.Split(c, "\n") {
			if strings.HasPrefix(strings.TrimSpace(line), "```") {
				openFences++
			}
		}
	}
	// Every fence open must be balanced by a close, whether original or
	// synthetic -- an odd count means some chunk renders as a dangling
	// unterminated code block in the Telegram client.
	if openFences%2 != 0 {
		t.Fatalf("unbalanced fence markers across chunks: %d total", openFences)
	}

	// The chunk that starts mid-code-block must reopen with the same
	// language tag it was cut from.
	sawReopen := false
	for _, c := range chunks[1:] {
		if strings.HasPrefix(c, "```go\n") {
			sawReopen = true
		}
	}
	if !sawReopen {
		t.Fatalf("expected a later chunk to reopen with ```go, chunks: %#v", chunks)
	}
}

func TestSplitMultiByteRunes(t *testing.T) {
	// Emoji and CJK characters: each rune here costs multiple UTF-16 units
	// or bytes, but Split counts runes, so limit=5 must yield 5-rune chunks.
	text := strings.Repeat("😀", 12)
	chunks := Split(text, 5)
	total := 0
	for _, c := range chunks {
		n := utf8.RuneCountInString(c)
		if n > 5 {
			t.Fatalf("chunk exceeds rune limit: %d", n)
		}
		total += n
	}
	if total != 12 {
		t.Fatalf("lost runes: total %d, want 12", total)
	}
}

func TestSplitDefaultsToSafeLimitOnNonPositive(t *testing.T) {
	text := strings.Repeat("a", SafeMessageRunes+100)
	chunks := Split(text, 0)
	for _, c := range chunks {
		if utf8.RuneCountInString(c) > SafeMessageRunes {
			t.Fatalf("chunk exceeds SafeMessageRunes with limit=0")
		}
	}
	if len(chunks) < 2 {
		t.Fatalf("expected split with default limit")
	}
}

func TestSplitNoLeadingBlankChunks(t *testing.T) {
	text := strings.Repeat("word ", 40) + "\n\n" + strings.Repeat("more ", 40)
	chunks := Split(text, 80)
	for i, c := range chunks {
		if strings.HasPrefix(c, "\n") || strings.HasPrefix(c, " ") {
			t.Fatalf("chunk %d has leading whitespace: %q", i, c)
		}
	}
}
