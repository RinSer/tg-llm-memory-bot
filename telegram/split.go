// Package telegram holds everything that talks to the Telegram Bot API:
// splitting oversized replies, sending/editing with retry, and the
// live-updating placeholder shown while a model generates.
//
// It exists as a package (rather than staying in main.go) so this logic can
// be tested against an httptest server standing in for api.telegram.org --
// see sender_test.go. No test-only seams are added to production types.
package telegram

import (
	"strings"
	"unicode/utf8"
)

// MaxMessageRunes is Telegram's hard per-message text limit. The real limit
// is 4096 UTF-16 code units; counting runes is the conservative proxy
// (a rune is never fewer than one code unit, and only astral-plane
// characters -- emoji -- cost two).
const MaxMessageRunes = 4096

// SafeMessageRunes is the working limit Split is called with. The headroom
// below MaxMessageRunes absorbs surrogate pairs in emoji-heavy text and the
// fence markers Split may add when breaking inside a code block.
const SafeMessageRunes = 3900

// fenceCloseReserve is the room kept free at the end of a chunk for the
// "\n```" that closes a code block left open by the cut.
const fenceCloseReserve = 4

// minBreakFraction guards against a boundary search that finds a break so
// early in the budget that most of the chunk goes to waste. Below this
// fraction of the available space we hard-cut instead.
const minBreakFraction = 2

// Split breaks text into chunks of at most limit runes each, preferring to
// cut on a paragraph break, then a line break, then a sentence end, then a
// word boundary -- hard-cutting only when a single token exceeds the limit.
//
// A code fence left open by a cut is closed at the end of the chunk and
// reopened (with its language) at the start of the next, so no chunk ever
// renders as a half-open code block.
//
// An empty input yields nil; callers decide what to send in that case.
func Split(text string, limit int) []string {
	if limit <= 0 {
		limit = SafeMessageRunes
	}
	if text == "" {
		return nil
	}
	if utf8.RuneCountInString(text) <= limit && !strings.Contains(text, "\n") {
		return []string{text}
	}

	var (
		out      []string
		rest     = []rune(text)
		fenceOn  bool
		fenceLan string
	)

	for len(rest) > 0 {
		prefix := ""
		if fenceOn {
			prefix = "```" + fenceLan + "\n"
		}
		prefixLen := utf8.RuneCountInString(prefix)

		// Whatever is left fits in one final chunk: emit it as-is. No
		// closing fence is added -- an unterminated fence at the very end
		// of the reply is the model's own output, not an artifact of ours.
		if len(rest) <= limit-prefixLen {
			out = append(out, prefix+string(rest))
			break
		}

		reserve := 0
		if fenceOn {
			reserve = fenceCloseReserve
		}
		avail := limit - prefixLen - reserve
		cut := findBreak(rest, avail)
		chunk := string(rest[:cut])
		rest = trimLeadingBlank(rest[cut:])
		chunk = trimTrailingBlank(chunk)

		body := prefix + chunk
		fenceOn, fenceLan = scanFences(body, fenceOn, fenceLan)
		if fenceOn {
			body += "\n```"
		}
		out = append(out, body)
	}
	return out
}

// findBreak returns how many runes of s to take so the cut lands on the
// latest natural boundary at or before max, falling back to max itself.
func findBreak(s []rune, max int) int {
	if max < 1 {
		max = 1
	}
	if len(s) <= max {
		return len(s)
	}
	window := string(s[:max])
	floor := max / minBreakFraction

	// Ordered best-to-worst. Each entry cuts *after* its separator so the
	// separator stays with the chunk that precedes it.
	for _, sep := range []string{"\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "} {
		if i := strings.LastIndex(window, sep); i >= 0 {
			n := utf8.RuneCountInString(window[:i+len(sep)])
			if n >= floor {
				return n
			}
		}
	}
	return max
}

// trimLeadingBlank drops newline/tab runs left stranded at the head of the
// remainder by a cut on a paragraph or line break, so the next chunk
// doesn't open with a blank line. A single space from a sentence/word-level
// cut is deliberately left alone -- see trimTrailingBlank.
func trimLeadingBlank(s []rune) []rune {
	i := 0
	for i < len(s) && (s[i] == '\n' || s[i] == '\t' || s[i] == '\r') {
		i++
	}
	return s[i:]
}

// trimTrailingBlank drops a dangling newline run left at the tail of a
// chunk by a cut on "\n\n" or "\n" -- a chunk shouldn't end with blank
// lines since it's about to become its own Telegram message. A single
// trailing space from a ". "/", "/" " cut is deliberately kept: it's the
// separator between two words that would otherwise silently merge when the
// reply is read as continuous text across the message boundary.
func trimTrailingBlank(s string) string {
	return strings.TrimRight(s, "\t\n\r")
}

// scanFences replays the fence toggles in body over the incoming state and
// reports whether a fence is left open at the end, and with what language.
func scanFences(body string, open bool, lang string) (bool, string) {
	for _, line := range strings.Split(body, "\n") {
		t := strings.TrimSpace(line)
		if !strings.HasPrefix(t, "```") {
			continue
		}
		if open {
			open, lang = false, ""
			continue
		}
		open = true
		lang = strings.TrimSpace(strings.TrimPrefix(t, "```"))
	}
	return open, lang
}
