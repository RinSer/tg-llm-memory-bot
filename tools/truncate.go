package tools

// MaxResultRunes caps how much text a single tool result may contribute
// to the conversation once it's fed back to the model -- without this, a
// large search result page or file could blow up the context on every
// subsequent turn within the history window.
const MaxResultRunes = 8000

// Truncate caps s to at most max runes (MaxResultRunes if max <= 0),
// appending a marker so the model (and, transitively, the user) can tell
// the result was cut rather than genuinely ending there.
func Truncate(s string, max int) string {
	if max <= 0 {
		max = MaxResultRunes
	}
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max]) + "\n…[truncated]"
}
