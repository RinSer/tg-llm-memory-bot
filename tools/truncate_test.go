package tools

import (
	"strings"
	"testing"
)

func TestTruncateShortStringUnchanged(t *testing.T) {
	if got := Truncate("short", 100); got != "short" {
		t.Fatalf("got %q", got)
	}
}

func TestTruncateLongStringCutWithMarker(t *testing.T) {
	long := strings.Repeat("x", 100)
	got := Truncate(long, 10)
	if !strings.HasPrefix(got, strings.Repeat("x", 10)) {
		t.Fatalf("expected the first 10 runes preserved, got %q", got)
	}
	if !strings.Contains(got, "truncated") {
		t.Fatalf("expected a truncation marker, got %q", got)
	}
}

func TestTruncateDefaultsToMaxResultRunes(t *testing.T) {
	long := strings.Repeat("x", MaxResultRunes+500)
	got := Truncate(long, 0)
	// The result includes the marker text, so just check it's
	// meaningfully shorter than the input and starts correctly.
	if len(got) >= len(long) {
		t.Fatalf("expected truncation with max<=0 defaulting to MaxResultRunes")
	}
	if !strings.HasPrefix(got, strings.Repeat("x", 100)) {
		t.Fatalf("expected content preserved at the start")
	}
}
