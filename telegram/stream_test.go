package telegram

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestStreamStopJoinsBeforeReturning(t *testing.T) {
	// Regression guard for the original bug: stopStreaming() used to be a
	// bare cancel() with no join, so an in-flight tick edit could land
	// after the caller's own final edit and clobber the completed reply.
	// This test drives many start/append/stop cycles against a Sender
	// whose EditPreview call is artificially slow, and asserts that once
	// Stop() returns, no further edit for that stream is ever recorded --
	// i.e. the final edit the caller does immediately after Stop() can
	// never be overwritten by a straggling tick.
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)

	for i := 0; i < 20; i++ {
		st := NewStream(s, 1, 99, StreamConfig{EditInterval: time.Millisecond})
		ctx, cancel := context.WithCancel(context.Background())
		st.Start(ctx, nil)
		st.Append("some generated text")
		time.Sleep(3 * time.Millisecond) // let a few ticks fire
		st.Stop()

		before := recordedEditCount(ft)
		time.Sleep(20 * time.Millisecond) // long enough for a straggler, if any
		after := recordedEditCount(ft)
		if after != before {
			t.Fatalf("iteration %d: edit landed after Stop() returned (before=%d after=%d)", i, before, after)
		}
		cancel()
	}
}

func recordedEditCount(ft *fakeTelegram) int {
	ft.mu.Lock()
	defer ft.mu.Unlock()
	return len(ft.edits)
}

func TestStreamShowsLoadingFramesBeforeFirstChunk(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	time.Sleep(15 * time.Millisecond)
	st.Stop()

	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.edits) == 0 {
		t.Fatalf("expected at least one loading-frame edit")
	}
	found := false
	for _, e := range ft.edits {
		for _, frame := range DefaultLoadingFrames {
			if e == frame {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("expected a loading frame among edits, got %#v", ft.edits)
	}
}

func TestStreamRevealsAppendedText(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 1000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	st.Append("hello world")
	time.Sleep(15 * time.Millisecond)
	st.Stop()

	ft.mu.Lock()
	defer ft.mu.Unlock()
	found := false
	for _, e := range ft.edits {
		if strings.Contains(e, "hello world") {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected an edit containing the appended text, got %#v", ft.edits)
	}
}

func TestStreamStatusOverridesTextPreview(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 1000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	st.Append("partial answer")
	st.SetStatus("\U0001F50E Searching: golang generics")
	time.Sleep(15 * time.Millisecond)
	st.Stop()

	ft.mu.Lock()
	defer ft.mu.Unlock()
	sawStatus := false
	for _, e := range ft.edits {
		if strings.Contains(e, "Searching") {
			sawStatus = true
		}
		if strings.Contains(e, "partial answer") {
			t.Fatalf("text preview leaked through while a status was set: %q", e)
		}
	}
	if !sawStatus {
		t.Fatalf("expected the status line to be shown, got %#v", ft.edits)
	}
}

func TestStreamPreviewNeverExceedsLimit(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 50
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 10000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	st.Append(strings.Repeat("x", 500))
	time.Sleep(15 * time.Millisecond)
	st.Stop()

	ft.mu.Lock()
	defer ft.mu.Unlock()
	for _, e := range ft.edits {
		if len([]rune(e)) > 50 {
			t.Fatalf("preview edit exceeded the limit: %d runes: %q", len([]rune(e)), e)
		}
	}
}

func TestStreamStallWatchdogFires(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{
		EditInterval: 2 * time.Millisecond,
		StallTimeout: 5 * time.Millisecond,
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var mu sync.Mutex
	fired := false
	st.Start(ctx, func() {
		mu.Lock()
		fired = true
		mu.Unlock()
	})
	// No Append/SetStatus calls at all -- should stall.
	time.Sleep(30 * time.Millisecond)
	st.Stop()

	mu.Lock()
	defer mu.Unlock()
	if !fired {
		t.Fatalf("expected the stall watchdog to fire")
	}
}

func TestStreamNoStallWhenActivityContinues(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{
		EditInterval: 2 * time.Millisecond,
		StallTimeout: 20 * time.Millisecond,
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var mu sync.Mutex
	fired := false
	st.Start(ctx, func() {
		mu.Lock()
		fired = true
		mu.Unlock()
	})
	stop := make(chan struct{})
	go func() {
		t := time.NewTicker(3 * time.Millisecond)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				st.Append("x")
			}
		}
	}()
	time.Sleep(40 * time.Millisecond)
	close(stop)
	st.Stop()

	mu.Lock()
	defer mu.Unlock()
	if fired {
		t.Fatalf("stall watchdog fired despite continuous activity")
	}
}

// finalEditPerMessage collapses a fakeTelegram's recorded edits down to the
// *last* edit made to each distinct message id, in the order each id was
// first touched -- i.e. what a Telegram user would actually see as the
// permanent content of each message once streaming settles, regardless of
// how many transient reveal edits preceded it.
func finalEditPerMessage(ft *fakeTelegram) []string {
	ft.mu.Lock()
	defer ft.mu.Unlock()

	order := []int{}
	seen := map[int]bool{}
	last := map[int]string{}
	for i, id := range ft.editIDs {
		if !seen[id] {
			seen[id] = true
			order = append(order, id)
		}
		last[id] = ft.edits[i]
	}
	out := make([]string, len(order))
	for i, id := range order {
		out[i] = last[id]
	}
	return out
}

// TestStreamSealsCompletedChunksIntoSeparateMessages is the core
// regression guard for the "long replies must split into multiple
// messages, never hide content behind an ellipsis" fix. With a small
// SplitLimit, a burst of text spanning several chunks must produce
// separate SendMessage calls for the completed chunks -- and, critically,
// the message each completed chunk was sealed into must never be edited
// again afterward (its last edit for that id is the seal itself).
func TestStreamSealsCompletedChunksIntoSeparateMessages(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 40

	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 10000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)

	// Comfortably more than three chunks' worth at the 40-rune limit.
	long := strings.Repeat("word ", 60) // 300 runes
	st.Append(long)
	time.Sleep(30 * time.Millisecond) // let several ticks -- and seals -- happen
	st.Stop()

	ft.mu.Lock()
	sendCount := len(ft.sends)
	ft.mu.Unlock()
	if sendCount == 0 {
		t.Fatal("expected sealing to open at least one new message via SendMessage, got none")
	}

	// Every message that was sealed (i.e. every id except whichever is
	// still the live/active one) must never be edited again after its
	// seal -- check by ensuring each id's *last* edit is a complete,
	// cursor-free chunk (no trailing " ▌"), which only a seal or Finish
	// edit ever produces; a still-live reveal edit always carries the
	// cursor.
	final := finalEditPerMessage(ft)
	for i, text := range final {
		if i == len(final)-1 {
			continue // the still-active message may legitimately end with a cursor
		}
		if strings.HasSuffix(text, streamCursor) {
			t.Fatalf("message %d's final recorded edit still carries a reveal cursor -- it was sealed incorrectly: %q", i, text)
		}
	}
}

// TestStreamNeverLosesOrHidesContent is the strongest guard against the
// live bug this fix addresses: it streams a long reply incrementally (as
// real chunks would arrive), lets sealing run mid-stream, then Finishes
// with the complete text -- and asserts that concatenating every
// message's final content, in order, reconstructs *exactly* what
// telegram.Split itself would produce for the whole text in one pass (the
// ground truth for "no content lost, no word/sentence broken"), and that
// no ellipsis ever appears anywhere, since content must never be hidden.
func TestStreamNeverLosesOrHidesContent(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 60

	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 10000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)

	paragraphs := []string{
		"This is the first paragraph of a long reply, long enough on its own to matter for splitting.",
		"Here is a second paragraph, continuing the essay with more detail and more words to push past the limit.",
		"And a third paragraph to be sure multiple chunks and multiple messages are really involved here.",
	}
	full := strings.Join(paragraphs, "\n\n")

	// Stream it in small, fixed-size pieces like a real model's token
	// chunks would arrive -- NOT split on whitespace, which would corrupt
	// the very paragraph breaks ("\n\n") this test needs intact.
	runes := []rune(full)
	const pieceSize = 7
	for i := 0; i < len(runes); i += pieceSize {
		end := min(i+pieceSize, len(runes))
		st.Append(string(runes[i:end]))
		time.Sleep(time.Millisecond)
	}
	time.Sleep(10 * time.Millisecond)

	if err := st.Finish(ctx, full); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	want := strings.Join(Split(full, 60), "")
	got := strings.Join(finalEditPerMessage(ft), "")
	if got != want {
		t.Fatalf("reconstructed delivered content doesn't match Split's own output:\ngot:  %q\nwant: %q", got, want)
	}

	ft.mu.Lock()
	defer ft.mu.Unlock()
	for _, e := range ft.edits {
		if strings.Contains(e, "…") {
			t.Fatalf("an edit hid content behind an ellipsis, which must never happen: %q", e)
		}
	}
	for _, sMsg := range ft.sends {
		if strings.Contains(sMsg, "…") {
			t.Fatalf("a sent message hid content behind an ellipsis, which must never happen: %q", sMsg)
		}
	}
}

// TestStreamFinishOnEmptyGenerationUsesPlaceholder guards the edge case
// where generation produced nothing at all before Finish is called (e.g.
// an immediate failure) -- it must fall back to the same empty-reply
// placeholder Sender.Edit already uses, not send an empty (rejected by
// Telegram) message.
func TestStreamFinishOnEmptyGenerationUsesPlaceholder(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	time.Sleep(5 * time.Millisecond)

	if err := st.Finish(ctx, ""); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	final := finalEditPerMessage(ft)
	if len(final) != 1 || final[0] != emptyReplyText {
		t.Fatalf("expected the empty-reply placeholder as the final edit, got %#v", final)
	}
}

// TestStreamFinishDeliversRemainderWithoutOverSealing confirms Finish
// correctly finalizes a stream that never crossed the split limit at all
// -- a normal short reply -- with exactly one edit and no spurious
// follow-up messages.
func TestStreamFinishDeliversRemainderWithoutOverSealing(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{EditInterval: 2 * time.Millisecond, RevealRunesPerTick: 1000})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	st.Start(ctx, nil)
	st.Append("a short, ordinary reply")
	time.Sleep(10 * time.Millisecond)

	if err := st.Finish(ctx, "a short, ordinary reply"); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	ft.mu.Lock()
	sendCount := len(ft.sends)
	ft.mu.Unlock()
	if sendCount != 0 {
		t.Fatalf("expected no follow-up messages for a short reply, got %d sends", sendCount)
	}

	final := finalEditPerMessage(ft)
	if len(final) != 1 || final[0] != "a short, ordinary reply" {
		t.Fatalf("expected exactly one final edit with the full reply, got %#v", final)
	}
}

// TestStreamGeneratedTextReturnsEverythingAppended guards the accessor
// main.go relies on to preserve partial content when a later error would
// otherwise discard it.
func TestStreamGeneratedTextReturnsEverythingAppended(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	st := NewStream(s, 1, 99, StreamConfig{})
	st.Append("hello ")
	st.Append("world")
	if got := st.GeneratedText(); got != "hello world" {
		t.Fatalf("GeneratedText() = %q, want %q", got, "hello world")
	}
}
