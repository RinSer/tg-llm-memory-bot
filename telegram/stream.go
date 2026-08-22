package telegram

import (
	"context"
	"strings"
	"sync"
	"time"
)

// DefaultLoadingFrames cycle in the placeholder message shown before the
// model's first chunk arrives.
var DefaultLoadingFrames = []string{
	"\U0001F914 Thinking",
	"\U0001F914 Thinking.",
	"\U0001F914 Thinking..",
	"\U0001F914 Thinking...",
}

// StreamConfig tunes a Stream's timing. Zero values fall back to sane
// defaults in NewStream.
type StreamConfig struct {
	// EditInterval is how often the placeholder is updated. Telegram
	// throttles edits to roughly one per second per message; the default
	// (1200ms) stays under that budget instead of the 500ms this replaced,
	// which was drawing 429s on long generations.
	EditInterval time.Duration

	// RevealRunesPerTick caps how much of the buffered-so-far text is
	// revealed per tick, for a steady typewriter effect instead of the
	// text jumping in bursts. Generation finishing early still snaps the
	// rest in via the final Finish call.
	RevealRunesPerTick int

	// StallTimeout fires OnStall if no Append/SetStatus call has happened
	// for this long -- the signal that the upstream connection died
	// mid-generation rather than merely being slow. Zero disables the
	// watchdog.
	StallTimeout time.Duration

	// LoadingFrames overrides DefaultLoadingFrames.
	LoadingFrames []string
}

const (
	defaultEditInterval  = 1200 * time.Millisecond
	defaultRevealPerTick = 80
	streamCursor         = " ▌"
)

func (c StreamConfig) withDefaults() StreamConfig {
	if c.EditInterval <= 0 {
		c.EditInterval = defaultEditInterval
	}
	if c.RevealRunesPerTick <= 0 {
		c.RevealRunesPerTick = defaultRevealPerTick
	}
	if len(c.LoadingFrames) == 0 {
		c.LoadingFrames = DefaultLoadingFrames
	}
	return c
}

// Stream drives a live-updating Telegram placeholder message while a model
// generates a reply: it shows a rotating "thinking" indicator until the
// first chunk arrives, then a gradually-revealed prefix of the
// accumulated text (or the latest tool-call status line), until Finish is
// called.
//
// A reply that grows past Telegram's message-length limit is never
// truncated or hidden behind an ellipsis: as the generated text crosses a
// stable chunk boundary (see Split), that chunk is sealed into its own
// permanent message -- one final, non-splitting edit, never touched again
// -- and a new message is opened to keep streaming into. This exploits
// Split's own guarantee that every chunk before the last one is stable:
// appending more text later never revises an earlier chunk's boundary, so
// it's always safe to freeze everything except the last chunk as soon as
// it exists.
//
// It replaces the old streamBuffer + startStreamingIndicator pair in
// main.go. The key behavioral fix in Finish/Stop is that both join the
// ticking goroutine before returning, so a tick's in-flight edit can never
// land after the caller's own final delivery and clobber it -- which is
// exactly the race that caused long replies to appear to hang.
type Stream struct {
	sender *Sender
	chatID int64
	cfg    StreamConfig

	mu sync.Mutex
	// fullText is every rune Append has ever accumulated -- the complete,
	// authoritative record of what the model has produced, never
	// truncated. sealed is how many of Split(fullText, limit)'s chunks
	// have already been frozen into their own finalized messages.
	fullText strings.Builder
	sealed   int

	status   string
	revealed int // rune-index into the *current* (unsealed, still-growing) chunk
	lastMsg  string
	lastBeat time.Time

	// activeMessageID is the message currently being edited -- the initial
	// placeholder, or whatever message sealing most recently opened.
	activeMessageID int

	stopOnce sync.Once
	done     chan struct{}
	finished chan struct{}
}

// NewStream creates a Stream targeting an already-sent placeholder message.
// It does not start ticking until Start is called.
func NewStream(sender *Sender, chatID int64, messageID int, cfg StreamConfig) *Stream {
	cfg = cfg.withDefaults()
	return &Stream{
		sender:          sender,
		chatID:          chatID,
		activeMessageID: messageID,
		cfg:             cfg,
		lastMsg:         cfg.LoadingFrames[0],
		lastBeat:        time.Now(),
		done:            make(chan struct{}),
		finished:        make(chan struct{}),
	}
}

// Append accumulates a chunk of generated text and marks the stream as
// alive (resetting the stall watchdog).
func (s *Stream) Append(chunk string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.fullText.WriteString(chunk)
	s.status = ""
	s.lastBeat = time.Now()
}

// SetStatus shows a status line (e.g. "\U0001F50E Searching: golang generics") in
// place of the text-so-far, for the duration of a tool call. It also counts
// as activity for the stall watchdog. An empty status reverts to showing
// the accumulated text.
func (s *Stream) SetStatus(status string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.status = status
	s.lastBeat = time.Now()
}

// GeneratedText returns everything Append has accumulated so far, in full
// -- the model's real output regardless of whether generation ultimately
// succeeds. Callers use this to preserve partial content when a later
// error would otherwise discard it (a long, mostly-complete reply
// shouldn't vanish just because the last few words never arrived).
func (s *Stream) GeneratedText() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.fullText.String()
}

// Start begins the edit ticker. onStall, if non-nil, is invoked at most
// once, from the ticker goroutine, if StallTimeout elapses with no
// Append/SetStatus activity -- callers use it to cancel the generation
// context on a dead connection instead of hanging forever.
func (s *Stream) Start(ctx context.Context, onStall func()) {
	go s.run(ctx, onStall)
}

func (s *Stream) run(ctx context.Context, onStall func()) {
	defer close(s.finished)

	ticker := time.NewTicker(s.cfg.EditInterval)
	defer ticker.Stop()

	frame := 0
	stalled := false
	for {
		select {
		case <-s.done:
			return
		case <-ctx.Done():
			return
		case <-ticker.C:
			if s.cfg.StallTimeout > 0 && !stalled {
				s.mu.Lock()
				idle := time.Since(s.lastBeat)
				s.mu.Unlock()
				if idle >= s.cfg.StallTimeout {
					stalled = true
					if onStall != nil {
						onStall()
					}
					continue
				}
			}

			s.sealStableChunks(ctx)

			text, isFrame := s.nextDisplay(&frame)
			if text == s.lastMsg {
				continue
			}
			s.lastMsg = text
			_ = s.sender.EditPreview(ctx, s.chatID, s.currentMessageID(), text)
			_ = isFrame
		}
	}
}

func (s *Stream) currentMessageID() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.activeMessageID
}

// sealStableChunks freezes every chunk of the generated text so far that
// Split guarantees is already final (every chunk except the last), if it
// hasn't been sealed yet: an exact, non-splitting, cursor-free edit of the
// currently-active message, followed by opening a new message to keep
// streaming into. A burst of text that crosses more than one chunk
// boundary between ticks seals all of them in order.
func (s *Stream) sealStableChunks(ctx context.Context) {
	for {
		s.mu.Lock()
		chunks := Split(s.fullText.String(), s.sender.limit())
		if s.sealed >= len(chunks)-1 {
			// Nothing new is stable yet -- at most one (still-growing)
			// chunk exists beyond what's already sealed.
			s.mu.Unlock()
			return
		}
		toSeal := chunks[s.sealed]
		activeID := s.activeMessageID
		s.mu.Unlock()

		if err := s.sender.editExact(ctx, s.chatID, activeID, toSeal); err != nil {
			// Leave it unsealed -- the next tick will retry the same
			// chunk rather than silently skipping content.
			return
		}

		ids, err := s.sender.Send(ctx, s.chatID, s.cfg.LoadingFrames[0], nil)
		if err != nil || len(ids) == 0 {
			return
		}

		s.mu.Lock()
		s.sealed++
		s.activeMessageID = ids[0]
		s.revealed = 0
		s.lastMsg = "" // force at least one edit on the freshly opened message
		s.mu.Unlock()
	}
}

// nextDisplay computes what the active message should show on this tick:
// a status line if one is set, else a revealed prefix of the current
// (unsealed) chunk with a trailing cursor, else the next rotating loading
// frame.
func (s *Stream) nextDisplay(frame *int) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.status != "" {
		return s.status, false
	}

	chunks := Split(s.fullText.String(), s.sender.limit())
	var current string
	if s.sealed < len(chunks) {
		current = chunks[s.sealed]
	}

	available := []rune(current)
	if len(available) == 0 {
		*frame = (*frame + 1) % len(s.cfg.LoadingFrames)
		return s.cfg.LoadingFrames[*frame], true
	}
	s.revealed = min(s.revealed+s.cfg.RevealRunesPerTick, len(available))
	return string(available[:s.revealed]) + streamCursor, false
}

// Stop halts the ticker and blocks until its goroutine has exited, so no
// further preview edit can race with whatever the caller sends next. Safe
// to call more than once. Callers delivering a final reply should use
// Finish instead, which calls Stop and then delivers the result;  Stop
// alone is for callers (and tests) that just need the ticker halted.
func (s *Stream) Stop() {
	s.stopOnce.Do(func() { close(s.done) })
	<-s.finished
}

// Finish stops the ticker (the same join guarantee as Stop) and delivers
// finalText as the definitive, complete reply. Whatever has already been
// sealed into earlier finalized messages is left untouched; only the
// remainder is delivered -- one final exact edit to the still-open active
// message, plus any further messages if it's still too long -- using the
// exact same Split boundaries as everything sealed during streaming, so
// no word or sentence is ever broken across messages and no content is
// hidden or dropped.
//
// finalText must be GeneratedText() or an extension of it (e.g. with a
// short error note appended after a failure) -- see main.go's error
// handling, which preserves partial output this way instead of discarding
// it. Finish trusts that whatever's already sealed is still a correct
// prefix of finalText and does not re-verify this.
func (s *Stream) Finish(ctx context.Context, finalText string) error {
	s.Stop()

	s.mu.Lock()
	sealed := s.sealed
	activeID := s.activeMessageID
	s.mu.Unlock()

	chunks := Split(finalText, s.sender.limit())
	if len(chunks) == 0 {
		chunks = []string{emptyReplyText}
	}
	if sealed >= len(chunks) {
		sealed = len(chunks) - 1
	}

	if err := s.sender.editExact(ctx, s.chatID, activeID, chunks[sealed]); err != nil {
		return err
	}
	for _, chunk := range chunks[sealed+1:] {
		if _, err := s.sender.Send(ctx, s.chatID, chunk, nil); err != nil {
			return err
		}
	}
	return nil
}
