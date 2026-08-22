package telegram

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"time"

	"github.com/go-telegram/bot"
	"github.com/go-telegram/bot/models"
)

// emptyReplyText is substituted for a genuinely empty model reply -- an
// empty string is itself rejected by Telegram with a 400, so silently
// sending "" would fail exactly the same invisible way this package exists
// to fix.
const emptyReplyText = "(empty reply)"

// notModifiedSubstring is how Telegram reports a no-op edit (the text is
// byte-identical to what's already there). It's not a failure worth
// retrying or logging -- see api docs for editMessageText.
const notModifiedSubstring = "message is not modified"

// maxRetries bounds how many times Send/Edit will retry a single API call
// after a 429. Telegram's RetryAfter is honored for the wait between
// attempts; this just caps how long a single call can stall the caller.
const maxRetries = 3

// TGBot is the subset of *bot.Bot that Sender depends on, so tests can point
// it at an httptest server without any production-side seam -- bot.New with
// bot.WithServerURL(httptest.URL) already satisfies this in full.
type TGBot interface {
	SendMessage(ctx context.Context, params *bot.SendMessageParams) (*models.Message, error)
	EditMessageText(ctx context.Context, params *bot.EditMessageTextParams) (*models.Message, error)
}

// Sender is the single place every outbound Telegram write goes through.
// It splits oversized text, retries on rate limiting, and logs every
// failure instead of discarding it -- replacing the bare b.SendMessage /
// b.EditMessageText calls that used to be scattered across main.go.
type Sender struct {
	Bot TGBot
	Log *slog.Logger

	// SplitLimit overrides SafeMessageRunes for tests; zero means use the
	// package default.
	SplitLimit int
}

func NewSender(b TGBot, log *slog.Logger) *Sender {
	if log == nil {
		log = slog.Default()
	}
	return &Sender{Bot: b, Log: log}
}

func (s *Sender) limit() int {
	if s.SplitLimit > 0 {
		return s.SplitLimit
	}
	return SafeMessageRunes
}

// Send splits text as needed and sends it as one or more messages,
// returning the id of every message sent in order. keyboard, if non-nil, is
// attached to the last chunk only.
func (s *Sender) Send(ctx context.Context, chatID int64, text string, keyboard *models.InlineKeyboardMarkup) ([]int, error) {
	chunks := s.chunksOf(text)
	ids := make([]int, 0, len(chunks))
	for i, chunk := range chunks {
		params := &bot.SendMessageParams{ChatID: chatID, Text: chunk}
		if keyboard != nil && i == len(chunks)-1 {
			params.ReplyMarkup = *keyboard
		}
		msg, err := s.sendWithRetry(ctx, params)
		if err != nil {
			s.logFailure("SendMessage", chatID, 0, len(chunk), err)
			return ids, err
		}
		ids = append(ids, msg.ID)
	}
	return ids, nil
}

// Edit replaces messageID's text. If text fits in one message it's a plain
// edit; if it doesn't, the first chunk edits messageID and the remainder is
// sent as follow-up messages, so a long reply is never silently dropped by
// Telegram's 4096-character ceiling the way it was before this package
// existed.
func (s *Sender) Edit(ctx context.Context, chatID int64, messageID int, text string) error {
	chunks := s.chunksOf(text)
	if len(chunks) == 0 {
		chunks = []string{emptyReplyText}
	}

	_, err := s.editWithRetry(ctx, &bot.EditMessageTextParams{
		ChatID:    chatID,
		MessageID: messageID,
		Text:      chunks[0],
	})
	if err != nil && !isNotModified(err) {
		s.logFailure("EditMessageText", chatID, messageID, len(chunks[0]), err)
		return err
	}

	if len(chunks) > 1 {
		if _, err := s.Send(ctx, chatID, strings.Join(chunks[1:], ""), nil); err != nil {
			return err
		}
	}
	return nil
}

// EditKeyboard replaces messageID's text and inline keyboard in a single,
// non-splitting edit. It's for short UI prompts (model pickers, the
// /compact confirmation) that are never at risk of exceeding Telegram's
// limit, unlike a model's reply -- Edit is for that case.
func (s *Sender) EditKeyboard(ctx context.Context, chatID int64, messageID int, text string, keyboard *models.InlineKeyboardMarkup) error {
	if keyboard == nil {
		return s.editExact(ctx, chatID, messageID, text)
	}
	params := &bot.EditMessageTextParams{ChatID: chatID, MessageID: messageID, Text: text, ReplyMarkup: *keyboard}
	_, err := s.editWithRetry(ctx, params)
	if err != nil && !isNotModified(err) {
		s.logFailure("EditMessageText", chatID, messageID, len(text), err)
		return err
	}
	return nil
}

// editExact performs a single, non-splitting, non-truncating edit -- the
// caller is expected to have already sized text correctly (e.g. one chunk
// of a Split result). Shared by EditKeyboard and Stream's chunk-sealing/
// Finish, both of which already have exact, final text to deliver.
func (s *Sender) editExact(ctx context.Context, chatID int64, messageID int, text string) error {
	_, err := s.editWithRetry(ctx, &bot.EditMessageTextParams{ChatID: chatID, MessageID: messageID, Text: text})
	if err != nil && !isNotModified(err) {
		s.logFailure("EditMessageText", chatID, messageID, len(text), err)
		return err
	}
	return nil
}

func (s *Sender) chunksOf(text string) []string {
	chunks := Split(text, s.limit())
	if len(chunks) == 0 {
		chunks = []string{emptyReplyText}
	}
	return chunks
}

func (s *Sender) sendWithRetry(ctx context.Context, params *bot.SendMessageParams) (*models.Message, error) {
	var lastErr error
	for attempt := 0; attempt <= maxRetries; attempt++ {
		msg, err := s.Bot.SendMessage(ctx, params)
		if err == nil {
			return msg, nil
		}
		lastErr = err
		if !s.waitForRetry(ctx, err) {
			return nil, err
		}
	}
	return nil, lastErr
}

func (s *Sender) editWithRetry(ctx context.Context, params *bot.EditMessageTextParams) (*models.Message, error) {
	var lastErr error
	for attempt := 0; attempt <= maxRetries; attempt++ {
		msg, err := s.Bot.EditMessageText(ctx, params)
		if err == nil {
			return msg, nil
		}
		if isNotModified(err) {
			return nil, err
		}
		lastErr = err
		if !s.waitForRetry(ctx, err) {
			return nil, err
		}
	}
	return nil, lastErr
}

// waitForRetry reports whether err is a rate-limit error worth retrying,
// and if so blocks for the server-specified RetryAfter (or ctx
// cancellation, whichever comes first).
func (s *Sender) waitForRetry(ctx context.Context, err error) bool {
	if !bot.IsTooManyRequestsError(err) {
		return false
	}
	var tmr *bot.TooManyRequestsError
	wait := time.Second
	if errors.As(err, &tmr) && tmr.RetryAfter > 0 {
		wait = time.Duration(tmr.RetryAfter) * time.Second
	}
	select {
	case <-time.After(wait):
		return true
	case <-ctx.Done():
		return false
	}
}

func isNotModified(err error) bool {
	return err != nil && strings.Contains(err.Error(), notModifiedSubstring)
}

func (s *Sender) logFailure(method string, chatID int64, messageID, textLen int, err error) {
	s.Log.Error("telegram API call failed",
		"method", method,
		"chat_id", chatID,
		"message_id", messageID,
		"text_len", textLen,
		"error", err,
	)
}

// EditPreview does a single, non-splitting edit of messageID: unlike Edit,
// it never sends follow-up messages for overflow -- the caller (Stream) is
// responsible for keeping the live-updating message under the limit by
// sealing completed chunks into their own messages before this is ever
// called with more than a chunk's worth of text. The hard truncation below
// is a last-resort safety net, not a normal code path: it should never
// actually trigger, and logs a warning if it does, since it would mean
// that invariant broke somewhere.
func (s *Sender) EditPreview(ctx context.Context, chatID int64, messageID int, text string) error {
	if limit := s.limit(); len([]rune(text)) > limit {
		s.Log.Warn("preview text exceeded the limit -- sealing invariant violated, hard-truncating as a last resort",
			"chat_id", chatID, "message_id", messageID, "text_runes", len([]rune(text)), "limit", limit)
		text = string([]rune(text)[:limit])
	}
	_, err := s.editWithRetry(ctx, &bot.EditMessageTextParams{
		ChatID:    chatID,
		MessageID: messageID,
		Text:      text,
	})
	if err != nil && !isNotModified(err) {
		s.logFailure("EditMessageText(preview)", chatID, messageID, len(text), err)
		return err
	}
	return nil
}
