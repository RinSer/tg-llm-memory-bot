package telegram

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/go-telegram/bot"
)

// fakeTelegram plays the part of api.telegram.org for Sender tests: a real
// *bot.Bot is pointed at it via bot.WithServerURL, so these tests exercise
// the actual request/response wire format rather than a mocked interface.
type fakeTelegram struct {
	mu       sync.Mutex
	sends    []string // Text field of every sendMessage call, in order
	edits    []string // Text field of every editMessageText call, in order
	editIDs  []int    // message_id targeted by each entry in edits, parallel to it
	nextID   int32
	sendCode int    // non-zero: sendMessage responds with this HTTP status once
	editCode int    // non-zero: editMessageText responds with this status once
	editErr  string // description to return alongside editCode
	retryAft int    // retry_after seconds when returning 429
}

func (f *fakeTelegram) handler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var text string
		// go-telegram/bot sends multipart form data, not raw JSON -- pull
		// the "text" field out of the form instead.
		if err := r.ParseMultipartForm(1 << 20); err == nil {
			text = r.FormValue("text")
		}

		switch {
		case strings.Contains(r.URL.Path, "/sendMessage"):
			f.mu.Lock()
			code := f.sendCode
			f.sendCode = 0
			f.mu.Unlock()
			if code != 0 {
				writeTGError(w, code, "rate limited", f.retryAft)
				return
			}
			f.mu.Lock()
			f.sends = append(f.sends, text)
			id := atomic.AddInt32(&f.nextID, 1)
			f.mu.Unlock()
			writeTGOK(w, fmt.Sprintf(`{"message_id":%d,"date":0,"chat":{"id":1,"type":"private"}}`, id))

		case strings.Contains(r.URL.Path, "/editMessageText"):
			f.mu.Lock()
			code := f.editCode
			msg := f.editErr
			f.editCode = 0
			f.mu.Unlock()
			if code != 0 {
				writeTGError(w, code, msg, f.retryAft)
				return
			}
			msgID, _ := strconv.Atoi(r.FormValue("message_id"))
			f.mu.Lock()
			f.edits = append(f.edits, text)
			f.editIDs = append(f.editIDs, msgID)
			f.mu.Unlock()
			writeTGOK(w, fmt.Sprintf(`{"message_id":%d,"date":0,"chat":{"id":1,"type":"private"}}`, msgID))

		default:
			writeTGOK(w, `true`)
		}
	}
}

func writeTGOK(w http.ResponseWriter, result string) {
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprintf(w, `{"ok":true,"result":%s}`, result)
}

func writeTGError(w http.ResponseWriter, code int, desc string, retryAfter int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK) // Telegram reports errors with ok:false, HTTP 200
	fmt.Fprintf(w, `{"ok":false,"error_code":%d,"description":%q,"parameters":{"retry_after":%d}}`,
		code, desc, retryAfter)
}

func newTestSender(t *testing.T, ft *fakeTelegram) *Sender {
	t.Helper()
	srv := httptest.NewServer(ft.handler())
	t.Cleanup(srv.Close)

	b, err := bot.New("test-token", bot.WithServerURL(srv.URL), bot.WithSkipGetMe())
	if err != nil {
		t.Fatalf("bot.New: %v", err)
	}
	return NewSender(b, slog.New(slog.NewTextHandler(io.Discard, nil)))
}

func TestSenderSendSplitsLongText(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 100

	text := strings.Repeat("word ", 60) // well over 100 runes
	ids, err := s.Send(context.Background(), 1, text, nil)
	if err != nil {
		t.Fatalf("Send: %v", err)
	}
	if len(ids) < 2 {
		t.Fatalf("expected multiple messages, got %d", len(ids))
	}
	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.sends) != len(ids) {
		t.Fatalf("sends recorded = %d, want %d", len(ft.sends), len(ids))
	}
	if strings.Join(ft.sends, "") == "" {
		t.Fatalf("no text was actually sent")
	}
}

func TestSenderEditSplitsLongTextIntoEditPlusFollowups(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 50

	text := strings.Repeat("word ", 40)
	if err := s.Edit(context.Background(), 1, 99, text); err != nil {
		t.Fatalf("Edit: %v", err)
	}
	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.edits) != 1 {
		t.Fatalf("expected exactly one edit call, got %d", len(ft.edits))
	}
	if len(ft.sends) == 0 {
		t.Fatalf("expected follow-up sendMessage calls for the overflow, got none")
	}
}

func TestSenderRetriesOnTooManyRequests(t *testing.T) {
	ft := &fakeTelegram{sendCode: http.StatusTooManyRequests, retryAft: 0}
	s := newTestSender(t, ft)

	ids, err := s.Send(context.Background(), 1, "hello", nil)
	if err != nil {
		t.Fatalf("Send should have retried and succeeded, got: %v", err)
	}
	if len(ids) != 1 {
		t.Fatalf("expected 1 message id, got %d", len(ids))
	}
	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.sends) != 1 {
		t.Fatalf("expected the retried send to be recorded once, got %d", len(ft.sends))
	}
}

func TestSenderTreatsNotModifiedAsSuccess(t *testing.T) {
	ft := &fakeTelegram{editCode: http.StatusBadRequest, editErr: "Bad Request: message is not modified"}
	s := newTestSender(t, ft)

	err := s.Edit(context.Background(), 1, 99, "same text")
	if err != nil {
		t.Fatalf("Edit should treat 'message is not modified' as success, got: %v", err)
	}
}

func TestSenderEmptyReplySendsPlaceholderNotEmptyString(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)

	if _, err := s.Send(context.Background(), 1, "", nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.sends) != 1 || ft.sends[0] == "" {
		t.Fatalf("expected a non-empty placeholder to be sent, got %#v", ft.sends)
	}
}

func TestSenderLogsFailureInsteadOfSwallowingIt(t *testing.T) {
	ft := &fakeTelegram{editCode: http.StatusBadRequest, editErr: "Bad Request: message is too long"}
	var buf strings.Builder
	s := newTestSender(t, ft)
	s.Log = slog.New(slog.NewTextHandler(&buf, nil))

	err := s.Edit(context.Background(), 1, 99, "boom")
	if err == nil {
		t.Fatalf("expected Edit to return the error")
	}
	if !strings.Contains(buf.String(), "telegram API call failed") {
		t.Fatalf("expected the failure to be logged, log was: %q", buf.String())
	}
}

func TestSenderEditKeyboardSendsSingleNonSplitEdit(t *testing.T) {
	ft := &fakeTelegram{}
	s := newTestSender(t, ft)
	s.SplitLimit = 10 // deliberately tiny -- EditKeyboard must never split

	err := s.EditKeyboard(context.Background(), 1, 99, "Choose a provider:", nil)
	if err != nil {
		t.Fatalf("EditKeyboard: %v", err)
	}
	ft.mu.Lock()
	defer ft.mu.Unlock()
	if len(ft.edits) != 1 || ft.edits[0] != "Choose a provider:" {
		t.Fatalf("expected exactly one full-text edit, got %#v", ft.edits)
	}
	if len(ft.sends) != 0 {
		t.Fatalf("EditKeyboard must never send follow-up messages, got %#v", ft.sends)
	}
}
