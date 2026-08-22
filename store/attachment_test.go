package store

import (
	"errors"
	"testing"
)

func TestSaveAndGetAttachment(t *testing.T) {
	s := newTestStore(t)
	sess, err := s.CreateSession(1, "session", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}

	a, err := s.SaveAttachment(1, sess.ID, "report.pdf", "application/pdf", 12345, "/tmp/attachments/1/7_report.pdf")
	if err != nil {
		t.Fatalf("SaveAttachment: %v", err)
	}
	if a.FileName != "report.pdf" || a.SizeBytes != 12345 {
		t.Fatalf("unexpected attachment: %+v", a)
	}

	path, fileName, mimeType, err := s.GetAttachment(1, sess.ID, a.ID)
	if err != nil {
		t.Fatalf("GetAttachment: %v", err)
	}
	if path != a.LocalPath || fileName != "report.pdf" || mimeType != "application/pdf" {
		t.Fatalf("GetAttachment returned (%q, %q, %q)", path, fileName, mimeType)
	}
}

func TestGetAttachmentRejectsWrongUser(t *testing.T) {
	s := newTestStore(t)
	sess, err := s.CreateSession(1, "session", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	a, err := s.SaveAttachment(1, sess.ID, "secret.txt", "text/plain", 10, "/tmp/x")
	if err != nil {
		t.Fatalf("SaveAttachment: %v", err)
	}

	if _, _, _, err := s.GetAttachment(2, sess.ID, a.ID); !errors.Is(err, ErrAttachmentNotFound) {
		t.Fatalf("expected ErrAttachmentNotFound for the wrong user, got %v", err)
	}
}

func TestGetAttachmentRejectsWrongSession(t *testing.T) {
	s := newTestStore(t)
	sess1, err := s.CreateSession(1, "session one", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	sess2, err := s.CreateSession(1, "session two", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	a, err := s.SaveAttachment(1, sess1.ID, "file.txt", "text/plain", 10, "/tmp/x")
	if err != nil {
		t.Fatalf("SaveAttachment: %v", err)
	}

	// Same user, but the attachment belongs to a different session of
	// theirs -- still must not be readable.
	if _, _, _, err := s.GetAttachment(1, sess2.ID, a.ID); !errors.Is(err, ErrAttachmentNotFound) {
		t.Fatalf("expected ErrAttachmentNotFound for the wrong session, got %v", err)
	}
}

func TestGetAttachmentUnknownIDIsNotFound(t *testing.T) {
	s := newTestStore(t)
	sess, err := s.CreateSession(1, "session", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	if _, _, _, err := s.GetAttachment(1, sess.ID, 999); !errors.Is(err, ErrAttachmentNotFound) {
		t.Fatalf("expected ErrAttachmentNotFound, got %v", err)
	}
}

func TestListAttachmentsOrderedOldestFirst(t *testing.T) {
	s := newTestStore(t)
	sess, err := s.CreateSession(1, "session", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	if _, err := s.SaveAttachment(1, sess.ID, "first.txt", "text/plain", 1, "/tmp/a"); err != nil {
		t.Fatalf("SaveAttachment: %v", err)
	}
	if _, err := s.SaveAttachment(1, sess.ID, "second.txt", "text/plain", 2, "/tmp/b"); err != nil {
		t.Fatalf("SaveAttachment: %v", err)
	}

	list, err := s.ListAttachments(sess.ID)
	if err != nil {
		t.Fatalf("ListAttachments: %v", err)
	}
	if len(list) != 2 || list[0].FileName != "first.txt" || list[1].FileName != "second.txt" {
		t.Fatalf("unexpected order: %+v", list)
	}
}

func TestListAttachmentsEmptySession(t *testing.T) {
	s := newTestStore(t)
	sess, err := s.CreateSession(1, "session", "ollama", "llama3.2")
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	list, err := s.ListAttachments(sess.ID)
	if err != nil {
		t.Fatalf("ListAttachments: %v", err)
	}
	if len(list) != 0 {
		t.Fatalf("expected no attachments, got %d", len(list))
	}
}
