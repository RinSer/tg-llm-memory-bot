package store

import (
	"database/sql"
	"errors"
	"time"
)

// ErrAttachmentNotFound is returned by GetAttachment for an id that either
// doesn't exist, or exists but doesn't belong to the given user/session --
// deliberately the same error either way, so a scoping mismatch can't be
// distinguished from a nonexistent id by a caller (or a model probing ids).
var ErrAttachmentNotFound = errors.New("attachment not found")

type Attachment struct {
	ID        int64
	UserID    int64
	SessionID int64
	FileName  string
	MimeType  string
	SizeBytes int64
	LocalPath string
	CreatedAt time.Time
}

// SaveAttachment records an uploaded file's metadata. The actual bytes are
// expected to already be written to localPath by the caller.
func (s *Store) SaveAttachment(userID, sessionID int64, fileName, mimeType string, sizeBytes int64, localPath string) (*Attachment, error) {
	res, err := s.db.Exec(
		`INSERT INTO attachments (user_id, session_id, file_name, mime_type, size_bytes, local_path)
		 VALUES (?, ?, ?, ?, ?, ?)`,
		userID, sessionID, fileName, mimeType, sizeBytes, localPath,
	)
	if err != nil {
		return nil, err
	}
	id, err := res.LastInsertId()
	if err != nil {
		return nil, err
	}
	return s.GetAttachmentByID(userID, sessionID, id)
}

// GetAttachmentByID returns the full Attachment record, scoped to
// (userID, sessionID) -- see ErrAttachmentNotFound.
func (s *Store) GetAttachmentByID(userID, sessionID, attachmentID int64) (*Attachment, error) {
	row := s.db.QueryRow(
		`SELECT id, user_id, session_id, file_name, mime_type, size_bytes, local_path, created_at
		 FROM attachments WHERE id = ? AND user_id = ? AND session_id = ?`,
		attachmentID, userID, sessionID,
	)
	var a Attachment
	err := row.Scan(&a.ID, &a.UserID, &a.SessionID, &a.FileName, &a.MimeType, &a.SizeBytes, &a.LocalPath, &a.CreatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrAttachmentNotFound
	}
	if err != nil {
		return nil, err
	}
	return &a, nil
}

// GetAttachment is the tools.AttachmentStore-shaped accessor: it returns
// just what read_file needs (path, name, MIME type), scoped the same way
// as GetAttachmentByID.
func (s *Store) GetAttachment(userID, sessionID, attachmentID int64) (path, fileName, mimeType string, err error) {
	a, err := s.GetAttachmentByID(userID, sessionID, attachmentID)
	if err != nil {
		return "", "", "", err
	}
	return a.LocalPath, a.FileName, a.MimeType, nil
}

// ListAttachments returns every attachment uploaded in a session, oldest
// first -- used to tell the model what files are available this turn.
func (s *Store) ListAttachments(sessionID int64) ([]Attachment, error) {
	rows, err := s.db.Query(
		`SELECT id, user_id, session_id, file_name, mime_type, size_bytes, local_path, created_at
		 FROM attachments WHERE session_id = ? ORDER BY id ASC`,
		sessionID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []Attachment
	for rows.Next() {
		var a Attachment
		if err := rows.Scan(&a.ID, &a.UserID, &a.SessionID, &a.FileName, &a.MimeType, &a.SizeBytes, &a.LocalPath, &a.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, rows.Err()
}
