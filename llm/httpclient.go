package llm

import (
	"net"
	"net/http"
	"time"
)

// connectTimeout bounds only establishing a connection (DNS + dial + TLS
// handshake). It applies to every client below, regardless of how long the
// request itself is allowed to run -- a server that never accepts a
// connection must fail fast, even though a slow *streaming* response (a
// long model generation) must be allowed to keep running.
const connectTimeout = 15 * time.Second

// defaultMetadataTimeout bounds quick, non-streaming calls (listing
// models, checking capabilities) where an unbounded hang is never
// legitimate -- unlike chat generation, these have no reason to take more
// than a few seconds.
const defaultMetadataTimeout = 15 * time.Second

// newMetadataHTTPClient returns a client with a hard overall timeout, for
// calls like /api/tags or /api/show.
func newMetadataHTTPClient() *http.Client {
	return &http.Client{Timeout: defaultMetadataTimeout, Transport: newBoundedTransport()}
}

// newStreamingHTTPClient returns a client with no overall request timeout
// -- a legitimate long model generation can run for many minutes -- but
// with a bounded connect timeout so a server that never responds to the
// initial connection attempt still fails fast. The *request* itself is
// expected to be bounded via context instead (session.Manager's
// request/stall timeouts), since http.Client.Timeout would otherwise also
// cut off a slow-but-still-producing stream, which is the opposite of what
// we want.
func newStreamingHTTPClient() *http.Client {
	return &http.Client{Transport: newBoundedTransport()}
}

// newBoundedTransport clones the standard transport, only tightening how
// long establishing a connection may take.
func newBoundedTransport() *http.Transport {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.DialContext = (&net.Dialer{Timeout: connectTimeout}).DialContext
	t.TLSHandshakeTimeout = connectTimeout
	return t
}
