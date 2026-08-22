package tools

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestIsSafeURLRejectsNonHTTPScheme(t *testing.T) {
	if err := isSafeURL(context.Background(), "file:///etc/passwd"); err == nil {
		t.Fatal("expected an error for a file:// URL")
	}
	if err := isSafeURL(context.Background(), "ftp://example.com/x"); err == nil {
		t.Fatal("expected an error for an ftp:// URL")
	}
}

func TestIsSafeURLRejectsLoopback(t *testing.T) {
	for _, u := range []string{"http://127.0.0.1/", "http://localhost/", "http://[::1]/"} {
		if err := isSafeURL(context.Background(), u); err == nil {
			t.Errorf("expected %s to be rejected as loopback", u)
		}
	}
}

func TestIsSafeURLRejectsPrivateRanges(t *testing.T) {
	for _, u := range []string{
		"http://10.0.0.1/",
		"http://172.16.0.1/",
		"http://192.168.1.1/",
	} {
		if err := isSafeURL(context.Background(), u); err == nil {
			t.Errorf("expected %s to be rejected as a private address", u)
		}
	}
}

func TestIsSafeURLRejectsLinkLocalAndMetadata(t *testing.T) {
	for _, u := range []string{
		"http://169.254.1.1/",
		"http://169.254.169.254/latest/meta-data/",
	} {
		if err := isSafeURL(context.Background(), u); err == nil {
			t.Errorf("expected %s to be rejected as link-local/metadata", u)
		}
	}
}

func TestIsSafeURLAllowsPublicAddress(t *testing.T) {
	// 93.184.216.34 was example.com's long-standing public IP; use a
	// literal IP so this test doesn't depend on DNS resolving a hostname
	// to the same thing over time -- what matters here is that a
	// non-private IPv4 literal passes.
	if err := isSafeURL(context.Background(), "http://93.184.216.34/"); err != nil {
		t.Fatalf("expected a public address to be allowed, got: %v", err)
	}
}

func TestSafeHTTPClientRejectsRedirectToPrivateAddress(t *testing.T) {
	// A local test server (itself running on 127.0.0.1) redirects to
	// another local address -- simulating a public-looking URL that
	// 302s into an internal one.
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer target.Close()

	redirector := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusFound)
	}))
	defer redirector.Close()

	client := safeHTTPClient(fetchURLTimeout)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, redirector.URL, nil)
	_, err := client.Do(req)
	if err == nil {
		t.Fatal("expected the redirect to a private address to be rejected")
	}
	if !strings.Contains(err.Error(), "private/internal") {
		t.Fatalf("expected an SSRF-related error, got: %v", err)
	}
}

func TestIsSafeURLRejectsUnresolvableHost(t *testing.T) {
	if err := isSafeURL(context.Background(), "http://this-host-should-not-resolve.invalid/"); err == nil {
		t.Fatal("expected an error for an unresolvable host")
	}
}

func TestIsSafeURLRejectsEmptyHost(t *testing.T) {
	if err := isSafeURL(context.Background(), "http:///no-host-here"); err == nil {
		t.Fatal("expected an error for a URL with no host")
	}
}
