package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestFetchURLToolExtractsHTMLText(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		fmt.Fprint(w, `<html><head><title>ignored title text</title><style>.x{color:red}</style></head>
			<body><h1>Main Heading</h1><script>var x = "should not appear";</script><p>Some paragraph text.</p></body></html>`)
	}))
	defer srv.Close()

	out, err := fetchAndExtract(context.Background(), srv.URL)
	if err != nil {
		t.Fatalf("fetchAndExtract: %v", err)
	}
	if !strings.Contains(out, "Main Heading") || !strings.Contains(out, "Some paragraph text.") {
		t.Fatalf("expected visible text extracted, got: %q", out)
	}
	if strings.Contains(out, "should not appear") {
		t.Fatalf("script content leaked into extracted text: %q", out)
	}
	if strings.Contains(out, "color:red") {
		t.Fatalf("style content leaked into extracted text: %q", out)
	}
}

func TestFetchURLToolPlainTextPassthrough(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		fmt.Fprint(w, "just plain text content")
	}))
	defer srv.Close()

	out, err := fetchAndExtract(context.Background(), srv.URL)
	if err != nil {
		t.Fatalf("fetchAndExtract: %v", err)
	}
	if out != "just plain text content" {
		t.Fatalf("got %q", out)
	}
}

func TestFetchURLToolRejectsPrivateAddress(t *testing.T) {
	tool := &FetchURLTool{}
	args, _ := json.Marshal(map[string]string{"url": "http://127.0.0.1:1/"})
	if _, err := tool.Execute(context.Background(), string(args)); err == nil {
		t.Fatal("expected fetch_url to refuse a loopback address")
	}
}

func TestFetchURLToolNonOKStatusIsAnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "not found", http.StatusNotFound)
	}))
	defer srv.Close()

	if _, err := fetchAndExtract(context.Background(), srv.URL); err == nil {
		t.Fatal("expected an error for a non-200 response")
	}
}

func TestFetchURLToolTruncatesLargeBody(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.Write([]byte(strings.Repeat("x", MaxResultRunes+1000)))
	}))
	defer srv.Close()

	out, err := fetchAndExtract(context.Background(), srv.URL)
	if err != nil {
		t.Fatalf("fetchAndExtract: %v", err)
	}
	if len([]rune(out)) > MaxResultRunes+50 {
		t.Fatalf("expected the result to be truncated, got %d runes", len([]rune(out)))
	}
	if !strings.Contains(out, "truncated") {
		t.Fatalf("expected a truncation marker")
	}
}

func TestFetchURLToolInvalidArgumentsJSON(t *testing.T) {
	tool := &FetchURLTool{}
	if _, err := tool.Execute(context.Background(), "not json"); err == nil {
		t.Fatal("expected an error for invalid arguments JSON")
	}
}

func TestFetchURLToolDefinition(t *testing.T) {
	tool := &FetchURLTool{}
	def := tool.Tool()
	if def.Name != "fetch_url" {
		t.Fatalf("expected name fetch_url, got %q", def.Name)
	}
}
