package llm

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func newShowServer(t *testing.T, capabilities []string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/show" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		caps := "["
		for i, c := range capabilities {
			if i > 0 {
				caps += ","
			}
			caps += fmt.Sprintf("%q", c)
		}
		caps += "]"
		fmt.Fprintf(w, `{"capabilities":%s}`, caps)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSupportsToolsOllamaWithCapability(t *testing.T) {
	srv := newShowServer(t, []string{"completion", "tools", "thinking"})
	got, err := SupportsTools(context.Background(), ProviderOllama, srv.URL, "some-model")
	if err != nil {
		t.Fatalf("SupportsTools: %v", err)
	}
	if !got {
		t.Fatalf("expected true, got false")
	}
}

func TestSupportsToolsOllamaWithoutCapability(t *testing.T) {
	srv := newShowServer(t, []string{"completion"})
	got, err := SupportsTools(context.Background(), ProviderOllama, srv.URL, "some-model")
	if err != nil {
		t.Fatalf("SupportsTools: %v", err)
	}
	if got {
		t.Fatalf("expected false, got true")
	}
}

func TestSupportsVisionOllama(t *testing.T) {
	srv := newShowServer(t, []string{"completion", "vision"})
	got, err := SupportsVision(context.Background(), ProviderOllama, srv.URL, "some-model")
	if err != nil {
		t.Fatalf("SupportsVision: %v", err)
	}
	if !got {
		t.Fatalf("expected true, got false")
	}
}

func TestSupportsToolsOllamaServerErrorReturnsFalseNotPanic(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "server exploded", http.StatusInternalServerError)
	}))
	defer srv.Close()

	got, err := SupportsTools(context.Background(), ProviderOllama, srv.URL, "some-model")
	if err == nil {
		t.Fatalf("expected an error from a failing server")
	}
	if got {
		t.Fatalf("expected false alongside the error, got true")
	}
}

func TestSupportsToolsOllamaUnreachableServerReturnsFalseNotPanic(t *testing.T) {
	// A closed connection -- nothing is listening on this port.
	got, err := SupportsTools(context.Background(), ProviderOllama, "http://127.0.0.1:1", "some-model")
	if err == nil {
		t.Fatalf("expected an error from an unreachable server")
	}
	if got {
		t.Fatalf("expected false alongside the error, got true")
	}
}

func TestSupportsToolsOpenAIUsesHardcodedWhitelist(t *testing.T) {
	cases := []struct {
		model string
		want  bool
	}{
		{string(OpenAIModelGPT4o), true},
		{string(OpenAIModelGPT41), true},
		{string(OpenAIModelO3Mini), true},
		{string(OpenAIModelO1Mini), false},
		{"some-unknown-model", false},
	}
	for _, c := range cases {
		got, err := SupportsTools(context.Background(), ProviderOpenAI, "", c.model)
		if err != nil {
			t.Fatalf("SupportsTools(%q): %v", c.model, err)
		}
		if got != c.want {
			t.Errorf("SupportsTools(%q) = %v, want %v", c.model, got, c.want)
		}
	}
}

func TestSupportsVisionOpenAIUsesHardcodedWhitelist(t *testing.T) {
	cases := []struct {
		model string
		want  bool
	}{
		{string(OpenAIModelGPT4o), true},
		{string(OpenAIModelO3Mini), false},
		{string(OpenAIModelO1Mini), false},
	}
	for _, c := range cases {
		got, err := SupportsVision(context.Background(), ProviderOpenAI, "", c.model)
		if err != nil {
			t.Fatalf("SupportsVision(%q): %v", c.model, err)
		}
		if got != c.want {
			t.Errorf("SupportsVision(%q) = %v, want %v", c.model, got, c.want)
		}
	}
}

func TestSupportsToolsUnknownProviderIsAnError(t *testing.T) {
	if _, err := SupportsTools(context.Background(), ProviderName("carrier-pigeon"), "", "m"); err == nil {
		t.Fatal("expected an error for an unknown provider")
	}
}
