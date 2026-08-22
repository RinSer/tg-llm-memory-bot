package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOllamaChatToolCallRoundTrip(t *testing.T) {
	var gotReq ollamaChatRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(body, &gotReq); err != nil {
			t.Fatalf("unmarshal request: %v", err)
		}
		lines := []string{
			`{"model":"m","message":{"role":"assistant","content":""},"done":false}`,
			`{"model":"m","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},"done":true}`,
		}
		for _, l := range lines {
			w.Write([]byte(l + "\n"))
		}
	}))
	defer srv.Close()

	o, err := newOllama("m", srv.URL, "")
	if err != nil {
		t.Fatalf("newOllama: %v", err)
	}
	toolCapable, ok := Provider(o).(ToolCapable)
	if !ok {
		t.Fatalf("localOllama must implement ToolCapable")
	}

	tools := []Tool{{
		Name:        "get_weather",
		Description: "Get the current weather for a city",
		Parameters:  map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}}},
	}}

	resp, err := toolCapable.GenerateWithTools(context.Background(), []Message{{Role: RoleUser, Content: "weather in Paris?"}}, tools, nil)
	if err != nil {
		t.Fatalf("GenerateWithTools: %v", err)
	}

	if len(resp.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.ToolCalls))
	}
	tc := resp.ToolCalls[0]
	if tc.Name != "get_weather" {
		t.Fatalf("tool call name = %q, want get_weather", tc.Name)
	}
	if tc.ID == "" {
		t.Fatalf("expected a synthesized tool call ID, got empty string")
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(tc.Arguments), &args); err != nil {
		t.Fatalf("tool call arguments not valid JSON: %v (%q)", err, tc.Arguments)
	}
	if args["city"] != "Paris" {
		t.Fatalf("arguments = %v, want city=Paris", args)
	}

	// Verify what was actually sent to the server: the tool definition
	// must have made it into the request.
	if len(gotReq.Tools) != 1 || gotReq.Tools[0].Function.Name != "get_weather" {
		t.Fatalf("expected the tool definition in the outgoing request, got: %+v", gotReq.Tools)
	}
}

func TestOllamaChatOmitsToolsFieldWhenNoneOffered(t *testing.T) {
	var gotBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		gotBody = string(body)
		w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"hi"},"done":true}` + "\n"))
	}))
	defer srv.Close()

	o, err := newOllama("m", srv.URL, "")
	if err != nil {
		t.Fatalf("newOllama: %v", err)
	}
	toolCapable := Provider(o).(ToolCapable)

	if _, err := toolCapable.GenerateWithTools(context.Background(), []Message{{Role: RoleUser, Content: "hi"}}, nil, nil); err != nil {
		t.Fatalf("GenerateWithTools: %v", err)
	}
	if strings.Contains(gotBody, `"tools"`) {
		t.Fatalf("expected no tools field in the request when no tools are offered, got: %s", gotBody)
	}
}

func TestOllamaChatStreamsContentButNotToolCallJSON(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lines := []string{
			`{"model":"m","message":{"role":"assistant","content":"Sure, "},"done":false}`,
			`{"model":"m","message":{"role":"assistant","content":"let me check."},"done":false}`,
			`{"model":"m","message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},"done":true}`,
		}
		for _, l := range lines {
			w.Write([]byte(l + "\n"))
		}
	}))
	defer srv.Close()

	o, err := newOllama("m", srv.URL, "")
	if err != nil {
		t.Fatalf("newOllama: %v", err)
	}
	toolCapable := Provider(o).(ToolCapable)

	var chunks []string
	resp, err := toolCapable.GenerateWithTools(context.Background(),
		[]Message{{Role: RoleUser, Content: "weather?"}},
		[]Tool{{Name: "get_weather", Description: "d", Parameters: map[string]any{}}},
		func(c string) { chunks = append(chunks, c) })
	if err != nil {
		t.Fatalf("GenerateWithTools: %v", err)
	}

	joined := strings.Join(chunks, "")
	if joined != "Sure, let me check." {
		t.Fatalf("streamed content = %q, want %q", joined, "Sure, let me check.")
	}
	for _, c := range chunks {
		if strings.Contains(c, "tool_calls") || strings.Contains(c, "function") {
			t.Fatalf("raw tool-call JSON leaked into a streamed chunk: %q", c)
		}
	}
	if resp.Content != "Sure, let me check." {
		t.Fatalf("final Content = %q, want %q", resp.Content, "Sure, let me check.")
	}
	if len(resp.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call in the final response, got %d", len(resp.ToolCalls))
	}
}

func TestOllamaChatSendsToolResultWithToolName(t *testing.T) {
	var gotReq ollamaChatRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		json.Unmarshal(body, &gotReq)
		w.Write([]byte(`{"model":"m","message":{"role":"assistant","content":"It's sunny."},"done":true}` + "\n"))
	}))
	defer srv.Close()

	o, err := newOllama("m", srv.URL, "")
	if err != nil {
		t.Fatalf("newOllama: %v", err)
	}
	toolCapable := Provider(o).(ToolCapable)

	messages := []Message{
		{Role: RoleUser, Content: "weather in Paris?"},
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "ollama-0", Name: "get_weather", Arguments: `{"city":"Paris"}`}}},
		{Role: RoleTool, ToolName: "get_weather", Content: "sunny, 22C"},
	}
	if _, err := toolCapable.GenerateWithTools(context.Background(), messages, nil, nil); err != nil {
		t.Fatalf("GenerateWithTools: %v", err)
	}

	if len(gotReq.Messages) != 3 {
		t.Fatalf("expected 3 messages sent, got %d", len(gotReq.Messages))
	}
	toolMsg := gotReq.Messages[2]
	if toolMsg.Role != "tool" || toolMsg.ToolName != "get_weather" || toolMsg.Content != "sunny, 22C" {
		t.Fatalf("tool result message malformed: %+v", toolMsg)
	}
	assistantMsg := gotReq.Messages[1]
	if len(assistantMsg.ToolCalls) != 1 || assistantMsg.ToolCalls[0].Function.Name != "get_weather" {
		t.Fatalf("assistant tool-call message malformed: %+v", assistantMsg)
	}
}

func TestOllamaChatThinkingRoutedSeparatelyFromContent(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lines := []string{
			`{"model":"m","message":{"role":"assistant","content":"","thinking":"considering the question"},"done":false}`,
			`{"model":"m","message":{"role":"assistant","content":"42"},"done":true}`,
		}
		for _, l := range lines {
			w.Write([]byte(l + "\n"))
		}
	}))
	defer srv.Close()

	o, err := newOllamaWithConfig(Config{Model: "m", BaseURL: srv.URL})
	if err != nil {
		t.Fatalf("newOllamaWithConfig: %v", err)
	}

	var thinking, content []string
	o.onThinking = func(s string) { thinking = append(thinking, s) }
	toolCapable := Provider(o).(ToolCapable)

	resp, err := toolCapable.GenerateWithTools(context.Background(), []Message{{Role: RoleUser, Content: "the answer?"}}, nil,
		func(c string) { content = append(content, c) })
	if err != nil {
		t.Fatalf("GenerateWithTools: %v", err)
	}

	if len(thinking) != 1 || thinking[0] != "considering the question" {
		t.Fatalf("thinking = %v, want [\"considering the question\"]", thinking)
	}
	for _, c := range content {
		if strings.Contains(c, "considering") {
			t.Fatalf("thinking content leaked into the visible chunk stream: %q", c)
		}
	}
	if resp.Content != "42" {
		t.Fatalf("resp.Content = %q, want 42", resp.Content)
	}
}
