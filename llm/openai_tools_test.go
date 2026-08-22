package llm

import (
	"context"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

// capturingToolModel records the MessageContent/CallOptions it was invoked
// with and returns a canned response -- fake.LLM (used elsewhere in this
// package's tests) ignores CallOptions entirely and can never return
// ToolCalls, so the tool-calling path needs its own stub.
type capturingToolModel struct {
	gotContent []llms.MessageContent
	gotOpts    llms.CallOptions
	resp       *llms.ContentResponse
	err        error
}

func (m *capturingToolModel) GenerateContent(_ context.Context, content []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	m.gotContent = content
	for _, o := range opts {
		o(&m.gotOpts)
	}
	return m.resp, m.err
}

func (m *capturingToolModel) Call(_ context.Context, _ string, _ ...llms.CallOption) (string, error) {
	return "", m.err
}

func TestGenerateWithToolsOpenAISendsToolDefinitions(t *testing.T) {
	stub := &capturingToolModel{resp: &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "the weather is nice"}}}}

	tools := []Tool{{Name: "get_weather", Description: "get the weather", Parameters: map[string]any{"type": "object"}}}
	resp, err := generateWithToolsOpenAI(context.Background(), stub, []Message{{Role: RoleUser, Content: "weather?"}}, tools, nil)
	if err != nil {
		t.Fatalf("generateWithToolsOpenAI: %v", err)
	}
	if resp.Content != "the weather is nice" {
		t.Fatalf("Content = %q, want %q", resp.Content, "the weather is nice")
	}
	if len(stub.gotOpts.Tools) != 1 || stub.gotOpts.Tools[0].Function.Name != "get_weather" {
		t.Fatalf("expected the tool definition to reach the model, got: %+v", stub.gotOpts.Tools)
	}
}

func TestGenerateWithToolsOpenAIParsesReturnedToolCalls(t *testing.T) {
	stub := &capturingToolModel{resp: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content: "",
		ToolCalls: []llms.ToolCall{{
			ID:           "call_123",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{"city":"Paris"}`},
		}},
	}}}}

	resp, err := generateWithToolsOpenAI(context.Background(), stub, []Message{{Role: RoleUser, Content: "weather?"}}, nil, nil)
	if err != nil {
		t.Fatalf("generateWithToolsOpenAI: %v", err)
	}
	if len(resp.ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(resp.ToolCalls))
	}
	tc := resp.ToolCalls[0]
	if tc.ID != "call_123" || tc.Name != "get_weather" || tc.Arguments != `{"city":"Paris"}` {
		t.Fatalf("tool call = %+v, want {call_123 get_weather {\"city\":\"Paris\"}}", tc)
	}
}

func TestGenerateWithToolsOpenAIConvertsToolResultMessage(t *testing.T) {
	stub := &capturingToolModel{resp: &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "sunny, 22C"}}}}

	messages := []Message{
		{Role: RoleUser, Content: "weather in Paris?"},
		{Role: RoleAssistant, ToolCalls: []ToolCall{{ID: "call_123", Name: "get_weather", Arguments: `{"city":"Paris"}`}}},
		{Role: RoleTool, ToolCallID: "call_123", ToolName: "get_weather", Content: "sunny, 22C"},
	}
	if _, err := generateWithToolsOpenAI(context.Background(), stub, messages, nil, nil); err != nil {
		t.Fatalf("generateWithToolsOpenAI: %v", err)
	}

	if len(stub.gotContent) != 3 {
		t.Fatalf("expected 3 messages sent, got %d", len(stub.gotContent))
	}

	assistantMsg := stub.gotContent[1]
	if assistantMsg.Role != llms.ChatMessageTypeAI {
		t.Fatalf("assistant message role = %v, want ChatMessageTypeAI", assistantMsg.Role)
	}
	foundToolCall := false
	for _, p := range assistantMsg.Parts {
		if tc, ok := p.(llms.ToolCall); ok && tc.ID == "call_123" {
			foundToolCall = true
		}
	}
	if !foundToolCall {
		t.Fatalf("expected the assistant message to carry a llms.ToolCall part, got parts: %+v", assistantMsg.Parts)
	}

	toolMsg := stub.gotContent[2]
	if toolMsg.Role != llms.ChatMessageTypeTool {
		t.Fatalf("tool message role = %v, want ChatMessageTypeTool", toolMsg.Role)
	}
	if len(toolMsg.Parts) != 1 {
		t.Fatalf("expected exactly one part on the tool message, got %d", len(toolMsg.Parts))
	}
	tcr, ok := toolMsg.Parts[0].(llms.ToolCallResponse)
	if !ok {
		t.Fatalf("expected a ToolCallResponse part, got %T", toolMsg.Parts[0])
	}
	if tcr.ToolCallID != "call_123" || tcr.Content != "sunny, 22C" {
		t.Fatalf("tool call response = %+v, want {call_123 ... sunny, 22C}", tcr)
	}
}

func TestGenerateWithToolsOpenAIDoesNotStreamRawToolCallJSON(t *testing.T) {
	// generateWithToolsOpenAI must never wire onChunk into the model's
	// StreamingFunc option -- langchaingo's OpenAI client interleaves raw
	// tool-call-delta JSON into that same callback, which would otherwise
	// leak into the Telegram-visible chat preview.
	stub := &capturingToolModel{resp: &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "done"}}}}

	var chunks []string
	if _, err := generateWithToolsOpenAI(context.Background(), stub, []Message{{Role: RoleUser, Content: "hi"}}, nil,
		func(c string) { chunks = append(chunks, c) }); err != nil {
		t.Fatalf("generateWithToolsOpenAI: %v", err)
	}

	if stub.gotOpts.StreamingFunc != nil {
		t.Fatalf("expected no StreamingFunc to be set on the underlying model call")
	}
	if len(chunks) != 1 || chunks[0] != "done" {
		t.Fatalf("expected onChunk called once with the full text, got %v", chunks)
	}
}

func TestGenerateWithToolsOpenAINoChoicesIsAnError(t *testing.T) {
	stub := &capturingToolModel{resp: &llms.ContentResponse{}}
	if _, err := generateWithToolsOpenAI(context.Background(), stub, []Message{{Role: RoleUser, Content: "hi"}}, nil, nil); err == nil {
		t.Fatal("expected an error when the model returns no choices")
	}
}
