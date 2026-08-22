package llm

import (
	"context"
	"errors"

	"github.com/tmc/langchaingo/llms"
)

// generateWithToolsOpenAI drives one tool-aware turn against an OpenAI
// model via langchaingo's existing (OpenAI-only) tool support.
//
// It deliberately does not stream when tools are offered: langchaingo's
// OpenAI client interleaves raw tool-call-delta JSON into the very same
// StreamingFunc callback used for text content (see
// combineStreamingChatResponse/updateToolCalls in
// llms/openai/internal/openaiclient/chat.go, which marshals the tool-call
// delta to JSON and passes those bytes to StreamingFunc exactly like a
// text chunk). There is no reliable way to tell the two apart from the
// bytes alone, so streaming here would risk leaking raw tool-call JSON
// into the user-visible Telegram preview. Instead, onChunk (if non-nil) is
// invoked once with the full text once generation completes. The native
// Ollama client (ollama_chat.go) doesn't have this problem -- its NDJSON
// format keeps content and tool_calls in separate fields per line -- so
// Ollama tool-calling keeps true incremental streaming.
func generateWithToolsOpenAI(ctx context.Context, model llms.Model, messages []Message, tools []Tool, onChunk func(string)) (Response, error) {
	content := make([]llms.MessageContent, 0, len(messages))
	for _, m := range messages {
		content = append(content, toOpenAIMessageContent(m))
	}

	var opts []llms.CallOption
	if len(tools) > 0 {
		opts = append(opts, llms.WithTools(toLangchainTools(tools)))
	}

	resp, err := model.GenerateContent(ctx, content, opts...)
	if err != nil {
		return Response{}, err
	}
	if len(resp.Choices) == 0 {
		return Response{}, errors.New("no response from model")
	}
	choice := resp.Choices[0]

	if onChunk != nil && choice.Content != "" {
		onChunk(choice.Content)
	}

	return Response{
		Content:   choice.Content,
		ToolCalls: fromLangchainToolCalls(choice.ToolCalls),
	}, nil
}

func toLangchainTools(tools []Tool) []llms.Tool {
	out := make([]llms.Tool, len(tools))
	for i, t := range tools {
		out[i] = llms.Tool{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		}
	}
	return out
}

func fromLangchainToolCalls(tcs []llms.ToolCall) []ToolCall {
	if len(tcs) == 0 {
		return nil
	}
	out := make([]ToolCall, len(tcs))
	for i, tc := range tcs {
		var name, args string
		if tc.FunctionCall != nil {
			name = tc.FunctionCall.Name
			args = tc.FunctionCall.Arguments
		}
		out[i] = ToolCall{ID: tc.ID, Name: name, Arguments: args}
	}
	return out
}

// toOpenAIMessageContent converts one llm.Message into the
// llms.MessageContent shape langchaingo's OpenAI client expects,
// including the tool-call/tool-result parts a plain-text Generate() never
// has to produce (see llm/generate.go for that simpler path).
func toOpenAIMessageContent(m Message) llms.MessageContent {
	switch m.Role {
	case RoleTool:
		return llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{llms.ToolCallResponse{
				ToolCallID: m.ToolCallID,
				Name:       m.ToolName,
				Content:    m.Content,
			}},
		}
	case RoleAssistant:
		parts := make([]llms.ContentPart, 0, 1+len(m.ToolCalls))
		if m.Content != "" {
			parts = append(parts, llms.TextContent{Text: m.Content})
		}
		for _, tc := range m.ToolCalls {
			parts = append(parts, llms.ToolCall{
				ID:   tc.ID,
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      tc.Name,
					Arguments: tc.Arguments,
				},
			})
		}
		return llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: parts}
	default:
		return llms.MessageContent{
			Role:  chatMessageType(m.Role),
			Parts: []llms.ContentPart{llms.TextContent{Text: m.Content}},
		}
	}
}
