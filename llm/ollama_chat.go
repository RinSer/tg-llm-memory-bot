package llm

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

// ollamaChatClient talks to Ollama's native /api/chat endpoint directly,
// bypassing langchaingo. langchaingo's Ollama client (llms/ollama) has no
// tool-calling support at all -- it never sends a tools field and errors
// on any tool-shaped content part -- so this is the only way to get tool
// calls (and, as a side effect, thinking-token output) out of a local
// Ollama model. Plain chat/streaming/keep_alive continue to go through
// langchaingo's client as before; this is used only when tools are
// offered.
type ollamaChatClient struct {
	baseURL   string
	model     string
	keepAlive string
	http      *http.Client
}

func newOllamaChatClient(baseURL, model, keepAlive string, httpClient *http.Client) *ollamaChatClient {
	if baseURL == "" {
		baseURL = defaultOllamaBaseURL
	}
	return &ollamaChatClient{
		baseURL:   strings.TrimSuffix(baseURL, "/"),
		model:     model,
		keepAlive: keepAlive,
		http:      httpClient,
	}
}

// --- wire types, matching Ollama's /api/chat request/response shape ---

type ollamaToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

type ollamaTool struct {
	Type     string             `json:"type"`
	Function ollamaToolFunction `json:"function"`
}

// ollamaToolCallFunction's Arguments is a JSON object on the wire (unlike
// OpenAI's raw string), so it's decoded into a map and re-marshaled to a
// string in fromOllamaMessages/toolCallsFromOllama, keeping llm.ToolCall's
// Arguments field a uniform "raw JSON object string" across providers.
type ollamaToolCallFunction struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type ollamaToolCall struct {
	Function ollamaToolCallFunction `json:"function"`
}

type ollamaChatMessage struct {
	Role      string           `json:"role"`
	Content   string           `json:"content"`
	Thinking  string           `json:"thinking,omitempty"`
	ToolCalls []ollamaToolCall `json:"tool_calls,omitempty"`
	ToolName  string           `json:"tool_name,omitempty"` // set on role="tool"; Ollama has no call-ID concept
	Images    []string         `json:"images,omitempty"`    // base64, no data: URI prefix
}

type ollamaChatRequest struct {
	Model     string              `json:"model"`
	Messages  []ollamaChatMessage `json:"messages"`
	Tools     []ollamaTool        `json:"tools,omitempty"`
	Stream    bool                `json:"stream"`
	KeepAlive string              `json:"keep_alive,omitempty"`
}

type ollamaChatLine struct {
	Message struct {
		Content   string           `json:"content"`
		Thinking  string           `json:"thinking"`
		ToolCalls []ollamaToolCall `json:"tool_calls"`
	} `json:"message"`
	Done  bool   `json:"done"`
	Error string `json:"error"`
}

// onThinking, if non-nil, receives any "thinking" tokens the model emits
// separately from its visible content -- routed to the debug log, never to
// the Telegram-visible onChunk.
func (c *ollamaChatClient) chat(ctx context.Context, messages []Message, tools []Tool, onChunk func(string), onThinking func(string)) (Response, error) {
	reqMessages, err := toOllamaMessages(messages)
	if err != nil {
		return Response{}, err
	}

	req := ollamaChatRequest{
		Model:     c.model,
		Messages:  reqMessages,
		Tools:     toOllamaTools(tools),
		Stream:    true,
		KeepAlive: c.keepAlive,
	}
	body, err := json.Marshal(req)
	if err != nil {
		return Response{}, fmt.Errorf("ollama: encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/chat", strings.NewReader(string(body)))
	if err != nil {
		return Response{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.http.Do(httpReq)
	if err != nil {
		return Response{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return Response{}, fmt.Errorf("ollama server returned %s", resp.Status)
	}

	var (
		content   strings.Builder
		toolCalls []ollamaToolCall
	)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var chatLine ollamaChatLine
		if err := json.Unmarshal(line, &chatLine); err != nil {
			return Response{}, fmt.Errorf("ollama: decode response line: %w", err)
		}
		if chatLine.Error != "" {
			return Response{}, fmt.Errorf("ollama: %s", chatLine.Error)
		}
		if chatLine.Message.Thinking != "" && onThinking != nil {
			onThinking(chatLine.Message.Thinking)
		}
		if chatLine.Message.Content != "" {
			content.WriteString(chatLine.Message.Content)
			if onChunk != nil {
				onChunk(chatLine.Message.Content)
			}
		}
		if len(chatLine.Message.ToolCalls) > 0 {
			toolCalls = append(toolCalls, chatLine.Message.ToolCalls...)
		}
		if chatLine.Done {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return Response{}, fmt.Errorf("ollama: read response: %w", err)
	}

	calls, err := toolCallsFromOllama(toolCalls)
	if err != nil {
		return Response{}, err
	}
	return Response{Content: content.String(), ToolCalls: calls}, nil
}

func toOllamaTools(tools []Tool) []ollamaTool {
	if len(tools) == 0 {
		return nil
	}
	out := make([]ollamaTool, len(tools))
	for i, t := range tools {
		out[i] = ollamaTool{
			Type: "function",
			Function: ollamaToolFunction{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		}
	}
	return out
}

func toOllamaMessages(messages []Message) ([]ollamaChatMessage, error) {
	out := make([]ollamaChatMessage, 0, len(messages))
	for _, m := range messages {
		msg := ollamaChatMessage{Role: string(m.Role), Content: m.Content}
		if m.Role == RoleTool {
			msg.ToolName = m.ToolName
		}
		for _, tc := range m.ToolCalls {
			var args map[string]any
			if tc.Arguments != "" {
				if err := json.Unmarshal([]byte(tc.Arguments), &args); err != nil {
					return nil, fmt.Errorf("ollama: tool call %q has non-object arguments: %w", tc.Name, err)
				}
			}
			msg.ToolCalls = append(msg.ToolCalls, ollamaToolCall{
				Function: ollamaToolCallFunction{Name: tc.Name, Arguments: args},
			})
		}
		out = append(out, msg)
	}
	return out, nil
}

// toolCallsFromOllama re-marshals each call's map[string]any arguments
// back into a JSON string, so llm.ToolCall.Arguments is always a raw JSON
// object string regardless of which provider produced the call.
func toolCallsFromOllama(calls []ollamaToolCall) ([]ToolCall, error) {
	if len(calls) == 0 {
		return nil, nil
	}
	out := make([]ToolCall, len(calls))
	for i, c := range calls {
		args, err := json.Marshal(c.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("ollama: encode tool call arguments: %w", err)
		}
		out[i] = ToolCall{
			// Ollama has no per-call ID; synthesize one so callers (the
			// tool loop) always have something to key results on. Tool
			// *results* are matched back by Name instead (see
			// toOllamaMessages/Message.ToolName), since that's all
			// Ollama's own wire format understands.
			ID:        fmt.Sprintf("ollama-%d", i),
			Name:      c.Function.Name,
			Arguments: string(args),
		}
	}
	return out, nil
}
