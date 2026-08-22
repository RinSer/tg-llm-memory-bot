package llm

// Tool describes a function the model may call, in the shape both OpenAI's
// and Ollama's tool-calling APIs expect: a name, a human-readable
// description the model uses to decide when to call it, and a JSON Schema
// object describing its parameters.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any
}

// ToolCall is a single invocation the model is requesting. Arguments is
// always a raw JSON object string regardless of provider -- OpenAI already
// gives one natively; the native Ollama client re-marshals its
// map[string]any into the same shape, so tool implementations never need
// to know which provider produced the call.
type ToolCall struct {
	// ID is the provider-assigned call identifier. OpenAI sets a real one;
	// the native Ollama client synthesizes "ollama-<n>" since Ollama's API
	// has no equivalent -- it matches a result back to its call by Name
	// instead (see Message.ToolName).
	ID        string
	Name      string
	Arguments string
}

// ToolResult is what a tool execution hands back to be fed to the model as
// a RoleTool message.
type ToolResult struct {
	ToolCallID string
	ToolName   string
	Content    string
	IsError    bool
}

// Response is what GenerateWithTools returns: whatever text the model
// produced (possibly empty, if it only requested tool calls) plus any
// tool calls it's requesting.
type Response struct {
	Content   string
	ToolCalls []ToolCall
}
