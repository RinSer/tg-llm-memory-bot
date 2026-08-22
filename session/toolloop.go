package session

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"

	"github.com/RinSer/tg-llm-memory-bot/llm"
	"github.com/RinSer/tg-llm-memory-bot/tools"
)

// maxToolIterations bounds how many tool-call round trips a single reply
// can take. On hitting the cap, one final call is made with no tools
// offered, forcing a prose answer -- the user always gets text, never a
// hang from a model that keeps requesting tools indefinitely.
const maxToolIterations = 5

// runWithTools drives a tool-capable provider through as many rounds as
// the model requests tool calls for, executing each via reg and feeding
// results back as RoleTool messages, until the model stops requesting
// tools or maxToolIterations is hit. onChunk (nil-able) receives streamed
// text content; onStatus (nil-able) receives a short human-readable
// description of each tool call as it starts (e.g. for a Telegram status
// line), and an empty string once a round of tool calls has been answered
// and text generation resumes.
//
// ctx is used as-is, with no additional timeout layered on top: the caller
// (Manager.reply) already bounds it with Config.RequestTimeout and the
// stall watchdog, identically to a plain non-tool reply, so a tool-capable
// model isn't held to a stricter deadline just because it happens to
// support tools. An earlier version wrapped this in its own shorter fixed
// timeout meant to bound "aggregate" tool-loop time; that was redundant
// with the caller's deadline (which already covers the whole turn, tool
// rounds included) and, being shorter, actively cut off long-but-healthy
// single-shot generations from tool-capable models. The real bounds on
// runaway tool use are maxToolIterations and each tool's own per-call
// timeout (see tools/websearch.go, fetchurl.go, readfile.go).
//
// Tool-call/tool-result messages are never persisted -- the caller
// (Manager.reply) only ever sees and stores the final text, exactly as it
// would for a plain non-tool reply. See llm/provider.go's RoleTool comment
// for why.
func runWithTools(
	ctx context.Context,
	provider llm.ToolCapable,
	messages []llm.Message,
	reg *tools.Registry,
	onChunk func(string),
	onStatus func(string),
	logger *slog.Logger,
) (string, error) {
	defs := reg.Definitions()
	working := append([]llm.Message(nil), messages...)

	for iteration := 0; iteration < maxToolIterations; iteration++ {
		resp, err := provider.GenerateWithTools(ctx, working, defs, onChunk)
		if err != nil {
			return "", err
		}
		if len(resp.ToolCalls) == 0 {
			return resp.Content, nil
		}

		working = append(working, llm.Message{
			Role:      llm.RoleAssistant,
			Content:   resp.Content,
			ToolCalls: resp.ToolCalls,
		})

		for _, call := range resp.ToolCalls {
			if onStatus != nil {
				onStatus(statusFor(call))
			}
			logger.Debug("tool call requested", "iteration", iteration, "tool", call.Name, "arguments", call.Arguments)

			result, execErr := reg.Execute(ctx, call.Name, call.Arguments)
			isError := execErr != nil
			if isError {
				result = fmt.Sprintf("error: %v", execErr)
			}
			logger.Debug("tool call result", "iteration", iteration, "tool", call.Name, "is_error", isError, "result", result)

			working = append(working, llm.Message{
				Role:       llm.RoleTool,
				Content:    tools.Truncate(result, tools.MaxResultRunes),
				ToolCallID: call.ID,
				ToolName:   call.Name,
			})
		}
		if onStatus != nil {
			onStatus("") // clear the status line -- text generation resumes next round
		}
	}

	// Hit the iteration cap: force a final, tool-free answer so the user
	// always gets text rather than an endless tool-calling loop.
	logger.Warn("tool loop hit max iterations, forcing a final answer without tools", "max_iterations", maxToolIterations)
	resp, err := provider.GenerateWithTools(ctx, working, nil, onChunk)
	if err != nil {
		return "", err
	}
	return resp.Content, nil
}

// statusFor renders a short, human-readable description of a tool call
// for a live status indicator -- e.g. "🔎 Searching: golang generics"
// rather than a raw JSON arguments dump.
func statusFor(call llm.ToolCall) string {
	switch call.Name {
	case "web_search":
		return "🔎 Searching: " + argString(call.Arguments, "query")
	case "fetch_url":
		return "🌐 Fetching: " + argString(call.Arguments, "url")
	case "read_file":
		return "📄 Reading file"
	default:
		return "🔧 Using " + call.Name
	}
}

func argString(argsJSON, field string) string {
	var m map[string]any
	if err := json.Unmarshal([]byte(argsJSON), &m); err != nil {
		return ""
	}
	if v, ok := m[field].(string); ok {
		return v
	}
	return ""
}
