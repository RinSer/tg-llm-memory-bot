package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

// SupportsTools reports whether the given provider/model combination can
// accept tool definitions. For OpenAI this is the hand-maintained
// openAIToolCapableModels map (see openai.go for why); for Ollama it's a
// live /api/show query, mirroring how listOllamaModels already asks the
// server live rather than hardcoding anything. Any error is returned
// alongside `false` -- callers must treat that identically to a
// confirmed "no", never as reason to fail the chat turn.
func SupportsTools(ctx context.Context, p ProviderName, baseURL, model string) (bool, error) {
	switch p {
	case ProviderOpenAI:
		return openAIToolCapableModels[OpenAIModel(model)], nil
	case ProviderOllama:
		return ollamaModelHasCapability(ctx, baseURL, model, "tools")
	default:
		return false, fmt.Errorf("unknown LLM provider: %v", p)
	}
}

// SupportsVision reports whether the given provider/model combination
// accepts image input. Same shape as SupportsTools.
func SupportsVision(ctx context.Context, p ProviderName, baseURL, model string) (bool, error) {
	switch p {
	case ProviderOpenAI:
		return openAIVisionCapableModels[OpenAIModel(model)], nil
	case ProviderOllama:
		return ollamaModelHasCapability(ctx, baseURL, model, "vision")
	default:
		return false, fmt.Errorf("unknown LLM provider: %v", p)
	}
}

// ollamaModelHasCapability queries POST /api/show for the named model and
// checks whether `want` (e.g. "tools", "vision", "thinking") is among its
// reported capabilities.
func ollamaModelHasCapability(ctx context.Context, baseURL, model, want string) (bool, error) {
	if baseURL == "" {
		baseURL = defaultOllamaBaseURL
	}

	reqBody, err := json.Marshal(map[string]string{"model": model})
	if err != nil {
		return false, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimSuffix(baseURL, "/")+"/api/show", strings.NewReader(string(reqBody)))
	if err != nil {
		return false, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := newMetadataHTTPClient().Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("ollama server returned %s", resp.Status)
	}

	var show struct {
		Capabilities []string `json:"capabilities"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&show); err != nil {
		return false, err
	}

	for _, c := range show.Capabilities {
		if c == want {
			return true, nil
		}
	}
	return false, nil
}
