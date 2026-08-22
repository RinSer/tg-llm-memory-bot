package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"github.com/tmc/langchaingo/llms/ollama"
)

const defaultOllamaBaseURL = "http://localhost:11434"

type localOllama struct {
	model      *ollama.LLM
	chatClient *ollamaChatClient
	onThinking func(string)
}

// listOllamaModels queries the Ollama server's /api/tags endpoint for the
// models currently pulled locally -- the same list `ollama list` prints.
func listOllamaModels(ctx context.Context, baseURL string) ([]string, error) {
	if baseURL == "" {
		baseURL = defaultOllamaBaseURL
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimSuffix(baseURL, "/")+"/api/tags", nil)
	if err != nil {
		return nil, err
	}
	resp, err := newMetadataHTTPClient().Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("ollama server returned %s", resp.Status)
	}

	var tags struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&tags); err != nil {
		return nil, err
	}

	names := make([]string, len(tags.Models))
	for i, m := range tags.Models {
		names[i] = m.Name
	}
	return names, nil
}

func newOllama(model, baseURL, keepAlive string) (*localOllama, error) {
	return newOllamaWithConfig(Config{Model: model, BaseURL: baseURL, KeepAlive: keepAlive})
}

func newOllamaWithConfig(cfg Config) (*localOllama, error) {
	baseURL := cfg.BaseURL
	if baseURL == "" {
		baseURL = defaultOllamaBaseURL
	}
	opts := []ollama.Option{
		ollama.WithModel(cfg.Model),
		ollama.WithServerURL(baseURL),
		// A long model generation can legitimately run for minutes, so this
		// client has no overall request timeout -- only a bounded connect
		// timeout. Actual bounding of a single request happens via context
		// (session.Manager's request/stall timeouts), not here.
		ollama.WithHTTPClient(newStreamingHTTPClient()),
	}
	if cfg.KeepAlive != "" {
		// e.g. "-1" keeps the model loaded in memory/VRAM indefinitely,
		// avoiding a reload on every request. Flash attention is a
		// separate, server-side-only setting (OLLAMA_FLASH_ATTENTION=1
		// before starting `ollama serve`) -- there's no per-request or
		// client-side equivalent to set it here.
		opts = append(opts, ollama.WithKeepAlive(cfg.KeepAlive))
	}
	llm, err := ollama.New(opts...)
	if err != nil {
		return nil, err
	}
	chatClient := newOllamaChatClient(baseURL, cfg.Model, cfg.KeepAlive, newStreamingHTTPClient())
	return &localOllama{model: llm, chatClient: chatClient, onThinking: cfg.OnThinking}, nil
}

func (o *localOllama) Generate(ctx context.Context, messages []Message) (string, error) {
	return generate(ctx, o.model, messages)
}

func (o *localOllama) GenerateStream(ctx context.Context, messages []Message, onChunk func(string)) (string, error) {
	return generateStream(ctx, o.model, messages, onChunk)
}

// GenerateWithTools bypasses langchaingo entirely (see ollama_chat.go) --
// it's the only path that gets tool calls out of a local model, and keeps
// true incremental streaming of visible content while doing it.
func (o *localOllama) GenerateWithTools(ctx context.Context, messages []Message, tools []Tool, onChunk func(string)) (Response, error) {
	return o.chatClient.chat(ctx, messages, tools, onChunk, o.onThinking)
}

func (o *localOllama) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return o.model.CreateEmbedding(ctx, texts)
}
