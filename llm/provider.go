package llm

import (
	"context"
	"fmt"
)

// Role identifies the author of a Message. Kept provider-agnostic so
// conversation history can be persisted and replayed against any Provider.
type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleSystem    Role = "system"

	// RoleTool marks a message carrying the result of a tool call back to
	// the model. It is never persisted to store.Message -- tool turns
	// exist only within a single reply()'s in-memory message slice (see
	// session/toolloop.go), so this role never needs to round-trip through
	// SQLite or the summarizer.
	RoleTool Role = "tool"
)

// Message is a single turn of conversation, independent of any LLM SDK
// type. ToolCalls/ToolCallID/ToolName are optional and only meaningful for
// providers that support tool calling (see ToolCapable) -- a plain chat
// turn leaves them zero-valued.
type Message struct {
	Role    Role
	Content string

	// ToolCalls is set on an assistant message that is requesting one or
	// more tool invocations instead of (or alongside) a text reply.
	ToolCalls []ToolCall

	// ToolCallID identifies which ToolCall a RoleTool message is answering.
	// Set by OpenAI-style providers, which assign each call a real ID.
	ToolCallID string

	// ToolName identifies which tool a RoleTool message is answering, for
	// providers (Ollama) that have no per-call ID concept and instead
	// match a tool result back to its call by name.
	ToolName string
}

// Provider generates a reply given the full message history.
type Provider interface {
	Generate(ctx context.Context, messages []Message) (string, error)

	// GenerateStream is like Generate, but invokes onChunk with each piece
	// of text as the model produces it, in addition to returning the full
	// reply once generation finishes.
	GenerateStream(ctx context.Context, messages []Message, onChunk func(chunk string)) (string, error)
}

// ToolCapable is implemented by providers whose backend can accept tool
// definitions and report structured tool calls back. Not every
// provider/model combination supports this (langchaingo's Ollama client
// doesn't; some OpenAI models don't) -- callers type-assert to this
// interface and, on failure, fall back to plain Generate/GenerateStream.
// A failed assertion is never an error, just "no tools this turn".
type ToolCapable interface {
	// GenerateWithTools is like Generate, but offers tools to the model
	// and returns any tool calls it requests alongside whatever text it
	// produced. onChunk (nil-able) receives streamed text content only --
	// never raw tool-call JSON, which some providers interleave into the
	// same stream.
	GenerateWithTools(ctx context.Context, messages []Message, tools []Tool, onChunk func(chunk string)) (Response, error)
}

// Embedder turns texts into embedding vectors. Both providers implement it
// via the same client used for chat, just configured with an embedding
// model rather than a chat model.
type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}

// ProviderName identifies a supported LLM backend.
type ProviderName string

const (
	ProviderOpenAI ProviderName = "openai"
	ProviderOllama ProviderName = "ollama"
)

// Providers lists every supported backend, in display order.
var Providers = []ProviderName{ProviderOpenAI, ProviderOllama}

// ModelsFor returns the selectable models for a provider. OpenAI's list is
// a hardcoded whitelist; Ollama's is queried live from the server, since it
// depends on whatever the user has actually pulled locally.
func ModelsFor(ctx context.Context, p ProviderName, baseURL string) ([]string, error) {
	switch p {
	case ProviderOpenAI:
		return modelStrings(OpenAIModels), nil
	case ProviderOllama:
		return listOllamaModels(ctx, baseURL)
	default:
		return nil, fmt.Errorf("unknown LLM provider: %v", p)
	}
}

func modelStrings[T ~string](models []T) []string {
	out := make([]string, len(models))
	for i, m := range models {
		out[i] = string(m)
	}
	return out
}

// Config configures a Provider. Fields not relevant to the chosen provider
// are ignored.
type Config struct {
	Name      ProviderName
	Model     string
	APIToken  string // required for openai
	BaseURL   string // optional for ollama, defaults to http://localhost:11434
	KeepAlive string // optional for ollama, e.g. "-1" to keep the model loaded indefinitely

	// OnThinking, if set, receives any reasoning/"thinking" tokens a model
	// emits separately from its visible reply. Only the native Ollama tool
	// client (ollama_chat.go) currently produces these; other providers
	// ignore this field. Intended for the debug log, never for the
	// user-visible chat preview.
	OnThinking func(string)
}

func New(cfg Config) (Provider, error) {
	switch cfg.Name {
	case ProviderOpenAI:
		return newOpenAI(cfg.Model, cfg.APIToken)
	case ProviderOllama:
		return newOllamaWithConfig(cfg)
	default:
		return nil, fmt.Errorf("unknown LLM provider: %v", cfg.Name)
	}
}

// NewEmbedder builds an Embedder from the same Config shape as New. The
// returned value is a distinct instance configured with cfg.Model as the
// embedding model.
func NewEmbedder(cfg Config) (Embedder, error) {
	switch cfg.Name {
	case ProviderOpenAI:
		return newOpenAI(cfg.Model, cfg.APIToken)
	case ProviderOllama:
		return newOllama(cfg.Model, cfg.BaseURL, cfg.KeepAlive)
	default:
		return nil, fmt.Errorf("unknown embedding provider: %v", cfg.Name)
	}
}
