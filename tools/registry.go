// Package tools implements the LLM-callable tools this bot offers --
// web search, fetching a URL, and reading a file the user uploaded in
// chat -- and the registry that binds their definitions to their
// execution for session's tool loop (see session/toolloop.go).
package tools

import (
	"context"
	"fmt"

	"github.com/RinSer/tg-llm-memory-bot/llm"
)

// Executor is one callable tool: its definition (name, description, JSON
// Schema parameters) plus how to run it given the model's raw JSON
// arguments.
type Executor interface {
	Tool() llm.Tool
	Execute(ctx context.Context, argsJSON string) (string, error)
}

// Registry binds a set of Executors together for one turn. It's built
// fresh per reply() call in session.Manager (see toolloop.go) rather than
// once at startup, since read_file's executor is scoped to that turn's
// user/session.
type Registry struct {
	byName map[string]Executor
	order  []string
}

// NewRegistry builds a Registry from the given executors, keeping
// registration order for Definitions(). A nil executor is skipped -- this
// lets callers pass a conditionally-nil tool (e.g. read_file when there
// are no attachments, or web_search when SEARXNG_BASE_URL isn't
// configured) without an if-statement at every call site.
func NewRegistry(executors ...Executor) *Registry {
	r := &Registry{byName: make(map[string]Executor, len(executors))}
	for _, e := range executors {
		r.Register(e)
	}
	return r
}

func (r *Registry) Register(e Executor) {
	if e == nil {
		return
	}
	name := e.Tool().Name
	if _, exists := r.byName[name]; !exists {
		r.order = append(r.order, name)
	}
	r.byName[name] = e
}

// Len reports how many tools are registered -- callers use this to decide
// whether to offer tools at all this turn.
func (r *Registry) Len() int {
	if r == nil {
		return 0
	}
	return len(r.order)
}

// Definitions returns every registered tool's llm.Tool, in registration
// order, ready to hand to GenerateWithTools.
func (r *Registry) Definitions() []llm.Tool {
	if r == nil {
		return nil
	}
	out := make([]llm.Tool, 0, len(r.order))
	for _, name := range r.order {
		out = append(out, r.byName[name].Tool())
	}
	return out
}

// Execute runs the named tool with the given raw JSON arguments.
func (r *Registry) Execute(ctx context.Context, name, argsJSON string) (string, error) {
	if r == nil {
		return "", fmt.Errorf("no tools available")
	}
	e, ok := r.byName[name]
	if !ok {
		return "", fmt.Errorf("unknown tool: %s", name)
	}
	return e.Execute(ctx, argsJSON)
}
