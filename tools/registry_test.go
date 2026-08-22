package tools

import (
	"context"
	"testing"

	"github.com/RinSer/tg-llm-memory-bot/llm"
)

type fakeExecutor struct {
	name string
	run  func(ctx context.Context, argsJSON string) (string, error)
}

func (f *fakeExecutor) Tool() llm.Tool {
	return llm.Tool{Name: f.name, Description: "a fake tool"}
}

func (f *fakeExecutor) Execute(ctx context.Context, argsJSON string) (string, error) {
	return f.run(ctx, argsJSON)
}

func TestRegistryDefinitionsPreserveOrder(t *testing.T) {
	r := NewRegistry(
		&fakeExecutor{name: "b"},
		&fakeExecutor{name: "a"},
		&fakeExecutor{name: "c"},
	)
	defs := r.Definitions()
	if len(defs) != 3 {
		t.Fatalf("expected 3 definitions, got %d", len(defs))
	}
	if defs[0].Name != "b" || defs[1].Name != "a" || defs[2].Name != "c" {
		t.Fatalf("expected registration order preserved, got %v", defs)
	}
}

func TestRegistrySkipsNilExecutors(t *testing.T) {
	r := NewRegistry(nil, &fakeExecutor{name: "real"}, nil)
	if r.Len() != 1 {
		t.Fatalf("expected 1 registered tool, got %d", r.Len())
	}
}

func TestRegistryExecuteDispatchesByName(t *testing.T) {
	called := false
	r := NewRegistry(&fakeExecutor{name: "echo", run: func(ctx context.Context, args string) (string, error) {
		called = true
		return "result: " + args, nil
	}})

	got, err := r.Execute(context.Background(), "echo", `{"x":1}`)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if !called {
		t.Fatalf("expected the executor to be invoked")
	}
	if got != `result: {"x":1}` {
		t.Fatalf("got %q", got)
	}
}

func TestRegistryExecuteUnknownToolIsAnError(t *testing.T) {
	r := NewRegistry(&fakeExecutor{name: "known"})
	if _, err := r.Execute(context.Background(), "unknown", "{}"); err == nil {
		t.Fatal("expected an error for an unknown tool name")
	}
}

func TestNilRegistryIsSafeToUse(t *testing.T) {
	var r *Registry
	if r.Len() != 0 {
		t.Fatalf("expected Len()=0 on a nil registry")
	}
	if defs := r.Definitions(); defs != nil {
		t.Fatalf("expected nil Definitions() on a nil registry, got %v", defs)
	}
	if _, err := r.Execute(context.Background(), "anything", "{}"); err == nil {
		t.Fatal("expected an error executing against a nil registry")
	}
}
