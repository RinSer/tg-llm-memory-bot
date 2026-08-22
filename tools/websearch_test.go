package tools

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func newSearXNGServer(t *testing.T, status int, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.URL.Query().Get("format"); got != "json" {
			t.Errorf("expected format=json in the request, got %q", got)
		}
		w.WriteHeader(status)
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSearXNGSearcherParsesResults(t *testing.T) {
	srv := newSearXNGServer(t, http.StatusOK, `{"results":[
		{"title":"Go Docs","url":"https://go.dev","content":"The Go programming language"},
		{"title":"Go Wiki","url":"https://go.dev/wiki","content":"Community wiki"}
	]}`)
	s := NewSearXNGSearcher(srv.URL)

	results, err := s.Search(context.Background(), "golang")
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	if results[0].Title != "Go Docs" || results[0].URL != "https://go.dev" {
		t.Fatalf("unexpected first result: %+v", results[0])
	}
}

func TestSearXNGSearcher403ExplainsJSONFormatFix(t *testing.T) {
	srv := newSearXNGServer(t, http.StatusForbidden, "")
	s := NewSearXNGSearcher(srv.URL)

	_, err := s.Search(context.Background(), "golang")
	if err == nil {
		t.Fatal("expected an error on 403")
	}
	if !strings.Contains(err.Error(), "settings.yml") {
		t.Fatalf("expected the error to explain the JSON-format fix, got: %v", err)
	}
}

func TestSearXNGSearcherOtherErrorStatus(t *testing.T) {
	srv := newSearXNGServer(t, http.StatusInternalServerError, "")
	s := NewSearXNGSearcher(srv.URL)

	if _, err := s.Search(context.Background(), "golang"); err == nil {
		t.Fatal("expected an error on 500")
	}
}

// fakeSearcher lets WebSearchTool tests exercise argument
// parsing/truncation without a real HTTP server.
type fakeSearcher struct {
	results  []SearchResult
	err      error
	gotQuery string
}

func (f *fakeSearcher) Search(ctx context.Context, query string) ([]SearchResult, error) {
	f.gotQuery = query
	return f.results, f.err
}

func TestWebSearchToolExecuteFormatsResults(t *testing.T) {
	fs := &fakeSearcher{results: []SearchResult{
		{Title: "Result A", URL: "https://a.example", Content: "snippet a"},
	}}
	tool := &WebSearchTool{Searcher: fs}

	out, err := tool.Execute(context.Background(), `{"query":"test query"}`)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if fs.gotQuery != "test query" {
		t.Fatalf("query not forwarded, got %q", fs.gotQuery)
	}
	if !strings.Contains(out, "Result A") || !strings.Contains(out, "https://a.example") {
		t.Fatalf("expected formatted result, got: %q", out)
	}
}

func TestWebSearchToolExecuteNoResults(t *testing.T) {
	tool := &WebSearchTool{Searcher: &fakeSearcher{results: nil}}
	out, err := tool.Execute(context.Background(), `{"query":"nothing"}`)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if !strings.Contains(out, "No results") {
		t.Fatalf("expected a no-results message, got: %q", out)
	}
}

func TestWebSearchToolExecuteEmptyQueryIsAnError(t *testing.T) {
	tool := &WebSearchTool{Searcher: &fakeSearcher{}}
	if _, err := tool.Execute(context.Background(), `{"query":""}`); err == nil {
		t.Fatal("expected an error for an empty query")
	}
}

func TestWebSearchToolExecuteInvalidArgumentsJSON(t *testing.T) {
	tool := &WebSearchTool{Searcher: &fakeSearcher{}}
	if _, err := tool.Execute(context.Background(), `not json`); err == nil {
		t.Fatal("expected an error for invalid arguments JSON")
	}
}

func TestWebSearchToolExecuteCapsResultCount(t *testing.T) {
	var many []SearchResult
	for i := 0; i < 20; i++ {
		many = append(many, SearchResult{Title: fmt.Sprintf("r%d", i), URL: "https://x", Content: "c"})
	}
	tool := &WebSearchTool{Searcher: &fakeSearcher{results: many}}
	out, err := tool.Execute(context.Background(), `{"query":"x"}`)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	count := strings.Count(out, "https://x")
	if count != maxSearchResults {
		t.Fatalf("expected %d results rendered, got %d", maxSearchResults, count)
	}
}

func TestWebSearchToolDefinition(t *testing.T) {
	tool := &WebSearchTool{}
	def := tool.Tool()
	if def.Name != "web_search" {
		t.Fatalf("expected name web_search, got %q", def.Name)
	}
	if def.Parameters == nil {
		t.Fatal("expected non-nil parameters schema")
	}
}
