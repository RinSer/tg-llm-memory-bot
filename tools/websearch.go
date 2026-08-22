package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/RinSer/tg-llm-memory-bot/llm"
)

const (
	webSearchTimeout = 15 * time.Second
	maxSearchResults = 8
)

// SearchResult is one hit from a Searcher.
type SearchResult struct {
	Title   string
	URL     string
	Content string
}

// Searcher abstracts the search backend so web_search isn't tied to
// SearXNG specifically -- a Brave/DDG backend is a drop-in Searcher later.
type Searcher interface {
	Search(ctx context.Context, query string) ([]SearchResult, error)
}

// SearXNGSearcher queries a SearXNG instance's JSON search API.
//
// SearXNG disables its JSON output format by default -- the instance's
// settings.yml needs `search: formats: [html, json]`, or every query here
// fails with a 403, which Search reports with that fix spelled out rather
// than a bare status code.
type SearXNGSearcher struct {
	BaseURL string
	Client  *http.Client
}

func NewSearXNGSearcher(baseURL string) *SearXNGSearcher {
	return &SearXNGSearcher{
		BaseURL: strings.TrimSuffix(baseURL, "/"),
		Client:  &http.Client{Timeout: webSearchTimeout},
	}
}

func (s *SearXNGSearcher) Search(ctx context.Context, query string) ([]SearchResult, error) {
	u := s.BaseURL + "/search?" + url.Values{"q": {query}, "format": {"json"}}.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}

	resp, err := s.Client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("searxng request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusForbidden {
		return nil, fmt.Errorf(`searxng returned 403 -- its JSON output format is likely disabled; ` +
			`add "json" to search.formats in the instance's settings.yml (alongside "html")`)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("searxng returned %s", resp.Status)
	}

	var payload struct {
		Results []struct {
			Title   string `json:"title"`
			URL     string `json:"url"`
			Content string `json:"content"`
		} `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return nil, fmt.Errorf("decode searxng response: %w", err)
	}

	out := make([]SearchResult, 0, len(payload.Results))
	for _, r := range payload.Results {
		out = append(out, SearchResult{Title: r.Title, URL: r.URL, Content: r.Content})
	}
	return out, nil
}

// WebSearchTool implements Executor for a "web_search" tool backed by any
// Searcher.
type WebSearchTool struct {
	Searcher Searcher
}

func (t *WebSearchTool) Tool() llm.Tool {
	return llm.Tool{
		Name:        "web_search",
		Description: "Search the web for current information. Returns a list of page titles, URLs, and short snippets.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string", "description": "The search query"},
			},
			"required": []string{"query"},
		},
	}
}

func (t *WebSearchTool) Execute(ctx context.Context, argsJSON string) (string, error) {
	var args struct {
		Query string `json:"query"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(args.Query) == "" {
		return "", fmt.Errorf("query must not be empty")
	}

	ctx, cancel := context.WithTimeout(ctx, webSearchTimeout)
	defer cancel()

	results, err := t.Searcher.Search(ctx, args.Query)
	if err != nil {
		return "", err
	}
	if len(results) == 0 {
		return "No results found.", nil
	}
	if len(results) > maxSearchResults {
		results = results[:maxSearchResults]
	}

	var b strings.Builder
	for i, r := range results {
		fmt.Fprintf(&b, "%d. %s\n   %s\n   %s\n\n", i+1, r.Title, r.URL, r.Content)
	}
	return Truncate(strings.TrimSpace(b.String()), MaxResultRunes), nil
}
